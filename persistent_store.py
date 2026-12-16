"""Persistent historical market-data store.

The Streamlit container is treated as a cache, not as the system of record.
1-minute observations are partitioned by IST trading date and mirrored to
Google Drive using OAuth when available, with the existing service-account
configuration retained as a fallback.

Configuration for Streamlit Cloud:

[gdrive]
root_folder_id = "<Google Drive root folder ID>"
service_account_json = '''{...service-account-json...}'''
oauth_token_json = '''{...authorized-user-token-json...}'''

GitHub Actions should provide GOOGLE_DRIVE_ROOT_ID and
GOOGLE_OAUTH_TOKEN_JSON. The service-account variables remain supported as
a fallback for existing deployments.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import random
import tempfile
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PERSIST_ROOT = BASE_DIR / "data" / "persistent_market_data"
INTRADAY_ROOT = PERSIST_ROOT / "intraday_1m"
MANIFEST_PATH = PERSIST_ROOT / "manifest.json"
DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive"]

_DRIVE_LOGGER = logging.getLogger(__name__)

def _is_retryable_drive_error(exc: Exception) -> bool:
    response = getattr(exc, "resp", None)
    status = getattr(response, "status", None)
    if status in (429, 500, 502, 503, 504):
        return True
    detail = f"{type(exc).__name__}: {exc}".upper()
    return any(marker in detail for marker in (
        "SSLERROR", "SSLEOFERROR", "UNEXPECTED_EOF_WHILE_READING",
        "REMOTEENDCLOSEDERROR", "CONNECTIONRESETERROR", "CONNECTION RESET",
        "CONNECTION ABORTED", "BROKEN PIPE", "TIMEOUT", "TIMED OUT",
        "INCOMPLETEREAD", "NETWORK IS UNREACHABLE",
    ))

def _drive_execute_with_retry(
    operation: str,
    request_factory: Any,
    max_attempts: int = 4,
    on_retry: Any = None,
) -> Any:
    """Execute an idempotent Drive request with bounded transport retries."""
    for attempt in range(1, max_attempts + 1):
        try:
            return request_factory()
        except Exception as exc:
            if not _is_retryable_drive_error(exc) or attempt >= max_attempts:
                _DRIVE_LOGGER.error(
                    "google_drive_operation_failed operation=%s attempt=%s/%s error=%s",
                    operation, attempt, max_attempts, type(exc).__name__,
                )
                raise
            if callable(on_retry):
                try:
                    on_retry()
                except Exception:
                    pass
            delay = min(2 ** (attempt - 1), 8) + random.uniform(0, 0.5)
            _DRIVE_LOGGER.warning(
                "google_drive_retry operation=%s attempt=%s/%s delay_seconds=%.2f error=%s",
                operation, attempt, max_attempts, delay, type(exc).__name__,
            )
            time.sleep(delay)

def download_drive_file_with_retry(service: Any, file_id: str, destination: Path, operation: str, max_attempts: int = 4) -> Path:
    """Download to a temporary file and publish only after a complete transfer."""
    from googleapiclient.http import MediaIoBaseDownload
    destination.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, max_attempts + 1):
        fd, temp_name = tempfile.mkstemp(prefix=destination.name + ".", suffix=".download", dir=str(destination.parent))
        os.close(fd)
        temp_path = Path(temp_name)
        try:
            request = service.files().get_media(fileId=file_id)
            with temp_path.open("wb") as output:
                downloader = MediaIoBaseDownload(output, request, chunksize=8 * 1024 * 1024)
                done = False
                while not done:
                    _, done = downloader.next_chunk()
            os.replace(temp_path, destination)
            return destination
        except Exception as exc:
            temp_path.unlink(missing_ok=True)
            if not _is_retryable_drive_error(exc) or attempt >= max_attempts:
                _DRIVE_LOGGER.error(
                    "google_drive_operation_failed operation=%s attempt=%s/%s error=%s",
                    operation, attempt, max_attempts, type(exc).__name__,
                )
                raise
            delay = min(2 ** (attempt - 1), 8) + random.uniform(0, 0.5)
            _DRIVE_LOGGER.warning(
                "google_drive_retry operation=%s attempt=%s/%s delay_seconds=%.2f error=%s",
                operation, attempt, max_attempts, delay, type(exc).__name__,
            )
            time.sleep(delay)
    raise RuntimeError(f"Google Drive download exhausted retries: {operation}")



def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_json_read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def _atomic_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, sort_keys=True, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def ensure_dirs() -> None:
    INTRADAY_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_manifest() -> dict:
    ensure_dirs()
    m = _safe_json_read(MANIFEST_PATH, {})
    if not isinstance(m, dict):
        m = {}
    m.setdefault("version", "persistent-market-store-v1")
    m.setdefault("updated_at", None)
    m.setdefault("files", {})
    return m


def save_manifest(m: dict) -> None:
    m["updated_at"] = _now_utc()
    _atomic_json(MANIFEST_PATH, m)


def normalize_symbol(symbol: str) -> str:
    s = str(symbol).strip().upper()
    if s.endswith(".NS") or s.endswith(".BO"):
        s = s.rsplit(".", 1)[0]
    return s.replace("/", "_")


def _normalize_1m(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.copy()
    rename: dict[Any, str] = {}
    for c in x.columns:
        lc = str(c).strip().lower().replace(" ", "_")
        if lc in {"timestamp", "datetime", "date", "time", "dt", "_time"}:
            rename[c] = "_time"
        elif lc in {"open", "o"}:
            rename[c] = "Open"
        elif lc in {"high", "h"}:
            rename[c] = "High"
        elif lc in {"low", "l"}:
            rename[c] = "Low"
        elif lc in {"close", "c", "ltp"}:
            rename[c] = "Close"
        elif lc in {"volume", "vol", "v"}:
            rename[c] = "Volume"
    x = x.rename(columns=rename)
    if "_time" in x.columns:
        idx = pd.to_datetime(x.pop("_time"), errors="coerce")
    else:
        idx = pd.to_datetime(x.index, errors="coerce")
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_convert("Asia/Kolkata").tz_localize(None)
    else:
        idx = pd.DatetimeIndex(idx)
    x.index = pd.DatetimeIndex(idx)
    for c in ("Open", "High", "Low", "Close", "Volume"):
        if c not in x.columns:
            x[c] = np.nan
        x[c] = pd.to_numeric(x[c], errors="coerce")
    x = x[~x.index.isna()].sort_index()
    x = x[~x.index.duplicated(keep="last")]
    x = x.dropna(subset=["Open", "High", "Low", "Close"])
    return x


def _partition_path(symbol: str, day: pd.Timestamp) -> Path:
    root = normalize_symbol(symbol)
    d = pd.Timestamp(day).normalize()
    return INTRADAY_ROOT / f"{d:%Y}" / f"{d:%m}" / f"{d:%d}" / f"{root}.parquet"


def local_partition_files(symbol: str | None = None) -> list[Path]:
    ensure_dirs()
    if symbol:
        stem = normalize_symbol(symbol)
        # Direct stem glob avoids scanning all 500 symbols across every date folder.
        files = sorted(INTRADAY_ROOT.glob(f"*/*/*/{stem}.parquet"))
        if files:
            return files
    return sorted(INTRADAY_ROOT.glob("*/*/*/*.parquet")) if not symbol else []


def _relative_or_absolute(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_DIR)).replace("\\", "/")
    except ValueError:
        return str(path)


def gdrive_config() -> dict:
    """Resolve Google Drive configuration from environment or Streamlit Secrets.

    Streamlit nested secrets may be represented by a mapping/AttrDict rather
    than a plain Python dict, so configuration detection must not require
    isinstance(section, dict).
    """
    root_id = (
        os.getenv("GDRIVE_ROOT_FOLDER_ID", "").strip()
        or os.getenv("GOOGLE_DRIVE_ROOT_ID", "").strip()
        or os.getenv("GOOGLE_DRIVE_ROOT_FOLDER_ID", "").strip()
        or os.getenv("DRIVE_ROOT_FOLDER_ID", "").strip()
    )

    root_name = (
        os.getenv("GOOGLE_DRIVE_ROOT_FOLDER_NAME", "").strip()
        or os.getenv("DRIVE_ROOT_FOLDER_NAME", "").strip()
        or "Indian_Market_Research"
    )

    service_json = os.getenv(
        "GOOGLE_SERVICE_ACCOUNT_JSON",
        "",
    ).strip()

    oauth_json = os.getenv(
        "GOOGLE_OAUTH_TOKEN_JSON",
        "",
    ).strip()

    secrets_seen = False
    secret_names = []

    try:
        import streamlit as st

        if hasattr(st, "secrets"):

            # Record only key names. Never expose secret values.
            try:
                secret_names = [
                    str(k)
                    for k in st.secrets.keys()
                ]
                secrets_seen = True
            except Exception:
                pass

            # Read structured sections without assuming plain dict.
            for section_name in (
                "gdrive",
                "google_drive",
                "drive",
            ):
                try:
                    if section_name not in st.secrets:
                        continue

                    sec = st.secrets[section_name]

                    def sec_value(key):
                        try:
                            return str(
                                sec[key]
                            ).strip()
                        except Exception:
                            return ""

                    value = sec_value(
                        "root_folder_id"
                    )
                    if value and not root_id:
                        root_id = value

                    value = sec_value(
                        "root_folder_name"
                    )
                    if value:
                        root_name = value

                    value = sec_value(
                        "service_account_json"
                    )
                    if value and not service_json:
                        service_json = value

                    value = sec_value(
                        "oauth_token_json"
                    )
                    if value and not oauth_json:
                        oauth_json = value

                except Exception:
                    continue

            # Also support top-level secrets used by previous deployments.
            def top_secret(key):
                try:
                    return str(
                        st.secrets[key]
                    ).strip()
                except Exception:
                    return ""

            for key in (
                "GOOGLE_DRIVE_ROOT_ID",
                "GDRIVE_ROOT_FOLDER_ID",
                "GOOGLE_DRIVE_ROOT_FOLDER_ID",
                "DRIVE_ROOT_FOLDER_ID",
                "ROOT_FOLDER_ID",
            ):
                if not root_id:
                    value = top_secret(key)
                    if value:
                        root_id = value

            for key in (
                "GOOGLE_DRIVE_ROOT_FOLDER_NAME",
                "DRIVE_ROOT_FOLDER_NAME",
                "ROOT_FOLDER_NAME",
            ):
                value = top_secret(key)
                if value:
                    root_name = value
                    break

            for key in (
                "GOOGLE_SERVICE_ACCOUNT_JSON",
                "SERVICE_ACCOUNT_JSON",
            ):
                if not service_json:
                    value = top_secret(key)
                    if value:
                        service_json = value

            for key in (
                "GOOGLE_OAUTH_TOKEN_JSON",
                "OAUTH_TOKEN_JSON",
            ):
                if not oauth_json:
                    value = top_secret(key)
                    if value:
                        oauth_json = value

    except Exception:
        pass

    oauth_write_info = None
    oauth_write_error = None
    if oauth_json and service_json:
        try:
            parsed_oauth = json.loads(oauth_json)
            if not isinstance(parsed_oauth, dict):
                oauth_write_error = "OAuth token JSON is not an object"
            elif not parsed_oauth.get("refresh_token"):
                oauth_write_error = "OAuth token JSON has no refresh_token"
            else:
                oauth_write_info = parsed_oauth
        except Exception as exc:
            oauth_write_error = f"invalid OAuth token JSON: {type(exc).__name__}"

    # Prefer the verified OAuth user identity whenever it is configured. It can
    # both read and write the user's My Drive; service-account credentials remain
    # the fallback when OAuth is absent or invalid.
    if oauth_json and (not service_json or oauth_write_info):
        try:
            oauth_info = json.loads(oauth_json)
        except Exception as exc:
            return {
                "configured": False,
                "reason": (
                    f"invalid OAuth token JSON: "
                    f"{type(exc).__name__}"
                ),
                "secrets_detected": secrets_seen,
                "secret_keys": secret_names,
            }

        if not isinstance(oauth_info, dict):
            return {
                "configured": False,
                "reason": "OAuth token JSON is not an object",
                "secrets_detected": secrets_seen,
                "secret_keys": secret_names,
            }

        if not oauth_info.get("refresh_token"):
            return {
                "configured": False,
                "reason": "OAuth token JSON has no refresh_token",
                "secrets_detected": secrets_seen,
                "secret_keys": secret_names,
            }

        return {
            "configured": True,
            "auth_method": "oauth",
            "root_folder_id": root_id,
            "root_folder_name": root_name,
            "oauth_token_info": oauth_info,
            "secrets_detected": secrets_seen,
            "secret_keys": secret_names,
        }

    if not service_json:
        # Google Colab exposes Application Default Credentials (ADC) after
        # google.colab.auth.authenticate_user(). Use those credentials when
        # explicit OAuth-token/service-account JSON is not configured.
        try:
            import google.auth
            google.auth.default(scopes=DRIVE_SCOPES)
            return {
                "configured": True,
                "auth_method": "adc",
                "root_folder_id": root_id,
                "root_folder_name": root_name,
                "secrets_detected": secrets_seen,
                "secret_keys": secret_names,
            }
        except Exception:
            return {
                "configured": False,
                "reason": (
                    "missing OAuth token JSON and "
                    "service-account JSON"
                ),
                "secrets_detected": secrets_seen,
                "secret_keys": secret_names,
                "root_folder_id_present": bool(root_id),
                "root_folder_name": root_name,
            }

    try:
        info = json.loads(service_json)
    except Exception as exc:
        return {
            "configured": False,
            "reason": (
                f"invalid service-account JSON: "
                f"{type(exc).__name__}"
            ),
            "secrets_detected": secrets_seen,
            "secret_keys": secret_names,
        }

    if not isinstance(info, dict):
        return {
            "configured": False,
            "reason": "service-account JSON is not an object",
            "secrets_detected": secrets_seen,
            "secret_keys": secret_names,
        }

    if not info.get("client_email"):
        return {
            "configured": False,
            "reason": "service-account JSON has no client_email",
            "secrets_detected": secrets_seen,
            "secret_keys": secret_names,
        }

    return {
        "configured": True,
        "auth_method": "service_account",
        "root_folder_id": root_id,
        "root_folder_name": root_name,
        "service_account_info": info,
        "client_email": info.get("client_email"),
        "oauth_write_token_info": oauth_write_info,
        "oauth_write_error": oauth_write_error,
        "oauth_write_configured": bool(oauth_json),
        "secrets_detected": secrets_seen,
        "secret_keys": secret_names,
    }


def _drive_credentials(cfg: dict):
    """Build authenticated Drive credentials using OAuth, Colab ADC, or service account."""
    if cfg.get("auth_method") == "adc":
        import google.auth
        from google.auth.transport.requests import Request

        credentials, _ = google.auth.default(scopes=DRIVE_SCOPES)
        if not credentials.valid:
            credentials.refresh(Request())
        return credentials

    if cfg.get("auth_method") == "oauth":
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        credentials = Credentials.from_authorized_user_info(
            cfg["oauth_token_info"],
            scopes=DRIVE_SCOPES,
        )

        if not credentials.valid:
            if not credentials.refresh_token:
                raise RuntimeError(
                    "OAuth credentials are invalid and have no refresh token"
                )
            credentials.refresh(Request())

        return credentials

    from google.oauth2 import service_account

    return service_account.Credentials.from_service_account_info(
        cfg["service_account_info"],
        scopes=DRIVE_SCOPES,
    )


def drive_status(require_write: bool = False) -> dict:
    cfg = gdrive_config()
    if not cfg.get("configured"):
        return {"configured": False, "reason": cfg.get("reason"), "persistent_local_root": _relative_or_absolute(PERSIST_ROOT)}
    try:
        from googleapiclient.discovery import build

        credentials = _drive_credentials(cfg)
        service = build(
            "drive",
            "v3",
            credentials=credentials,
            cache_discovery=False,
        )

        root_id = str(
            cfg.get("root_folder_id", "")
        ).strip()

        if not root_id:
            root_id = _discover_drive_root_folder(
                service,
                cfg.get(
                    "root_folder_name",
                    "Indian_Market_Research",
                ),
            )

        meta = service.files().get(
            fileId=root_id,
            fields="id,name,mimeType,trashed,driveId",
        ).execute()
        if meta.get("trashed"):
            return {"configured": False, "reason": "configured root folder is in Trash"}
        if meta.get("mimeType") != "application/vnd.google-apps.folder":
            return {"configured": False, "reason": "configured root ID is not a folder"}

        write_auth_method = cfg.get("auth_method")
        if require_write and cfg.get("auth_method") == "service_account":
            oauth_info = cfg.get("oauth_write_token_info")
            if oauth_info:
                # Validate/refresh the human user's OAuth credentials before
                # ingestion begins. This avoids downloading NSE files only to
                # fail later when the service account attempts to upload to My Drive.
                write_credentials = _drive_credentials({
                    "auth_method": "oauth",
                    "oauth_token_info": oauth_info,
                })
                write_service = build(
                    "drive",
                    "v3",
                    credentials=write_credentials,
                    cache_discovery=False,
                )
                write_meta = write_service.files().get(
                    fileId=root_id,
                    fields="id,name,mimeType,trashed",
                ).execute()
                if write_meta.get("trashed") or write_meta.get("mimeType") != "application/vnd.google-apps.folder":
                    raise RuntimeError("OAuth write identity cannot access the configured Drive root folder")
                write_auth_method = "oauth"
            elif not meta.get("driveId"):
                return {
                    "configured": True,
                    "reachable": True,
                    "write_ready": False,
                    "reason": (
                        "Read access works, but this is My Drive and the configured "
                        "service account has no storage quota for uploads. Configure a "
                        "valid GOOGLE_OAUTH_TOKEN_JSON or use a Shared Drive."
                    ),
                    "root_folder_id": root_id,
                    "auth_method": cfg.get("auth_method"),
                    "write_auth_method": None,
                    "root_name": meta.get("name"),
                    # Safe OAuth diagnostics only; never return token values.
                    "oauth_write_configured": bool(cfg.get("oauth_write_configured")),
                    "oauth_refresh_token_present": bool(oauth_info.get("refresh_token")) if isinstance(oauth_info, dict) else False,
                    "oauth_write_error": cfg.get("oauth_write_error"),
                }

        return {
            "configured": True,
            "reachable": True,
            "write_ready": (
                write_auth_method != "service_account"
                or bool(meta.get("driveId"))
            ),
            "root_folder_id": root_id,
            "auth_method": cfg.get("auth_method"),
            "write_auth_method": write_auth_method,
            "client_email": cfg.get("client_email"),
            "root_name": meta.get("name"),
            # Safe OAuth diagnostics only; never return token values.
            "oauth_write_configured": bool(cfg.get("oauth_write_configured")) if cfg.get("auth_method") == "service_account" else None,
            "oauth_refresh_token_present": bool(cfg.get("oauth_write_token_info", {}).get("refresh_token")) if isinstance(cfg.get("oauth_write_token_info"), dict) else False,
            "oauth_write_error": cfg.get("oauth_write_error"),
        }
    except Exception as exc:
        return {
            "configured": True,
            "reachable": False,
            "reason": f"Google Drive check failed: {type(exc).__name__}: {exc}",
            "client_email": cfg.get("client_email"),
            # Do not expose credential JSON or token values in diagnostics.
            "auth_method": cfg.get("auth_method"),
            "oauth_write_configured": bool(cfg.get("oauth_write_configured")) if cfg.get("auth_method") == "service_account" else None,
            "oauth_refresh_token_present": bool(cfg.get("oauth_write_token_info", {}).get("refresh_token")) if isinstance(cfg.get("oauth_write_token_info"), dict) else False,
            "oauth_write_error": cfg.get("oauth_write_error"),
        }


def _discover_drive_root_folder(
    service,
    folder_name: str,
) -> str:
    """Discover an exact folder name in the connected Google Drive."""
    name = str(
        folder_name or "Indian_Market_Research"
    ).strip()

    if not name:
        raise RuntimeError(
            "Google Drive root folder name is empty."
        )

    q = (
        f"name = '{name.replace(chr(39), chr(39) + chr(39))}' "
        "and mimeType = "
        "'application/vnd.google-apps.folder' "
        "and trashed = false"
    )

    response = _drive_execute_with_retry(
        "root_folder_list",
        lambda: service.files().list(
            q=q,
            spaces="drive",
            fields="files(id,name,mimeType,parents,driveId)",
            pageSize=20,
            orderBy="name",
            includeItemsFromAllDrives=True,
            supportsAllDrives=True,
        ).execute(),
    )

    matches = response.get(
        "files",
        [],
    )

    if not matches:
        raise RuntimeError(
            "Google Drive research folder was not found: "
            f"{name!r}. Either share the folder with the configured "
            "Google identity or provide its root_folder_id explicitly."
        )

    # Exact-name match; deterministic first item.
    return str(
        sorted(
            matches,
            key=lambda x: (
                str(x.get("name", "")),
                str(x.get("id", "")),
            ),
        )[0]["id"]
    )


class GoogleDriveStore:
    def __init__(self) -> None:
        cfg = gdrive_config()
        self.cfg = cfg
        self._write_service = None
        self._explicit_service = None
        self._thread_local = threading.local()
        self._folder_cache_lock = threading.Lock()
        self._cred_lock = threading.Lock()
        self._folder_id_cache: dict[tuple[str, str], str] = {}
        if not cfg.get("configured"):
            raise RuntimeError(cfg.get("reason", "Google Drive is not configured"))
        try:
            from googleapiclient.discovery import build
            from googleapiclient.http import MediaFileUpload
        except Exception as exc:
            raise RuntimeError("Google Drive dependencies are not installed") from exc
        self._build = build
        self.credentials = _drive_credentials(cfg)

        configured_root = str(
            cfg.get("root_folder_id", "")
        ).strip()

        if configured_root:
            self.root_id = configured_root
        else:
            self.root_id = _discover_drive_root_folder(
                self.service,
                cfg.get(
                    "root_folder_name",
                    "Indian_Market_Research",
                ),
            )

        self.MediaFileUpload = MediaFileUpload

    def _tls(self) -> threading.local:
        tl = getattr(self, "_thread_local", None)
        if tl is None:
            tl = threading.local()
            self._thread_local = tl
        return tl

    @property
    def service(self):
        """Return an isolated Drive service (httplib2 socket) per OS thread, or an injected fake."""
        explicit = getattr(self, "_explicit_service", None)
        if explicit is not None:
            return explicit
        tl = self._tls()
        svc = getattr(tl, "service", None)
        if svc is None:
            lock = getattr(self, "_cred_lock", None)
            if lock is not None:
                with lock:
                    creds = self.credentials
            else:
                creds = self.credentials
            svc = self._build(
                "drive",
                "v3",
                credentials=creds,
                cache_discovery=False,
            )
            tl.service = svc
        return svc

    @service.setter
    def service(self, value) -> None:
        self._explicit_service = value
        self._tls().service = value

    def reset_thread_service(self) -> None:
        """Discard the calling thread's TLS/httplib2 client after a socket error."""
        tl = self._tls()
        tl.service = None
        tl.write_service = None

    @staticmethod
    def _q(value: str) -> str:
        return value.replace("\\", "\\\\").replace("'", "\\'")

    def _get_write_service(self):
        explicit_write = getattr(self, "_write_service", None)
        if explicit_write is not None:
            return explicit_write
        tl = self._tls()
        write_svc = getattr(tl, "write_service", None)
        if write_svc is not None:
            return write_svc
        oauth_info = self.cfg.get("oauth_write_token_info")
        if self.cfg.get("auth_method") == "oauth" or not oauth_info:
            write_svc = self.service
            tl.write_service = write_svc
            return write_svc
        try:
            lock = getattr(self, "_cred_lock", None)
            if lock is not None:
                with lock:
                    credentials = _drive_credentials({
                        "auth_method": "oauth",
                        "oauth_token_info": oauth_info,
                    })
            else:
                credentials = _drive_credentials({
                    "auth_method": "oauth",
                    "oauth_token_info": oauth_info,
                })
        except Exception as exc:
            raise RuntimeError(
                "Google Drive can read via the service account, but the OAuth user "
                "token required to upload into My Drive is expired/revoked. Re-authorize "
                "Google Drive and replace the GOOGLE_OAUTH_TOKEN_JSON GitHub secret. "
                f"Authentication detail: {type(exc).__name__}"
            ) from exc
        write_svc = self._build(
            "drive",
            "v3",
            credentials=credentials,
            cache_discovery=False,
        )
        tl.write_service = write_svc
        return write_svc

    def _find_child(
        self,
        parent_id: str,
        name: str,
        mime_type: str | None = None,
        service=None,
    ) -> dict | None:
        q = f"name = '{self._q(name)}' and '{parent_id}' in parents and trashed = false"
        if mime_type:
            q += f" and mimeType = '{mime_type}'"
        resp = _drive_execute_with_retry(
            "metadata_list",
            lambda: (service or self.service).files().list(
                q=q,
                spaces="drive",
                fields="files(id,name,mimeType)",
                pageSize=10,
                includeItemsFromAllDrives=True,
                supportsAllDrives=True,
            ).execute(),
            on_retry=(None if service is not None else self.reset_thread_service),
        )
        files = resp.get("files", [])
        return files[0] if files else None

    def _ensure_folder(self, parent_id: str, name: str, service=None) -> str:
        cache_key = (str(parent_id), str(name))
        cached = self._folder_id_cache.get(cache_key)
        if cached:
            return cached
        svc = service or self.service
        hit = self._find_child(parent_id, name, "application/vnd.google-apps.folder", service=svc)
        if hit:
            self._folder_id_cache[cache_key] = hit["id"]
            return hit["id"]
        meta = {"name": name, "mimeType": "application/vnd.google-apps.folder", "parents": [parent_id]}
        for attempt in range(1, 5):
            hit = self._find_child(parent_id, name, "application/vnd.google-apps.folder", service=svc)
            if hit:
                self._folder_id_cache[cache_key] = hit["id"]
                return hit["id"]
            try:
                folder_id = svc.files().create(
                    body=meta,
                    fields="id",
                    supportsAllDrives=True,
                ).execute()["id"]
                self._folder_id_cache[cache_key] = folder_id
                return folder_id
            except Exception as exc:
                if not _is_retryable_drive_error(exc) or attempt == 4:
                    _DRIVE_LOGGER.error(
                        "google_drive_operation_failed operation=folder_create attempt=%s/4 error=%s",
                        attempt, type(exc).__name__,
                    )
                    raise
                delay = min(2 ** (attempt - 1), 8) + random.uniform(0, 0.5)
                _DRIVE_LOGGER.warning(
                    "google_drive_retry operation=folder_create attempt=%s/4 delay_seconds=%.2f error=%s",
                    attempt, delay, type(exc).__name__,
                )
                time.sleep(delay)
        raise RuntimeError(f"Google Drive folder creation exhausted retries: {name}")

    def ensure_path(self, relative_folder: str, service=None) -> str:
        svc = service or self.service
        parent = self.root_id
        parts = [p for p in relative_folder.replace("\\", "/").split("/") if p]
        for part in parts:
            parent = self._ensure_folder(parent, part, service=svc)
        return parent

    def list_folder(self, parent_id: str) -> list[dict]:
        """Return every direct child of a Drive folder (single paginated listing)."""
        rows: list[dict] = []
        page_token = None
        while True:
            params = {
                "q": f"'{parent_id}' in parents and trashed = false",
                "spaces": "drive",
                "fields": "nextPageToken,files(id,name,mimeType,size,modifiedTime)",
                "pageSize": 1000,
                "includeItemsFromAllDrives": True,
                "supportsAllDrives": True,
            }
            if page_token:
                params["pageToken"] = page_token
            response = _drive_execute_with_retry(
                "folder_list",
                lambda: self.service.files().list(**params).execute(),
            )
            rows.extend(response.get("files", []))
            page_token = response.get("nextPageToken")
            if not page_token:
                return rows

    def upload_or_update(
        self,
        local_path: Path,
        remote_relative_path: str,
        mime_type: str = "application/octet-stream",
        *,
        folder_id: str | None = None,
        existing_id: str | None = None,
    ) -> dict:
        remote = remote_relative_path.replace("\\", "/").strip("/")
        parts = remote.split("/")
        name = parts[-1]
        folder = "/".join(parts[:-1])
        write_service = self._get_write_service()
        parent_id = folder_id if folder_id is not None else self.ensure_path(folder, service=write_service)
        try:
            result = None
            action = "created"
            if existing_id:
                action = "updated"
                result = _drive_execute_with_retry(
                    "file_update",
                    lambda: write_service.files().update(
                        fileId=existing_id,
                        media_body=self.MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True),
                        fields="id,name,modifiedTime,size",
                        supportsAllDrives=True,
                    ).execute(),
                )
            for attempt in range(1, 5):
                if result is not None:
                    break
                existing = None if folder_id is not None else self._find_child(parent_id, name, service=write_service)
                if existing:
                    action = "updated"
                    result = _drive_execute_with_retry(
                        "file_update",
                        lambda: write_service.files().update(
                            fileId=existing["id"],
                            media_body=self.MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True),
                            fields="id,name,modifiedTime,size",
                            supportsAllDrives=True,
                        ).execute(),
                    )
                    break
                try:
                    result = write_service.files().create(
                        body={"name": name, "parents": [parent_id]},
                        media_body=self.MediaFileUpload(str(local_path), mimetype=mime_type, resumable=True),
                        fields="id,name,createdTime,size",
                        supportsAllDrives=True,
                    ).execute()
                    break
                except Exception as exc:
                    if not _is_retryable_drive_error(exc) or attempt == 4:
                        raise
                    delay = min(2 ** (attempt - 1), 8) + random.uniform(0, 0.5)
                    _DRIVE_LOGGER.warning(
                        "google_drive_retry operation=file_create attempt=%s/4 delay_seconds=%.2f error=%s",
                        attempt, delay, type(exc).__name__,
                    )
                    time.sleep(delay)
        except Exception as exc:
            detail = str(exc)
            if "storageQuotaExceeded" in detail or "Service Accounts do not have storage quota" in detail:
                raise RuntimeError(
                    "Google Drive upload was rejected because a service account cannot "
                    "own/upload files in My Drive. Configure a valid GOOGLE_OAUTH_TOKEN_JSON "
                    "for the Drive owner, or use a Google Workspace Shared Drive."
                ) from exc
            raise
        return {"status": "OK", "action": action, "remote_path": remote, "file_id": result.get("id"), "size": result.get("size")}

    def delete_file(
        self,
        remote_relative_path: str,
        *,
        missing_ok: bool = True,
    ) -> dict:
        """Delete a Drive file by its relative path.

        Missing files are reported as ``MISSING`` instead of raising when
        ``missing_ok`` is true, so callers can make deletion idempotent.
        """
        remote = remote_relative_path.replace("\\", "/").strip("/")
        parts = [part for part in remote.split("/") if part]
        if not parts:
            raise ValueError("A remote file path is required.")
        name = parts[-1]
        write_service = self._get_write_service()
        parent = self.root_id
        for part in parts[:-1]:
            hit = self._find_child(
                parent,
                part,
                "application/vnd.google-apps.folder",
                service=write_service,
            )
            if not hit:
                if missing_ok:
                    return {"status": "MISSING", "remote_path": remote}
                raise FileNotFoundError(remote)
            parent = hit["id"]
        file_item = self._find_child(parent, name, service=write_service)
        if not file_item:
            if missing_ok:
                return {"status": "MISSING", "remote_path": remote}
            raise FileNotFoundError(remote)
        try:
            _drive_execute_with_retry(
                "file_delete",
                lambda: write_service.files().delete(
                    fileId=file_item["id"],
                    supportsAllDrives=True,
                ).execute(),
            )
        except Exception as exc:
            detail = str(exc)
            if "insufficientFilePermissions" not in detail and "403" not in detail:
                raise
            # Editors / Content Managers on shared folders cannot hard-delete
            # owner-created files; fall back to moving the file to Trash.
            _drive_execute_with_retry(
                "file_trash",
                lambda: write_service.files().update(
                    fileId=file_item["id"],
                    body={"trashed": True},
                    supportsAllDrives=True,
                ).execute(),
            )
        return {"status": "OK", "remote_path": remote, "file_id": file_item["id"]}


def persist_1m_frame(symbol: str, df: pd.DataFrame, source: str = "unknown", sync_drive: bool = True) -> dict:
    """Merge 1-minute observations into date partitions and optionally mirror to Drive."""
    ensure_dirs()
    x = _normalize_1m(df)
    if x.empty:
        return {"status": "NO_DATA", "symbol": normalize_symbol(symbol), "rows_added": 0, "rows_total": 0, "partitions": []}
    root = normalize_symbol(symbol)
    manifest = load_manifest()
    partitions = []
    total_added = 0
    total_rows = 0
    for day, part in x.groupby(x.index.normalize()):
        path = _partition_path(root, day)
        before_idx: set[int] | None = None
        if path.exists():
            try:
                old = pd.read_parquet(path)
                old = _normalize_1m(old)
                before_idx = set(pd.Index(old.index).view("int64"))
                merged = pd.concat([old, part]).sort_index()
                merged = merged[~merged.index.duplicated(keep="last")]
            except Exception:
                merged = part.sort_index()
        else:
            merged = part.sort_index()
        path.parent.mkdir(parents=True, exist_ok=True)
        merged.to_parquet(path, index=True)
        idx_after = set(pd.Index(merged.index).view("int64"))
        added = len(idx_after - (before_idx or set()))
        total_added += added
        total_rows += len(merged)
        rel = str(path.relative_to(BASE_DIR)).replace("\\", "/")
        key = f"intraday_1m:{root}:{day:%Y-%m-%d}"
        entry = {
            "kind": "intraday_1m_daily_partition",
            "symbol": root,
            "date": f"{day:%Y-%m-%d}",
            "source": source,
            "path": rel,
            "rows": int(len(merged)),
            "rows_added_last_write": int(added),
            "sha256": _sha256(path),
            "updated_at": _now_utc(),
            "drive_sync": "pending",
        }
        if sync_drive:
            try:
                g = GoogleDriveStore()
                remote = f"production_data/intraday_1m/{day:%Y}/{day:%m}/{day:%d}/{root}.parquet"
                out = g.upload_or_update(path, remote)
                entry["drive_sync"] = "OK"
                entry["drive"] = out
            except Exception as exc:
                entry["drive_sync"] = "NOT_SYNCED"
                entry["drive_error"] = f"{type(exc).__name__}: {exc}"
        manifest["files"][key] = entry
        partitions.append(entry)
    save_manifest(manifest)
    return {"status": "OK", "symbol": root, "rows_added": total_added, "rows_total": total_rows, "partitions": partitions}


def persist_local_1m_file(path: str | Path, symbol: str, source: str = "local-file", sync_drive: bool = True) -> dict:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    df = pd.read_parquet(p)
    return persist_1m_frame(symbol, df, source=source, sync_drive=sync_drive)


def load_persistent_1m(symbol: str, start=None, end=None) -> pd.DataFrame:
    """Load merged persistent daily partitions for a symbol."""
    files = local_partition_files(symbol)
    if not files:
        return pd.DataFrame()
    start_ts = pd.Timestamp(start) if start is not None else None
    end_ts = pd.Timestamp(end) if end is not None else None
    frames = []
    for path in files:
        try:
            day = pd.Timestamp(path.parent.name + "-" + path.parent.parent.name + "-" + path.parent.parent.parent.name)
        except Exception:
            day = None
        if day is not None:
            if start_ts is not None and end_ts is not None and (day.normalize() < start_ts.normalize() or day.normalize() > end_ts.normalize()):
                continue
            if start_ts is not None and end_ts is None and day.normalize() < start_ts.normalize():
                continue
            if end_ts is not None and start_ts is None and day.normalize() > end_ts.normalize():
                continue
        try:
            x = pd.read_parquet(path)
            x = _normalize_1m(x)
            if start_ts is not None:
                x = x[x.index >= start_ts]
            if end_ts is not None:
                x = x[x.index <= end_ts]
            if not x.empty:
                frames.append(x)
        except Exception:
            continue
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames).sort_index()
    return out[~out.index.duplicated(keep="last")]


def scan_coverage(symbols: Iterable[str] | None = None) -> pd.DataFrame:
    files = local_partition_files()
    wanted = {normalize_symbol(s) for s in symbols} if symbols else None
    rows = []
    for path in files:
        root = path.stem.upper()
        if wanted and root not in wanted:
            continue
        try:
            x = pd.read_parquet(path)
            x = _normalize_1m(x)
            rows.append({
                "dataset": "persistent_intraday_1m",
                "symbol": root,
                "trading_date": path.parent.name,
                "month": path.parent.parent.name,
                "year": path.parent.parent.parent.name,
                "rows": int(len(x)),
                "first_timestamp": str(x.index.min()) if not x.empty else None,
                "last_timestamp": str(x.index.max()) if not x.empty else None,
                "file_mb": round(path.stat().st_size / (1024 * 1024), 3),
                "path": str(path.relative_to(BASE_DIR)).replace("\\", "/"),
            })
        except Exception as exc:
            rows.append({"dataset": "persistent_intraday_1m", "symbol": root, "path": str(path), "error": f"{type(exc).__name__}: {exc}"})
    return pd.DataFrame(rows)


def sync_pending(max_files: int = 100) -> dict:
    """Mirror local persistent partitions to Drive. Existing remote files are updated."""
    files = local_partition_files()[:max_files]
    if not files:
        return {"status": "NO_DATA", "attempted": 0, "synced": 0, "errors": []}
    try:
        g = GoogleDriveStore()
    except Exception as exc:
        return {"status": "NOT_CONFIGURED", "attempted": len(files), "synced": 0, "errors": [f"{type(exc).__name__}: {exc}"]}
    synced = 0
    errors = []
    manifest = load_manifest()
    for path in files:
        rel = path.relative_to(INTRADAY_ROOT)
        if len(rel.parts) != 4:
            continue
        year, month, day, name = rel.parts
        symbol = Path(name).stem
        remote = f"production_data/intraday_1m/{year}/{month}/{day}/{symbol}.parquet"
        key = f"intraday_1m:{symbol}:{year}-{month}-{day}"
        try:
            out = g.upload_or_update(path, remote)
            synced += 1
            if key in manifest.get("files", {}):
                manifest["files"][key]["drive_sync"] = "OK"
                manifest["files"][key]["drive"] = out
        except Exception as exc:
            errors.append({"path": str(path), "error": f"{type(exc).__name__}: {exc}"})
    save_manifest(manifest)
    return {"status": "OK" if not errors else "PARTIAL", "attempted": len(files), "synced": synced, "errors": errors}


def storage_summary() -> dict:
    ensure_dirs()
    total = 0
    files = 0
    for p in INTRADAY_ROOT.rglob("*.parquet"):
        files += 1
        total += p.stat().st_size
    m = load_manifest()
    drive = drive_status()
    return {
        "local_root": _relative_or_absolute(PERSIST_ROOT),
        "local_files": files,
        "local_gb": round(total / (1024 ** 3), 4),
        "manifest_files": len(m.get("files", {})),
        "google_drive": drive,
    }
