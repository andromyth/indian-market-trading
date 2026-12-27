#!/usr/bin/env python3
"""Freeze SIP+ORB inputs and put every bar file on one split basis.

Production archives on Drive are only read. `prepare` restores a frozen
snapshot (or builds it once from the archives), then writes a split-adjusted
copy for the unchanged discovery harness. The snapshot holds unadjusted,
pre-cutoff bars, so the action table can change without changing the data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from threading import local

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts import intraday_sip_orb_discovery as S  # noqa: E402

ARCH5 = "production_data/nse_official/intraday_seed/olo_5m_archive/symbols"
ARCH1 = "production_data/nse_official/intraday_seed/olo_minute_archive/symbols"
FNO = "production_data/nse_official/fno"
FNO_NAMES = ("fno_daily_features_2024_2026.parquet", "fno_daily_features_2026.parquet")
NIFTY = "Kaggle_5m_Equity_Source/NIFTY 50_5minute.csv"
SNAPSHOTS = "models/intraday_liquid_mis/sip_orb_discovery/snapshots"
OUTPUTS = "models/intraday_liquid_mis/sip_orb_discovery"
INDEXES = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY", "NIFTYNXT50", "NIFTY50"}
ACTIONS = REPO / "scripts" / "sip_orb_corporate_actions.csv"
FOLDER = "application/vnd.google-apps.folder"


def timestamps(df: pd.DataFrame) -> pd.DatetimeIndex:
    cols = {str(c).strip().lower(): c for c in df.columns}
    name = cols.get("timestamp", cols.get("datetime"))
    idx = pd.DatetimeIndex(pd.to_datetime(df[name] if name is not None else df.index, errors="coerce"))
    return idx.tz_localize(S.IST) if idx.tz is None else idx.tz_convert(S.IST)


def load_events(path: Path = ACTIONS) -> dict[str, list[tuple[pd.Timestamp, float | None, str]]]:
    out: dict = {}
    for row in pd.read_csv(path).sort_values("ex_date").itertuples():
        factor = None if pd.isna(row.factor) else float(row.factor)
        out.setdefault(row.symbol, []).append((pd.Timestamp(row.ex_date, tz=S.IST), factor, row.kind))
    return out


def adjust_frame(df: pd.DataFrame, events: list) -> tuple[pd.DataFrame, list[dict]]:
    """Back-adjust only where the raw price break is actually present."""
    ts = timestamps(df)
    df = df.loc[~ts.isna()]
    ts = ts[~ts.isna()]
    order = np.argsort(ts.asi8, kind="stable")
    df, ts = df.iloc[order].copy(), ts[order]
    cols = {str(c).strip().lower(): c for c in df.columns}
    prices = [cols[k] for k in ("open", "high", "low", "close")]
    volume = cols["volume"]
    for c in prices + [volume]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    applied = []
    for ex, factor, kind in events:
        before = np.asarray(ts < ex)
        if not before.any() or before.all():
            continue
        ratio = float(df.loc[~before, cols["open"]].iloc[0] / df.loc[before, cols["close"]].iloc[-1])
        if not np.isfinite(ratio) or ratio <= 0:
            continue
        if factor is None:  # demerger: price only, observed ratio
            if ratio >= 0.9:
                continue
            use = ratio
        else:
            if abs(np.log(ratio / factor)) >= abs(np.log(ratio)):
                continue  # already adjusted at source
            use = factor
            df.loc[before, volume] = df.loc[before, volume].to_numpy() / factor
        for c in prices:
            df.loc[before, c] = df.loc[before, c].to_numpy() * use
        applied.append({"ex_date": str(ex.date()), "kind": kind, "factor": round(use, 6), "raw_ratio": round(ratio, 4)})
    return df, applied


def _bar_files(root: Path, rel: str) -> dict[str, Path]:
    out = {}
    for d in sorted((root / rel).glob("symbol=*")):
        sym = d.name.split("=", 1)[1]
        exact = d / f"{sym}.parquet"
        files = sorted(d.glob("*.parquet"))
        if exact.is_file() or files:
            out[sym.strip().upper()] = exact if exact.is_file() else files[0]
    return out


def freeze(raw: Path, snap: Path) -> None:
    """Copy inputs, keeping only pre-cutoff bars. 1m files become open-stamped 5m."""
    shutil.copytree(raw, snap, dirs_exist_ok=True)
    for sym, path in _bar_files(snap, ARCH5).items():
        if "__NIFTY" in sym:
            continue  # benchmark fallback; the harness applies its own cutoff
        df = pd.read_parquet(path)
        df.loc[np.asarray(timestamps(df) < S.CUTOFF)].to_parquet(path)
    for path in _bar_files(snap, ARCH1).values():
        bars = S.resample_1m_to_5m_pre_cutoff(pd.read_parquet(path))
        if len(bars):
            bars.index = bars.index - pd.Timedelta(minutes=5)
        bars.index.name = "timestamp"
        bars.to_parquet(path)


def adjust_root(snap: Path, out: Path, events: dict) -> dict:
    shutil.copytree(snap, out, dirs_exist_ok=True)
    applied, breaks = [], []
    for rel in (ARCH5, ARCH1):
        for sym, path in _bar_files(out, rel).items():
            if "__NIFTY" in sym or sym in INDEXES:
                continue
            df = pd.read_parquet(path)
            if df.empty:
                continue
            df, done = adjust_frame(df, events.get(sym, []))
            if done:
                df.to_parquet(path)
                applied += [{"symbol": sym, "archive": rel.split("/")[-2], **a} for a in done]
            cols = {str(c).strip().lower(): c for c in df.columns}
            day = timestamps(df).normalize()
            daily = df.groupby(day).agg(o=(cols["open"], "first"), c=(cols["close"], "last"))
            gap = daily.index.to_series().diff().dt.days
            ratio = daily["o"] / daily["c"].shift(1)
            for d in daily.index[(ratio < 0.70) & (gap <= 4)]:
                breaks.append({"symbol": sym, "archive": rel.split("/")[-2], "date": str(d.date()),
                               "ratio": round(float(ratio[d]), 4)})
    checks = []
    five, one = _bar_files(out, ARCH5), _bar_files(out, ARCH1)
    for sym in sorted(set(five) & set(one)):
        a = S._frame(five[sym])
        b = S.resample_1m_to_5m_pre_cutoff(pd.read_parquet(one[sym]))
        m = a.loc[a.index < S.CUTOFF, ["Close"]].join(b[["Close"]], how="inner", lsuffix="_5m", rsuffix="_1m")
        if len(m):
            diff = (m["Close_5m"] - m["Close_1m"]).abs()
            checks.append({"symbol": sym, "bars": int(len(m)), "median_abs_diff": round(float(diff.median()), 4),
                           "median_rel_diff": round(float((diff / m["Close_5m"]).median()), 6),
                           "share_bars_off_1pct": round(float((diff / m["Close_5m"] > 0.01).mean()), 4)})
    return {"actions_applied": applied, "unexplained_breaks": breaks, "cross_check_after_adjustment": checks}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


class Drive:
    def __init__(self) -> None:
        from google.auth.transport.requests import Request
        from google.oauth2.credentials import Credentials

        self.creds = Credentials.from_authorized_user_info(
            json.loads(os.environ["GOOGLE_OAUTH_TOKEN_JSON"]), scopes=["https://www.googleapis.com/auth/drive"])
        if not self.creds.valid:
            self.creds.refresh(Request())
        self.root = os.environ["GOOGLE_DRIVE_ROOT_ID"]
        self._tls = local()

    def svc(self):
        from googleapiclient.discovery import build

        if not hasattr(self._tls, "svc"):
            self._tls.svc = build("drive", "v3", credentials=self.creds, cache_discovery=False)
        return self._tls.svc

    def children(self, fid: str) -> list[dict]:
        out, page = [], None
        while True:
            r = self.svc().files().list(
                q=f"'{fid}' in parents and trashed = false", pageSize=1000, pageToken=page,
                fields="nextPageToken,files(id,name,mimeType)", supportsAllDrives=True,
                includeItemsFromAllDrives=True).execute(num_retries=5)
            out += r.get("files", [])
            page = r.get("nextPageToken")
            if not page:
                return out

    def folder(self, path: str, create: bool = False) -> str | None:
        cur = self.root
        for seg in path.split("/"):
            hit = [x for x in self.children(cur) if x["name"] == seg and x["mimeType"] == FOLDER]
            if hit:
                cur = hit[0]["id"]
            elif create:
                cur = self.svc().files().create(
                    body={"name": seg, "mimeType": FOLDER, "parents": [cur]}, fields="id",
                    supportsAllDrives=True).execute()["id"]
            else:
                return None
        return cur

    def download(self, fid: str, dest: Path) -> None:
        from googleapiclient.http import MediaIoBaseDownload

        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("wb") as fh:
            dl = MediaIoBaseDownload(fh, self.svc().files().get_media(fileId=fid, supportsAllDrives=True),
                                     chunksize=64 << 20)
            done = False
            while not done:
                _, done = dl.next_chunk(num_retries=5)

    def upload(self, parent: str, path: Path) -> None:
        from googleapiclient.http import MediaFileUpload

        media = MediaFileUpload(str(path), mimetype="application/octet-stream", resumable=True, chunksize=64 << 20)
        old = [x for x in self.children(parent) if x["name"] == path.name]
        if old:
            req = self.svc().files().update(fileId=old[0]["id"], media_body=media, supportsAllDrives=True)
        else:
            req = self.svc().files().create(body={"name": path.name, "parents": [parent]}, media_body=media,
                                            fields="id", supportsAllDrives=True)
        response = None
        while response is None:
            _, response = req.next_chunk(num_retries=5)


def fetch_inputs(drive: Drive, root: Path) -> None:
    """Same selection rules as the original workflow download step."""
    tasks = []
    fno_union: set[str] = set()
    fno_id = drive.folder(FNO)
    for it in drive.children(fno_id) if fno_id else []:
        if it["name"] in FNO_NAMES:
            dest = root / FNO / it["name"]
            drive.download(it["id"], dest)
            f = pd.read_parquet(dest, columns=["symbol", "date"])
            f = f.loc[pd.to_datetime(f["date"], errors="coerce").dt.tz_localize(None) < pd.Timestamp(S.CUTOFF_STR)]
            fno_union |= set(f["symbol"].astype(str).str.strip().str.upper().str.replace(".NS", "", regex=False))
    kag = drive.folder(NIFTY.split("/")[0])
    tasks += [(x["id"], root / NIFTY) for x in (drive.children(kag) if kag else []) if x["name"] == NIFTY.split("/")[1]]

    def pick(rel: str, sf: dict) -> list:
        items = drive.children(sf["id"])
        sym = sf["name"].split("=", 1)[1]
        if sym == "__NIFTY50__":
            names = ("nifty50_5m_merged_close_only.parquet", "nifty50_kaggle_5m_close_only.parquet")
            hits = [x for x in items if x["name"] in names]
        else:
            hits = ([x for x in items if x["name"] == f"{sym}.parquet"]
                    or [x for x in items if x["name"].endswith(".parquet")][:1])
        return [(h["id"], root / rel / sf["name"] / h["name"]) for h in hits]

    def folders(rel: str) -> list:
        fid = drive.folder(rel)
        if not fid:
            raise RuntimeError(f"Missing Drive folder: {rel}")
        return [x for x in drive.children(fid) if x["mimeType"] == FOLDER and x["name"].startswith("symbol=")]

    five = folders(ARCH5)
    names = {f["name"].split("=", 1)[1].strip().upper() for f in five}
    names = {n for n in names if "__NIFTY" not in n and n not in INDEXES}
    meta = root / "research_meta"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "archive_symbols.json").write_text(json.dumps({"symbols": sorted(names)}))
    wanted = (fno_union - names) | set(sorted(names & fno_union)[:3])
    one = [f for f in folders(ARCH1) if f["name"].split("=", 1)[1].strip().upper() in wanted]
    with ThreadPoolExecutor(12) as pool:
        for rel, group in ((ARCH5, five), (ARCH1, one)):
            for found in pool.map(lambda sf, rel=rel: pick(rel, sf), group):
                tasks += found
        print(f"Downloading {len(tasks)} files", flush=True)
        list(pool.map(lambda t: drive.download(*t), tasks))


def prepare(args: argparse.Namespace) -> None:
    work, out_dir = Path(args.work), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    drive = Drive()
    if args.raw_only:
        fetch_inputs(drive, work / "adjusted")
        return
    snap, tar, manifest = work / "snapshot", work / "snapshot.tar", work / "manifest.json"
    remote = drive.folder(f"{SNAPSHOTS}/{args.snapshot_id}")
    files = {x["name"]: x["id"] for x in drive.children(remote)} if remote else {}
    if "manifest.json" in files:  # manifest is written last, so it marks a complete snapshot
        drive.download(files["manifest.json"], manifest)
        drive.download(files["snapshot.tar"], tar)
        info = json.loads(manifest.read_text())
        if sha256(tar) != info["sha256"]:
            raise RuntimeError("Frozen snapshot checksum mismatch")
        with tarfile.open(tar) as t:
            t.extractall(snap, filter="data")
        info["source"] = "restored"
    else:
        fetch_inputs(drive, work / "raw")
        freeze(work / "raw", snap)
        shutil.rmtree(work / "raw")
        with tarfile.open(tar, "w") as t:
            t.add(snap, arcname=".")
        info = {"snapshot_id": args.snapshot_id, "sha256": sha256(tar), "bytes": tar.stat().st_size,
                "created_at": datetime.now(timezone.utc).isoformat(), "cutoff": S.CUTOFF_STR}
        manifest.write_text(json.dumps(info, indent=2))
        remote = drive.folder(f"{SNAPSHOTS}/{args.snapshot_id}", create=True)
        drive.upload(remote, tar)
        drive.upload(remote, manifest)
        info["source"] = "built"
    tar.unlink()
    report = {"snapshot": info, "actions_table_sha256": sha256(ACTIONS),
              **adjust_root(snap, work / "adjusted", load_events())}
    (out_dir / "data_prep.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"snapshot": info, "applied": len(report["actions_applied"]),
                      "unexplained_breaks": len(report["unexplained_breaks"]),
                      "cross_check": report["cross_check_after_adjustment"]}), flush=True)
    bad = [c for c in report["cross_check_after_adjustment"] if c["median_rel_diff"] > 0.005]
    if bad:
        raise RuntimeError(f"Archives still on different price bases: {bad}")


def upload(args: argparse.Namespace) -> None:
    drive = Drive()
    remote = drive.folder(f"{OUTPUTS}/{args.run_id}", create=True)
    for path in sorted(Path(args.out_dir).glob("*")):
        if path.is_file():
            drive.upload(remote, path)
            print(f"UPLOADED {OUTPUTS}/{args.run_id}/{path.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--work", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--snapshot-id", required=True)
    p.add_argument("--raw-only", action="store_true")
    p.set_defaults(func=prepare)
    u = sub.add_parser("upload")
    u.add_argument("--out-dir", required=True)
    u.add_argument("--run-id", required=True)
    u.set_defaults(func=upload)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
