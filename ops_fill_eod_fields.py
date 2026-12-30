"""Add open, low, volume and 20D support to the published universe. No re-ranking."""
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

import all_nse_delivery_model as adm
from persistent_store import GoogleDriveStore

NEW = ["open", "low", "volume", "support_price_20d"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def upload(store, local, remote, mime):
    result = store.upload_or_update(local, remote, mime_type=mime)
    if str(result.get("status", "")).upper() != "OK":
        raise SystemExit(f"Upload not confirmed: {remote}")


def main():
    work = Path("/tmp/fill_eod")
    work.mkdir(parents=True, exist_ok=True)
    univ = work / "LIVE_SWING_V3_1_UNIVERSE_LATEST.parquet"
    status_file = work / "LIVE_SWING_V3_1_STATUS.json"
    adm._drive_download(adm.SWING_V3_1_PRECOMPUTED_UNIVERSE_REMOTE, univ)
    adm._drive_download(adm.SWING_V3_1_PRECOMPUTED_STATUS_REMOTE, status_file)
    status_before = status_file.read_bytes()
    status = json.loads(status_before)
    old_sha = sha(univ)
    if status.get("universe_sha256") != old_sha:
        raise SystemExit("Published file and status disagree. Nothing changed.")
    old = pd.read_parquet(univ)
    if set(NEW) <= set(old.columns):
        print("Fields already present. Nothing changed.")
        return

    session = status["session_date"]
    scored = adm.score_swing_v3_snapshot(date.fromisoformat(session))[0]
    source = scored.assign(symbol=scored.symbol.astype(str).str.strip().str.upper()).set_index("symbol")
    keys = old.symbol.astype(str).str.strip().str.upper()
    if not keys.isin(source.index).all():
        raise SystemExit("Some published symbols are missing from the snapshot. Nothing changed.")
    if not np.allclose(source.close.reindex(keys).to_numpy(float), old.close.to_numpy(float),
                       rtol=1e-6, atol=0.005, equal_nan=True):
        raise SystemExit("Snapshot closes differ from published closes. Nothing changed.")

    store = GoogleDriveStore()
    backup = f"{adm.SWING_V3_1_DRIVE_DIR}/backups/{session}_{old_sha[:8]}"
    upload(store, univ, f"{backup}/{univ.name}", "application/octet-stream")
    upload(store, status_file, f"{backup}/{status_file.name}", "application/json")

    new = old.copy()
    for col in NEW:
        new[col] = source[col].reindex(keys).to_numpy()
    new.to_parquet(univ, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(univ)[list(old.columns)], old)
    status["universe_sha256"] = sha(univ)
    status_file.write_text(json.dumps(status, indent=2), encoding="utf-8")

    check = work / "status_now.json"
    adm._drive_download(adm.SWING_V3_1_PRECOMPUTED_STATUS_REMOTE, check)
    if check.read_bytes() != status_before:
        raise SystemExit("Publication changed while this ran. Live files left alone.")
    upload(store, univ, adm.SWING_V3_1_PRECOMPUTED_UNIVERSE_REMOTE, "application/octet-stream")
    upload(store, status_file, adm.SWING_V3_1_PRECOMPUTED_STATUS_REMOTE, "application/json")
    print(f"Session {session}: {len(new)} rows. Filled: " +
          ", ".join(f"{c}={int(new[c].notna().sum())}" for c in NEW))


if __name__ == "__main__":
    main()
