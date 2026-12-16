#!/usr/bin/env python3
"""Production target-portfolio and rebalance blotter generator for blend_ma10_mom60.

Frozen Strategy Contract (validated across 2016-01-01..2026-05-06 & 2026-05-07..2026-12-15):
- Universe : NSE cash equities (series == 'EQ', isin LIKE 'INE%01%'), Non-F&O PIT,
             is_return_clean == True, close >= INR 20, 20d ADV >= INR 2 Cr.
- Signal   : blend_ma10_mom60 = 0.70 * pct_rank(deliv_ma10) + 0.30 * pct_rank(ret_60)
- Selection: Top-50 with hysteresis (keep existing holdings ranked <= 150, fill to 50)
- Weights  : Inverse 20d realized volatility, capped at 5.0% per stock
- Execution: Next session (t+1) open or VWAP/close
"""
from __future__ import annotations

import argparse
import io
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd
import requests

from nse_corporate_actions_layer import (
    DEFAULT_CACHE_DIR,
    apply_corporate_actions,
    fetch_all_nse_corporate_actions,
    map_ca_to_security_uid,
)
from nse_delivery_data_layer import RESEARCH_SERIES, SERIES_PRIORITY, fetch_mto_delivery_day

IST = ZoneInfo("Asia/Kolkata")

CA_FULL_PATH = DEFAULT_CACHE_DIR / "nse_corporate_actions_2016_20261215.parquet"
ADJ_FULL_PATH = DEFAULT_CACHE_DIR / "ALL_NSE_CASH_EQUITY_ADJUSTED_2016_20261215.parquet"
DELIV_FULL_PATH = DEFAULT_CACHE_DIR / "nse_delivery_2016_20261215.parquet"
FNO_HIST_PATH = DEFAULT_CACHE_DIR / "fno_daily_features_history_2016_2026.parquet"
FNO_2026_PATH = DEFAULT_CACHE_DIR / "fno_daily_features_2026.parquet"
FNO_CUR_PATH = DEFAULT_CACHE_DIR / "fno_current_underlyings_2026.parquet"
DEFAULT_STATE_PATH = DEFAULT_CACHE_DIR / "blend_ma10_mom60_portfolio_state.json"

REMOTE_NSE_OFFICIAL = "production_data/nse_official"
FNO_LIST_URL = "https://www.nseindia.com/static/products-services/equity-derivatives-list-underlyings-information"

ENTER_TOP_N = 50
EXIT_RANK = 150
MAX_WEIGHT = 0.05
MIN_PRICE = 20.0
MIN_ADV_INR = 20_000_000.0


def compute_inv_vol_weights(
    vols: pd.Series | np.ndarray,
    *,
    max_weight: float = MAX_WEIGHT,
    fallback_vol: float = 0.02,
) -> np.ndarray:
    """Compute inverse-volatility weights capped iteratively at `max_weight`."""
    s = pd.to_numeric(pd.Series(vols), errors="coerce")
    med = s.median()
    fb = float(med) if pd.notna(med) and med > 0 else fallback_vol
    inv = (1.0 / s.fillna(fb).clip(lower=0.005)).to_numpy(dtype=float)
    if len(inv) == 0:
        return inv
    w = inv / inv.sum()
    if len(w) * max_weight < 1.0 - 1e-9:
        return np.ones(len(w), dtype=float) / len(w)
    for _ in range(10):
        over = w > max_weight
        if not over.any():
            break
        excess = float((w[over] - max_weight).sum())
        w[over] = max_weight
        under = ~over
        if under.any() and w[under].sum() > 0:
            w[under] += excess * (w[under] / w[under].sum())
    return w / w.sum()


def select_top_n_with_hysteresis(
    ranked_df: pd.DataFrame,
    held_uids: set[str] | list[str],
    *,
    enter_n: int = ENTER_TOP_N,
    exit_rank: int = EXIT_RANK,
) -> pd.DataFrame:
    """Select target holdings from a score-sorted DataFrame using rank hysteresis."""
    work = ranked_df.sort_values("blend_ma10_mom60", ascending=False).reset_index(drop=True).copy()
    work["rank"] = np.arange(1, len(work) + 1)
    rank_map = dict(zip(work["security_uid"], work["rank"]))

    kept = [uid for uid in held_uids if rank_map.get(uid, 10**9) <= exit_rank]
    kept_set = set(kept)
    selected = list(kept)
    for uid in work["security_uid"]:
        if len(selected) >= enter_n:
            break
        if uid not in kept_set:
            selected.append(uid)
            kept_set.add(uid)

    out = work[work["security_uid"].isin(kept_set)].copy()
    out["was_held"] = out["security_uid"].isin(set(held_uids))
    return out.sort_values("rank").reset_index(drop=True)


def build_trade_blotter(
    target_df: pd.DataFrame,
    current_weights: dict[str, dict],
    *,
    capital_inr: float,
    min_trade_delta_wt: float = 0.0025,
    upcoming_ca_map: dict[str, str] | None = None,
    adv_warn_pct: float = 5.0,
) -> pd.DataFrame:
    """Compute BUY/SELL/REWEIGHT/HOLD orders with SELL-first sequencing and pre-trade guards."""
    target_map = target_df.set_index("security_uid").to_dict("index")
    all_uids = sorted(set(current_weights.keys()) | set(target_map.keys()))
    ca_map = upcoming_ca_map or {}

    rows = []
    for uid in all_uids:
        cur_info = current_weights.get(uid, {})
        cur_w = float(cur_info.get("weight", 0.0))
        tgt_info = target_map.get(uid)
        tgt_w = float(tgt_info["target_weight"]) if tgt_info else 0.0
        delta_w = tgt_w - cur_w

        if cur_w == 0.0 and tgt_w > 0.0:
            action = "BUY"
            exec_seq = "4_BUY_NEW"
        elif cur_w > 0.0 and tgt_w == 0.0:
            action = "SELL"
            exec_seq = "1_SELL_EXIT"
        elif abs(delta_w) >= min_trade_delta_wt:
            action = "REWEIGHT"
            exec_seq = "2_SELL_TRIM" if delta_w < 0 else "3_BUY_ADD"
        else:
            action = "HOLD"
            exec_seq = "9_HOLD"

        ref = tgt_info if tgt_info is not None else cur_info
        symbol = str(ref.get("symbol", uid.split("_", 1)[-1]))
        close_px = float(ref.get("close", np.nan))
        adv_inr = float(ref.get("adv_20d_inr", np.nan))
        notional_inr = delta_w * capital_inr
        est_shares = int(round(notional_inr / close_px)) if np.isfinite(close_px) and close_px > 0 else 0
        pct_of_adv = (
            abs(notional_inr) / adv_inr * 100.0
            if np.isfinite(adv_inr) and adv_inr > 0
            else np.nan
        )
        circuit_locked = bool(tgt_info.get("is_circuit_locked", False)) if tgt_info else bool(cur_info.get("is_circuit_locked", False))
        ca_note = ca_map.get(uid) or ca_map.get(symbol, "")

        flags: list[str] = []
        if action != "HOLD":
            if circuit_locked:
                flags.append("CIRCUIT_LOCK_RISK")
            if np.isfinite(pct_of_adv) and pct_of_adv > adv_warn_pct:
                flags.append(f"PCT_OF_ADV_GT_{adv_warn_pct:g}")
        if ca_note:
            flags.append(f"UPCOMING_CA({ca_note})")

        rows.append(
            {
                "security_uid": uid,
                "symbol": symbol,
                "action": action,
                "exec_sequence": exec_seq,
                "rank": int(tgt_info["rank"]) if tgt_info is not None else np.nan,
                "current_wt_%": round(cur_w * 100.0, 2),
                "target_wt_%": round(tgt_w * 100.0, 2),
                "delta_wt_%": round(delta_w * 100.0, 2),
                "close": round(close_px, 2) if np.isfinite(close_px) else np.nan,
                "notional_inr": round(notional_inr, 0),
                "est_shares": est_shares,
                "adv_cr": round(adv_inr / 1e7, 2) if np.isfinite(adv_inr) else np.nan,
                "pct_of_adv": round(pct_of_adv, 2) if np.isfinite(pct_of_adv) else np.nan,
                "is_circuit_locked": circuit_locked,
                "pre_trade_flag": "; ".join(flags) if flags else "OK",
                "deliv_ma10": round(float(tgt_info["deliv_ma10"]), 2) if tgt_info else np.nan,
                "ret_60_%": round(float(tgt_info["ret_60"]) * 100.0, 2) if tgt_info else np.nan,
                "score": round(float(tgt_info["blend_ma10_mom60"]), 4) if tgt_info else np.nan,
            }
        )

    blotter = pd.DataFrame(rows)
    blotter = blotter.sort_values(["exec_sequence", "rank", "symbol"]).reset_index(drop=True)
    return blotter


def _load_upcoming_ca_warnings(signal_date: pd.Timestamp, ca_path: Path = CA_FULL_PATH, horizon_days: int = 7) -> dict[str, str]:
    """Return symbol -> summary string for corporate actions ex within `horizon_days` after `signal_date`."""
    if not ca_path.exists() or ca_path.stat().st_size == 0:
        return {}
    try:
        ca = pd.read_parquet(ca_path)
    except Exception:
        return {}
    if ca.empty or "ex_date" not in ca.columns or "symbol" not in ca.columns:
        return {}
    ca = ca.copy()
    ca["ex_dt"] = pd.to_datetime(ca["ex_date"], errors="coerce").dt.normalize()
    lo = signal_date.normalize()
    hi = lo + pd.Timedelta(days=horizon_days)
    win = ca[(ca["ex_dt"] > lo) & (ca["ex_dt"] <= hi)].sort_values("ex_dt")
    out: dict[str, str] = {}
    for _, r in win.iterrows():
        sym = str(r.get("symbol", "")).strip().upper()
        if not sym or sym in out:
            continue
        subj = str(r.get("subject", "CA")).strip()
        if len(subj) > 38:
            subj = subj[:35] + "..."
        out[sym] = f"{r['ex_dt'].date().isoformat()} {subj}"
    return out


def _drive_store_if_ready(*, require_write: bool = False):
    try:
        from persistent_store import GoogleDriveStore, drive_status

        st = drive_status(require_write=require_write)
        if not st.get("configured") or st.get("reachable") is False:
            return None
        if require_write and st.get("write_ready") is False:
            return None
        return GoogleDriveStore()
    except Exception:
        return None


def _ensure_local_from_drive(store, local_path: Path, remote_rel: str) -> None:
    if local_path.exists() and local_path.stat().st_size > 0:
        return
    if store is None:
        return
    hit = store._find_remote(remote_rel) if hasattr(store, "_find_remote") else None
    if not hit:
        parts = [p for p in remote_rel.strip("/").split("/") if p]
        parent = store.root_id
        for part in parts[:-1]:
            f = store._find_child(parent, part, "application/vnd.google-apps.folder")
            if not f:
                return
            parent = f["id"]
        hit = store._find_child(parent, parts[-1])
    if hit:
        from persistent_store import download_drive_file_with_retry

        print(f"Downloading {remote_rel} from Drive...", flush=True)
        download_drive_file_with_retry(store.service, hit["id"], local_path, remote_rel)


def _normalize_udiff_cash_rows(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Normalize newly fetched CM-UDiFF bhavcopy rows into the base cash schema."""
    if raw_df is None or raw_df.empty:
        return pd.DataFrame()
    x = raw_df.copy()
    isin_col = "isin" if "isin" in x.columns else ("ISIN" if "ISIN" in x.columns else None)
    if isin_col is None:
        return pd.DataFrame()
    x["symbol"] = x["symbol"].astype(str).str.strip().str.upper()
    x["series"] = x["series"].astype(str).str.strip().str.upper()
    x["isin"] = x[isin_col].astype(str).str.strip().str.upper()
    x["date"] = pd.to_datetime(x["date"], errors="coerce").dt.normalize()
    x = x[
        x["series"].isin(RESEARCH_SERIES)
        & x["isin"].str.startswith("INE")
        & (x["isin"].str.slice(7, 9) == "01")
    ].copy()
    if x.empty:
        return pd.DataFrame()

    for col in ("open", "high", "low", "close", "prev_close", "volume", "traded_value", "num_trades"):
        if col not in x.columns:
            x[col] = np.nan
        x[col] = pd.to_numeric(x[col], errors="coerce")
    x["last"] = pd.to_numeric(x["ltp"] if "ltp" in x.columns else x["close"], errors="coerce")
    x["research_price"] = x["close"]
    x = x[x["close"] > 0].copy()
    x["canonical_symbol"] = x["symbol"]
    x["security_uid"] = x["isin"].str.slice(0, 9) + "_" + x["symbol"]
    x["economic_security_id"] = "ISIN:" + x["isin"]
    x["listing_id"] = "ISIN:" + x["isin"] + "|SERIES:" + x["series"] + "|SYMBOL:" + x["symbol"]
    x["sp"] = x["series"].map(SERIES_PRIORITY).fillna(99)
    x = (
        x.sort_values(["security_uid", "date", "sp"])
        .drop_duplicates(["security_uid", "date"], keep="first")
        .drop(columns=["sp"])
    )
    cols = [
        "security_uid", "canonical_symbol", "symbol", "date", "series", "isin",
        "economic_security_id", "listing_id", "open", "high", "low", "close",
        "last", "prev_close", "research_price", "volume", "traded_value", "num_trades",
    ]
    return x[cols].reset_index(drop=True)


def refresh_incremental_data(
    *,
    target_end: date | None = None,
    adj_path: Path = ADJ_FULL_PATH,
    deliv_path: Path = DELIV_FULL_PATH,
    ca_path: Path = CA_FULL_PATH,
) -> tuple[bool, list[date]]:
    """Fetch any new EOD bhavcopy + MTO delivery + CA days after max persisted date."""
    from nse_data_layer import fetch_nse_eod_bhavcopy

    store = _drive_store_if_ready(require_write=False)
    DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_local_from_drive(store, adj_path, f"{REMOTE_NSE_OFFICIAL}/{adj_path.name}")
    _ensure_local_from_drive(store, deliv_path, f"{REMOTE_NSE_OFFICIAL}/{deliv_path.name}")
    _ensure_local_from_drive(store, ca_path, f"{REMOTE_NSE_OFFICIAL}/{ca_path.name}")
    _ensure_local_from_drive(store, FNO_HIST_PATH, f"{REMOTE_NSE_OFFICIAL}/fno/{FNO_HIST_PATH.name}")
    _ensure_local_from_drive(store, FNO_2026_PATH, f"{REMOTE_NSE_OFFICIAL}/fno/{FNO_2026_PATH.name}")
    _ensure_local_from_drive(store, FNO_CUR_PATH, f"{REMOTE_NSE_OFFICIAL}/fno/{FNO_CUR_PATH.name}")

    con = duckdb.connect()
    max_cash_d = pd.Timestamp(
        con.execute(f"SELECT MAX(date) FROM read_parquet('{str(adj_path).replace(chr(39), chr(39)*2)}')").fetchone()[0]
    ).date()
    con.close()

    end_d = target_end or datetime.now(IST).date()
    if end_d <= max_cash_d:
        print(f"Incremental refresh: up to date (max_date={max_cash_d}).", flush=True)
        return False, []

    new_cash_frames: list[pd.DataFrame] = []
    new_deliv_frames: list[pd.DataFrame] = []
    added_dates: list[date] = []
    session = requests.Session()
    cur = max_cash_d + timedelta(days=1)

    while cur <= end_d:
        if cur.weekday() >= 5:
            cur += timedelta(days=1)
            continue
        try:
            eod = fetch_nse_eod_bhavcopy(cur, sync_drive=False)
        except Exception as exc:
            print(f"Skip EOD {cur}: {exc}", flush=True)
            cur += timedelta(days=1)
            continue
        deliv_df, d_status, _ = fetch_mto_delivery_day(cur, session=session, retries=2, timeout=20)
        cash_day = _normalize_udiff_cash_rows(eod)
        if not cash_day.empty and d_status == "OK" and not deliv_df.empty:
            deliv_day = deliv_df[deliv_df["series"].isin(RESEARCH_SERIES)].copy()
            deliv_day["sp"] = deliv_day["series"].map(SERIES_PRIORITY).fillna(99)
            deliv_day = (
                deliv_day.sort_values(["symbol", "date", "sp"])
                .drop_duplicates(["symbol", "date"], keep="first")[
                    ["symbol", "date", "series", "traded_qty", "delivery_qty", "delivery_pct"]
                ]
            )
            new_cash_frames.append(cash_day)
            new_deliv_frames.append(deliv_day)
            added_dates.append(cur)
            print(f"Fetched new session {cur}: cash={len(cash_day):,} deliv={len(deliv_day):,}", flush=True)
        cur += timedelta(days=1)

    if not added_dates:
        print(f"Incremental refresh: no complete new EOD+MTO sessions after {max_cash_d}.", flush=True)
        return False, []

    # Update CA archive for the new date range
    ca_old = pd.read_parquet(ca_path)
    ca_new = fetch_all_nse_corporate_actions(max_cash_d + timedelta(days=1), max(added_dates))
    ca_all = (
        pd.concat([ca_old, ca_new], ignore_index=True)
        .drop_duplicates(subset=["symbol", "series", "isin", "ex_date", "subject"])
        .reset_index(drop=True)
    )
    ca_all.to_parquet(ca_path, index=False)

    # Combine raw cash columns, map historical security_uid for known ISIN/symbols, and re-apply CA
    base_cols = [
        "security_uid", "canonical_symbol", "symbol", "date", "series", "isin",
        "economic_security_id", "listing_id", "open", "high", "low", "close",
        "last", "prev_close", "research_price", "volume", "traded_value", "num_trades",
    ]
    existing_adj = pd.read_parquet(adj_path, columns=base_cols)
    existing_adj["date"] = pd.to_datetime(existing_adj["date"]).dt.normalize()

    new_cash = pd.concat(new_cash_frames, ignore_index=True)
    # Reuse historical security_uid by isin or (symbol, isin9) when known
    isin_uid = existing_adj.drop_duplicates("isin").set_index("isin")["security_uid"].to_dict()
    sym9_uid = (
        existing_adj.assign(isin9=existing_adj["isin"].str.slice(0, 9))
        .drop_duplicates(["symbol", "isin9"])
        .set_index(["symbol", "isin9"])["security_uid"]
        .to_dict()
    )
    mapped_uids = []
    for sym, isin, fallback_uid in zip(new_cash["symbol"], new_cash["isin"], new_cash["security_uid"]):
        uid = isin_uid.get(isin) or sym9_uid.get((sym, isin[:9])) or fallback_uid
        mapped_uids.append(uid)
    new_cash["security_uid"] = mapped_uids

    combined_cash = (
        pd.concat([existing_adj, new_cash], ignore_index=True)
        .drop_duplicates(["security_uid", "date"], keep="last")
        .sort_values(["security_uid", "date"])
        .reset_index(drop=True)
    )
    uid_pairs = (
        combined_cash.groupby(["symbol", "isin", "security_uid"], as_index=False)["date"]
        .max()
        .rename(columns={"date": "dmax"})
    )
    uid_pairs["isin9"] = uid_pairs["isin"].str.slice(0, 9)
    ca_mapped = map_ca_to_security_uid(ca_all, uid_pairs)
    adj_updated = apply_corporate_actions(combined_cash, ca_mapped)
    tmp_adj = adj_path.with_suffix(".tmp.parquet")
    adj_updated.to_parquet(tmp_adj, index=False)
    tmp_adj.replace(adj_path)

    deliv_old = pd.read_parquet(deliv_path)
    deliv_old["date"] = pd.to_datetime(deliv_old["date"]).dt.normalize()
    deliv_all = (
        pd.concat([deliv_old] + new_deliv_frames, ignore_index=True)
        .drop_duplicates(["symbol", "date"], keep="last")
        .sort_values(["date", "symbol"])
        .reset_index(drop=True)
    )
    tmp_del = deliv_path.with_suffix(".tmp.parquet")
    deliv_all.to_parquet(tmp_del, index=False)
    tmp_del.replace(deliv_path)

    print(f"Updated adjusted cash ({len(adj_updated):,}) & delivery ({len(deliv_all):,}) through {max(added_dates)}.", flush=True)
    return True, added_dates


def load_eligible_signal_panel(
    *,
    as_of: date | None = None,
    lookback_days: int = 160,
    adj_path: Path = ADJ_FULL_PATH,
    deliv_path: Path = DELIV_FULL_PATH,
    fno_hist_path: Path = FNO_HIST_PATH,
    fno_2026_path: Path = FNO_2026_PATH,
) -> pd.DataFrame:
    """Load recent window (or full history when seeding) and compute blend_ma10_mom60."""
    con = duckdb.connect()
    con.execute("PRAGMA threads=8")
    adj_sql = str(adj_path).replace("'", "''")
    del_sql = str(deliv_path).replace("'", "''")
    h_sql = str(fno_hist_path).replace("'", "''")
    c_sql = str(fno_2026_path).replace("'", "''")

    max_d_clause = f"AND a.date <= DATE '{as_of.isoformat()}'" if as_of else ""
    min_d_clause = ""
    if lookback_days > 0:
        ref_date = as_of or pd.Timestamp(
            con.execute(f"SELECT MAX(date) FROM read_parquet('{adj_sql}')").fetchone()[0]
        ).date()
        start_d = pd.Timestamp(ref_date) - pd.Timedelta(days=lookback_days)
        min_d_clause = f"AND a.date >= DATE '{start_d.date().isoformat()}'"

    # Build PIT F&O exclusion CTE safely even if historical or current parquet is absent locally
    fno_selects: list[str] = []
    if fno_hist_path.exists():
        fno_selects.append(
            f"""
            SELECT DISTINCT UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
                   CAST(TRY_CAST(date AS DATE) AS DATE) AS date
            FROM read_parquet('{h_sql}')
            WHERE TRY_CAST(date AS DATE) < DATE '2026-01-01' AND COALESCE(fno_available, 0) > 0
            """
        )
    if fno_2026_path.exists():
        fno_selects.append(
            f"""
            SELECT DISTINCT UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol,
                   CAST(TRY_CAST(date AS DATE) AS DATE) AS date
            FROM read_parquet('{c_sql}')
            WHERE TRY_CAST(date AS DATE) >= DATE '2026-01-01' AND COALESCE(fno_available, 0) > 0
            """
        )
    fno_cte_body = (
        "\n            UNION\n".join(fno_selects)
        if fno_selects
        else "SELECT CAST(NULL AS VARCHAR) AS symbol, CAST(NULL AS DATE) AS date WHERE FALSE"
    )

    # Include current F&O list fallback for any dates newer than max date in fno_2026_path
    fno_c_max = (
        con.execute(f"SELECT MAX(TRY_CAST(date AS DATE)) FROM read_parquet('{c_sql}')").fetchone()[0]
        if fno_2026_path.exists()
        else None
    )
    cur_fno_cte = ""
    cur_fno_join = ""
    if FNO_CUR_PATH.exists() and fno_c_max is not None:
        f_cur_sql = str(FNO_CUR_PATH).replace("'", "''")
        cur_fno_cte = f""", cur_fno AS (
            SELECT DISTINCT UPPER(TRIM(CAST(symbol AS VARCHAR))) AS symbol
            FROM read_parquet('{f_cur_sql}')
        )"""
        cur_fno_join = f"LEFT JOIN cur_fno cf ON a.symbol = cf.symbol AND a.date > DATE '{pd.Timestamp(fno_c_max).date().isoformat()}'"
        fno_filter = "AND f.symbol IS NULL AND cf.symbol IS NULL"
    else:
        fno_filter = "AND f.symbol IS NULL"

    df = con.execute(
        f"""
        WITH fno AS (
            {fno_cte_body}
        )
        {cur_fno_cte}
        SELECT
            a.security_uid,
            a.symbol,
            a.date,
            a.high,
            a.low,
            a.close,
            a.adj_close,
            a.adv_20d_inr,
            a.prev_trade_gap_days,
            a.is_demerger_ex,
            a.is_rights_ex,
            a.is_return_clean,
            a.ret_total,
            d.delivery_pct
        FROM read_parquet('{adj_sql}') a
        LEFT JOIN read_parquet('{del_sql}') d
          ON a.symbol = d.symbol AND a.date = d.date
        LEFT JOIN fno f
          ON a.symbol = f.symbol AND a.date = f.date
        {cur_fno_join}
        WHERE a.series = 'EQ'
          {fno_filter}
          {min_d_clause}
          {max_d_clause}
        ORDER BY a.security_uid, a.date
        """
    ).df()
    con.close()

    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    hi_px = pd.to_numeric(df["high"], errors="coerce") if "high" in df.columns else pd.Series(np.nan, index=df.index)
    lo_px = pd.to_numeric(df["low"], errors="coerce") if "low" in df.columns else pd.Series(np.nan, index=df.index)
    df["is_circuit_locked"] = (hi_px.gt(0) & lo_px.gt(0) & hi_px.le(lo_px)).fillna(False)
    g = df.groupby("security_uid", sort=False)

    step_clean = (
        df["prev_trade_gap_days"].le(21).fillna(False).to_numpy(dtype=bool)
        & (~df["is_demerger_ex"].astype(bool))
        & (~df["is_rights_ex"].astype(bool))
        & df["ret_total"].notna().to_numpy(dtype=bool)
    )
    df["_clean_ret"] = np.where(step_clean, df["ret_total"], np.nan)
    df["vol_20d"] = df.groupby("security_uid", sort=False)["_clean_ret"].transform(
        lambda s: s.rolling(20, min_periods=10).std()
    )
    df["deliv_ma10"] = g["delivery_pct"].transform(lambda s: s.rolling(10, min_periods=5).mean())
    df["ret_60"] = g["adj_close"].transform(lambda s: s / s.shift(60) - 1.0)
    df = df.drop(columns=["_clean_ret"])

    elig = df[
        df["is_return_clean"]
        & (df["close"] >= MIN_PRICE)
        & (df["adv_20d_inr"] >= MIN_ADV_INR)
        & df["deliv_ma10"].notna()
        & df["ret_60"].notna()
    ].copy()
    elig["blend_ma10_mom60"] = (
        0.70 * elig.groupby("date")["deliv_ma10"].rank(pct=True)
        + 0.30 * elig.groupby("date")["ret_60"].rank(pct=True)
    )
    return elig


def load_portfolio_state(state_path: Path) -> dict:
    if not state_path.exists():
        return {"last_rebalance_date": None, "holdings": {}}
    return json.loads(state_path.read_text(encoding="utf-8"))


def save_portfolio_state(state_path: Path, signal_date: pd.Timestamp, target_df: pd.DataFrame) -> None:
    holdings = {}
    for _, r in target_df.iterrows():
        holdings[str(r["security_uid"])] = {
            "symbol": str(r["symbol"]),
            "weight": float(r["target_weight"]),
            "close": float(r["close"]),
            "adv_20d_inr": float(r["adv_20d_inr"]),
            "rank": int(r["rank"]),
        }
    payload = {
        "strategy": "blend_ma10_mom60_top50_buf_inv_vol",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "last_rebalance_date": signal_date.date().isoformat(),
        "holdings": holdings,
    }
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def sync_outputs_to_drive(files: list[Path]) -> None:
    store = _drive_store_if_ready(require_write=True)
    if store is None:
        print("Drive sync skipped: persistent Drive write store not configured in this environment.", flush=True)
        return
    for p in files:
        if p.exists():
            res = store.upload_or_update(p, f"{REMOTE_NSE_OFFICIAL}/{p.name}")
            print(f"Drive sync {p.name}: {res.get('action')}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--as-of", default=None, help="Signal date YYYY-MM-DD (default: latest available)")
    ap.add_argument("--capital", type=float, default=10_000_000.0, help="Portfolio capital in INR (default: 1 Cr)")
    ap.add_argument("--horizon", type=int, default=10, help="Rebalance cadence in trading days (10 or 20)")
    ap.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    ap.add_argument("--refresh", action="store_true", help="Fetch any new NSE EOD+MTO+CA sessions before scoring")
    ap.add_argument("--respect-cadence", action="store_true", help="Skip state rotation if < horizon sessions elapsed")
    ap.add_argument("--force", action="store_true", help="Ignore cadence check and rebalance now")
    ap.add_argument("--seed-continuous-state", action="store_true", help="Replay full history to seed state before last date")
    ap.add_argument("--commit-state", action="store_true", help="Persist new portfolio state after generating targets")
    ap.add_argument("--sync-drive", action="store_true", help="Upload targets, blotter, and state to Google Drive")
    args = ap.parse_args()

    as_of_d = date.fromisoformat(args.as_of) if args.as_of else None
    refreshed_data = False
    if args.refresh:
        refreshed_data, _ = refresh_incremental_data(target_end=as_of_d)

    lookback = 0 if args.seed_continuous_state else 365
    elig = load_eligible_signal_panel(as_of=as_of_d, lookback_days=lookback)
    if elig.empty:
        raise RuntimeError("No eligible rows found.")

    signal_date = pd.Timestamp(elig["date"].max()).normalize()
    if (args.refresh or args.sync_drive) and not args.seed_continuous_state and not args.state_path.exists():
        _ensure_local_from_drive(
            _drive_store_if_ready(require_write=False),
            args.state_path,
            f"{REMOTE_NSE_OFFICIAL}/{args.state_path.name}",
        )
    state = load_portfolio_state(args.state_path)

    if args.seed_continuous_state:
        dates = sorted(elig["date"].unique())
        prior_dates = [d for d in dates[:-1]]
        reb_prior = prior_dates[:: args.horizon]
        held: set[str] = set()
        last_target = pd.DataFrame()
        last_reb_d = None
        for d in reb_prior:
            sub = elig[elig["date"] == d]
            if len(sub) < ENTER_TOP_N:
                continue
            last_target = select_top_n_with_hysteresis(sub, held)
            last_target["target_weight"] = compute_inv_vol_weights(last_target["vol_20d"])
            held = set(last_target["security_uid"])
            last_reb_d = d
        current_holdings = {
            str(r["security_uid"]): {
                "symbol": str(r["symbol"]),
                "weight": float(r["target_weight"]),
                "close": float(r["close"]),
                "adv_20d_inr": float(r["adv_20d_inr"]),
                "rank": int(r["rank"]),
            }
            for _, r in last_target.iterrows()
        }
        print(f"Seeded continuous state from prior rebalance {last_reb_d.date() if last_reb_d else None} (n={len(current_holdings)})", flush=True)
    else:
        current_holdings = state.get("holdings", {})

    cadence_due = True
    sessions_elapsed = None
    last_reb_str = state.get("last_rebalance_date")
    if args.respect_cadence and not args.force and last_reb_str:
        last_reb_ts = pd.Timestamp(last_reb_str).normalize()
        sessions_elapsed = int((elig["date"].drop_duplicates() > last_reb_ts).sum())
        cadence_due = sessions_elapsed >= args.horizon

    day_df = elig[elig["date"] == signal_date].copy()
    target_df = select_top_n_with_hysteresis(day_df, list(current_holdings.keys()))
    target_df["target_weight"] = compute_inv_vol_weights(target_df["vol_20d"])

    upcoming_ca = _load_upcoming_ca_warnings(signal_date)
    blotter = build_trade_blotter(
        target_df,
        current_holdings,
        capital_inr=args.capital,
        upcoming_ca_map=upcoming_ca,
    )
    one_way_to = 0.5 * (blotter["delta_wt_%"].abs().sum() / 100.0)
    sell_proceeds = float(-blotter.loc[blotter["notional_inr"] < 0, "notional_inr"].sum())
    buy_notional = float(blotter.loc[blotter["notional_inr"] > 0, "notional_inr"].sum())
    flagged_n = int((blotter["pre_trade_flag"] != "OK").sum())

    tag = signal_date.strftime("%Y%m%d")
    targets_csv = DEFAULT_CACHE_DIR / f"targets_blend_ma10_mom60_{tag}.csv"
    trades_csv = DEFAULT_CACHE_DIR / f"trades_blend_ma10_mom60_{tag}.csv"
    targets_latest = DEFAULT_CACHE_DIR / "targets_blend_ma10_mom60_latest.csv"
    trades_latest = DEFAULT_CACHE_DIR / "trades_blend_ma10_mom60_latest.csv"
    target_df.to_csv(targets_csv, index=False)
    blotter.to_csv(trades_csv, index=False)
    target_df.to_csv(targets_latest, index=False)
    blotter.to_csv(trades_latest, index=False)

    print("=" * 95)
    print(f"BLEND_MA10_MOM60 TARGET PORTFOLIO & REBALANCE BLOTTER | Signal Date: {signal_date.date()}")
    print("=" * 95)
    print(f"Eligible universe : {len(day_df)} Non-F&O EQ stocks (ADV>=2Cr, close>=20)")
    print(f"Target holdings   : {len(target_df)} stocks | Max wt: {target_df['target_weight'].max()*100:.2f}% | One-way TO: {one_way_to*100:.1f}%")
    if sessions_elapsed is not None:
        print(f"Cadence check     : {sessions_elapsed}/{args.horizon} sessions since {last_reb_str} | due={cadence_due}")
    print(f"Action counts     : {blotter['action'].value_counts().to_dict()}")
    print(f"Cash sequencing   : Sell proceeds INR {sell_proceeds:,.0f} -> Buy notional INR {buy_notional:,.0f} (Flagged orders: {flagged_n})")
    print(f"Saved targets CSV : {targets_csv}")
    print(f"Saved blotter CSV : {trades_csv}")
    print("\n--- TOP-20 ACTIONABLE ORDERS (SELLS FIRST -> BUYS) ---")
    print(blotter[blotter["action"] != "HOLD"].head(20).to_string(index=False))

    if args.commit_state and cadence_due:
        save_portfolio_state(args.state_path, signal_date, target_df)
        print(f"\nCommitted live state to: {args.state_path}")
    elif args.commit_state and not cadence_due:
        print(f"\nCadence hold: state NOT rotated ({sessions_elapsed}/{args.horizon} sessions elapsed).")

    if args.sync_drive:
        to_sync = [targets_csv, trades_csv, targets_latest, trades_latest, args.state_path]
        if refreshed_data:
            to_sync.extend([CA_FULL_PATH, DELIV_FULL_PATH, ADJ_FULL_PATH])
        sync_outputs_to_drive(to_sync)


if __name__ == "__main__":
    main()
