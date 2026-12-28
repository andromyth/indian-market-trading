#!/usr/bin/env python3
"""Model-free intraday signal discovery on the pre-holdout liquid MIS universe.

Research-only evaluation harness.  It never trains a model, never tunes a
probability threshold or calibration, and never touches production or
self-driving artifacts.  All inputs are filtered to timestamps strictly before
2026-05-07 before any feature, target, IC, fold, slice or gate metric is
computed.  The holdout window 2026-05-07..2026-12-11 is quarantined.

Outputs written to --output-dir:
  universe_audit.json
  signal_ic_matrix.csv
  signal_fold_stability.csv
  signal_slices_top25.csv
  qualified_signals.json
  SIGNAL_DISCOVERY_REPORT.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from numpy.lib.stride_tricks import sliding_window_view
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import features_5m as F  # noqa: E402
import intraday_liquid_mis as M  # noqa: E402
import pretrain_pipeline as P  # noqa: E402
import retrain_to_close_job as R  # noqa: E402
from assemble_native_5m_bars import _frame  # noqa: E402

IST = ZoneInfo("Asia/Kolkata")
BAR = pd.Timedelta(minutes=5)
CUTOFF_STR = "2026-05-07"
CUTOFF = pd.Timestamp(CUTOFF_STR, tz=IST)
HOLDOUT_START = "2026-05-07"
HOLDOUT_END = "2026-12-11"
BASE_BRANCH = "feat/intraday-pr4-liquid-mis"
LAST_ENTRY_MIN = 14 * 60 + 45
SESSION_EXIT_MIN = 15 * 60 + 10
MIN_SYMBOLS = 5
MIN_ADTV_CR = 25.0
MIN_PRICE = 100.0
MAX_ZERO_VOL_SHARE = 0.02
ARCHIVE_REL = R.ARCHIVE_REL
FNO_REL = R.FNO_REL
CONTEXT_REL = R.CONTEXT_REL

HORIZONS: dict[str, int | None] = {
    "15m": 3, "30m": 6, "60m": 12, "120m": 24, "session_exit": None,
}
MODES = ["raw", "mkt_excess", "cs_excess", "sector_excess"]
PR4_FEATURES = list(M.FEATURES)
CANDIDATE_FEATURES = [
    "orb_15m_pos", "orb_30m_pos", "orb_30m_breakout_z",
    "gap_fade_interaction", "gap_vs_atr20",
    "rvol_tod_20d", "cum_rvol_tod_20d", "rvol_accel_3b",
    "intraday_range_vs_tod_20d", "atr_3b_to_12b_ratio",
    "vwap_dist_atr_z", "signed_dollar_vol_3b", "amihud_12b",
    "nifty_lag1_beta_resid", "nifty_lag3_beta_resid",
    "sector_rel_ret_3b", "sector_rel_ret_12b", "sector_lead_1b",
]
ALL_FEATURES = PR4_FEATURES + CANDIDATE_FEATURES
TARGET_COLS = [f"{mode}_{h}" for h in HORIZONS for mode in MODES]
FEATURE_GROUP = {f: "pr4" for f in PR4_FEATURES} | {f: "candidate" for f in CANDIDATE_FEATURES}

# Static, auditable sector-index mapping.  All mapped indices cover 2024-01-01..2026-05-06
# in the raw Kaggle 5-minute context files.  It is an approximate business-sector map, not a
# point-in-time index-membership roster (no such roster exists in Drive).
SECTOR_MAP = {
    "360ONE": "NIFTY FIN SERVICE",
    "ADANIPOWER": "NIFTY ENERGY",
    "AMBUJACEM": "NIFTY INFRA",
    "AUROPHARMA": "NIFTY PHARMA",
    "BAJFINANCE": "NIFTY FIN SERVICE",
    "BHARTIARTL": "NIFTY INFRA",
    "BLUESTARCO": "NIFTY CONSUMPTION",
    "BPCL": "NIFTY OIL AND GAS",
    "CHOLAFIN": "NIFTY FIN SERVICE",
    "COCHINSHIP": "NIFTY CPSE",
    "COFORGE": "NIFTY IT",
    "COROMANDEL": "NIFTY INDIA MFG",
    "CROMPTON": "NIFTY CONSUMPTION",
    "CYIENT": "NIFTY IT",
    "DRREDDY": "NIFTY PHARMA",
    "GAIL": "NIFTY OIL AND GAS",
    "GMRAIRPORT": "NIFTY INFRA",
    "GODREJPROP": "NIFTY REALTY",
    "HAVELLS": "NIFTY CONSUMPTION",
    "HINDALCO": "NIFTY METAL",
    "IDEA": "NIFTY INFRA",
    "IEX": "NIFTY FIN SERVICE",
    "INDHOTEL": "NIFTY CONSUMPTION",
    "INFY": "NIFTY IT",
    "ITC": "NIFTY FMCG",
    "JINDALSTEL": "NIFTY METAL",
    "JSWSTEEL": "NIFTY METAL",
    "KFINTECH": "NIFTY FIN SERVICE",
    "LAURUSLABS": "NIFTY PHARMA",
    "LODHA": "NIFTY REALTY",
    "MANAPPURAM": "NIFTY FIN SERVICE",
    "MARICO": "NIFTY FMCG",
    "MPHASIS": "NIFTY IT",
    "NYKAA": "NIFTY CONSUMPTION",
    "OIL": "NIFTY OIL AND GAS",
    "ONGC": "NIFTY OIL AND GAS",
    "PATANJALI": "NIFTY FMCG",
    "PAYTM": "NIFTY FIN SERVICE",
    "PFC": "NIFTY FIN SERVICE",
    "PHOENIXLTD": "NIFTY REALTY",
    "POLICYBZR": "NIFTY FIN SERVICE",
    "RECLTD": "NIFTY FIN SERVICE",
    "RELIANCE": "NIFTY ENERGY",
    "SAIL": "NIFTY METAL",
    "SBIN": "NIFTY BANK",
    "SRF": "NIFTY INDIA MFG",
    "SUNTV": "NIFTY MEDIA",
    "SUZLON": "NIFTY ENERGY",
    "TATASTEEL": "NIFTY METAL",
    "UNOMINDA": "NIFTY AUTO",
}
REQUIRED_SECTOR_CSV = sorted(set(SECTOR_MAP.values()) | {"NIFTY 50"})
SECTOR_CSV_NAMES = [name.replace(" ", "_") for name in REQUIRED_SECTOR_CSV]


def _norm_symbol(value: Any) -> str:
    return str(value).strip().upper().replace(".NS", "")


def _alnum_symbol(value: Any) -> str:
    return "".join(ch for ch in _norm_symbol(value) if ch.isalnum())


def _clean_json(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if value is pd.NA or value is pd.NaT:
        return None
    return value


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_clean_json(obj), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _ist_index_from_column(raw: pd.DataFrame) -> pd.DatetimeIndex:
    cols = {str(c).strip().lower(): c for c in raw.columns}
    if "timestamp" in cols:
        idx = pd.DatetimeIndex(pd.to_datetime(raw[cols["timestamp"]], errors="coerce"))
    elif "date" in cols:
        idx = pd.DatetimeIndex(pd.to_datetime(raw[cols["date"]], errors="coerce"))
    elif "datetime" in cols:
        idx = pd.DatetimeIndex(pd.to_datetime(raw[cols["datetime"]], errors="coerce"))
    else:
        idx = pd.DatetimeIndex(pd.to_datetime(raw.index, errors="coerce"))
    return idx.tz_localize(IST) if idx.tz is None else idx.tz_convert(IST)


def load_archive_frame(path: Path) -> pd.DataFrame:
    """Read an archive parquet and immediately quarantine rows at/after the cutoff."""
    x = _frame(path)
    x = x.loc[x.index < CUTOFF]
    return x


def load_market_close_only(path: Path) -> pd.DataFrame:
    m = P.load_market(str(path))
    m = m.loc[m.index < CUTOFF]
    return m


def load_raw_context_csv(path: Path, cutoff: bool = True) -> pd.DataFrame:
    """Load a raw Kaggle 5-minute bar-start CSV as close-stamped OHLCV.

    Raw context timestamps are candle starts (09:15..15:25); add 5 minutes to
    stamp them at bar close (09:20..15:30).  Out-of-session/off-grid rows are
    dropped, never bridged.  Rows at/after the global cutoff are discarded.
    """
    raw = pd.read_csv(path)
    idx = _ist_index_from_column(raw)
    out = pd.DataFrame(index=idx)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        source = next((c for c in raw.columns if str(c).strip().lower() == col.lower()), None)
        out[col] = pd.to_numeric(raw[source], errors="coerce").to_numpy() if source else np.nan
    out = out.loc[~out.index.isna()].sort_index()
    out = out.loc[~out.index.duplicated(keep="last")]
    out.index = out.index + BAR
    if cutoff:
        out = out.loc[out.index < CUTOFF]
    minutes = out.index.hour * 60 + out.index.minute
    out = out.loc[(out.index == out.index.floor("5min")) & (minutes >= 9 * 60 + 20) & (minutes <= 15 * 60 + 30)]
    return out


def load_sector_ohlcv(root: Path, sector: str) -> pd.DataFrame | None:
    directory = root / "Kaggle_5m_Equity_Source"
    for name in (f"{sector}_5minute.csv", f"{sector.replace(' ', '_')}_5minute.csv"):
        path = directory / name
        if path.is_file():
            return load_raw_context_csv(path)
    return None


def load_fno_tables(root: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, list[str], dict[str, Any]]:
    """Load PR4 FNO files, discard at/after the cutoff, return indexed + raw frames.

    Mirrors ``train_intraday_liquid_mis.build_panel``: the first ``R.FNO_FILES``
    match plus ``fno_daily_features_2026.parquet``.  Each source frame is
    filtered to strictly pre-cutoff dates before any audit or feature use.
    """
    folder = root / FNO_REL
    sources: list[Path] = []
    if folder.is_dir():
        first = R._local_first(root, FNO_REL, R.FNO_FILES)
        if first is not None:
            sources.append(first)
        cur = folder / "fno_daily_features_2026.parquet"
        if cur.is_file() and cur not in sources:
            sources.append(cur)
    frames = []
    raw_audit: dict[str, Any] = {}
    for path in sources:
        frame = pd.read_parquet(path)
        date_col = next((c for c in frame.columns if str(c).strip().lower() in ("date", "trade_date", "timestamp")), None)
        sym_col = next((c for c in frame.columns if str(c).strip().lower() in ("symbol", "ticker", "underlying")), None)
        if date_col is None or sym_col is None:
            raw_audit[path.name] = {"read_error": "missing date/symbol column"}
            continue
        dates = pd.to_datetime(frame[date_col], errors="coerce").dt.tz_localize(None)
        keep = dates < pd.Timestamp(CUTOFF_STR)
        pre = frame.loc[keep].copy()
        pre["_date_norm"] = pd.to_datetime(pre[date_col], errors="coerce").dt.tz_localize(None).dt.normalize()
        pre["_sym_norm"] = (pre[sym_col].astype(str).str.strip().str.upper()
                            .str.replace(".NS", "", regex=False))
        raw_audit[path.name] = {
            "rows_pre_cutoff": int(len(pre)),
            "symbols_pre_cutoff": int(pre["_sym_norm"].nunique()),
            "sessions_pre_cutoff": int(pre["_date_norm"].nunique()),
            "first_date_pre_cutoff": str(pre["_date_norm"].min().date()) if len(pre) else None,
            "last_date_pre_cutoff": str(pre["_date_norm"].max().date()) if len(pre) else None,
            "columns": list(map(str, [c for c in pre.columns if not str(c).startswith("_")])),
            "symbols_list": sorted(pre["_sym_norm"].dropna().unique().tolist()),
        }
        frames.append(pre)
    if not frames:
        empty = pd.DataFrame(columns=["_date_norm", "_sym_norm"])
        return {}, empty, [p.name for p in sources], raw_audit
    combined = pd.concat(frames, ignore_index=True, sort=False)
    indexed = F.index_fno(combined)
    return indexed, combined, [p.name for p in sources], raw_audit


def load_metadata(root: Path) -> tuple[dict[str, pd.DataFrame], pd.DataFrame, bool, str, bool]:
    """Mirror PR4 metadata loading, restricted strictly pre-cutoff."""
    path = root / CONTEXT_REL / "pit_mis_roster.parquet"
    roster_exists = path.is_file()
    empty = pd.DataFrame(columns=["is_mis_eligible", *M.SURVEILLANCE])
    if not roster_exists:
        return {}, empty, False, "pit_liquidity_and_fno_available", roster_exists
    frame = pd.read_parquet(path)
    frame["symbol"] = frame["symbol"].astype(str).str.strip().str.upper()
    idx = pd.DatetimeIndex(P._ist(frame["session"])).normalize()
    frame.index = idx
    frame = frame.loc[frame.index < CUTOFF]
    if frame.index.hasnans or frame.symbol.isna().any() or frame.reset_index(drop=True).assign(
            _day=frame.index).duplicated(["symbol", "_day"]).any():
        raise ValueError("invalid or duplicate symbol/session in MIS metadata")
    flags = ["is_mis_eligible", "is_fno", "is_nifty200", *M.SURVEILLANCE]
    for col in set(flags).intersection(frame):
        if not frame[col].dropna().isin([True, False, 0, 1]).all():
            raise ValueError(f"{col} must contain boolean or 0/1 flags")
    members = [col for col in ["is_fno", "is_nifty200"] if col in frame]
    if "is_mis_eligible" not in frame and members:
        frame["is_mis_eligible"] = frame[members].eq(True).any(axis=1)
    return dict(tuple(frame.groupby("symbol"))), empty, "is_mis_eligible" in frame, str(path), roster_exists


def archive_symbol_names(root: Path) -> list[str]:
    """All equity archive symbol names (prefer workflow manifest, fallback local dirs)."""
    meta = root / "research_meta" / "archive_symbols.json"
    if meta.is_file():
        doc = json.loads(meta.read_text())
        names = doc.get("symbols", doc if isinstance(doc, list) else [])
        return sorted({_norm_symbol(s) for s in names if _norm_symbol(s)})
    archive = root / ARCHIVE_REL
    out = set()
    if archive.is_dir():
        for d in archive.glob("symbol=*"):
            if not d.is_dir():
                continue
            sym = _norm_symbol(d.name.split("=", 1)[1])
            if sym and "__NIFTY" not in sym and sym not in R.INDEX_SYMBOLS:
                out.add(sym)
    return sorted(out)


def local_archive_paths(root: Path) -> dict[str, Path]:
    archive = root / ARCHIVE_REL
    out: dict[str, Path] = {}
    if not archive.is_dir():
        return out
    for d in sorted(archive.glob("symbol=*")):
        if not d.is_dir():
            continue
        sym = _norm_symbol(d.name.split("=", 1)[1])
        if not sym or "__NIFTY" in sym or sym in R.INDEX_SYMBOLS:
            continue
        files = sorted(d.glob("*.parquet"))
        if not files:
            continue
        exact = d / f"{d.name.split('=', 1)[1]}.parquet"
        out[sym] = exact if exact.is_file() else files[0]
    return out
def _contig_mask(index: pd.DatetimeIndex, day: pd.Series | np.ndarray, n: int) -> np.ndarray:
    if n <= 1 or len(index) == 0:
        return np.ones(len(index), dtype=bool)
    if len(index) < n:
        return np.zeros(len(index), dtype=bool)
    t_ns = index.as_unit("ns").asi8
    d_ns = index.normalize().as_unit("ns").asi8
    out = np.zeros(len(index), dtype=bool)
    step = (n - 1) * 300_000_000_000
    out[n - 1 :] = (t_ns[n - 1 :] - t_ns[: -(n - 1)] == step) & (d_ns[n - 1 :] == d_ns[: -(n - 1)])
    return out


def _roll_mean(values: pd.Series, n: int, day: pd.Series) -> pd.Series:
    out = values.rolling(n, min_periods=n).mean()
    out.loc[~_contig_mask(values.index, day, n)] = np.nan
    return out


def _roll_sum(values: pd.Series, n: int, day: pd.Series) -> pd.Series:
    out = values.rolling(n, min_periods=n).sum()
    out.loc[~_contig_mask(values.index, day, n)] = np.nan
    return out


def _prior_tod_median(values: pd.Series, day: pd.Series | np.ndarray,
                      clock: pd.Series | np.ndarray, window: int = 20) -> pd.Series:
    d_arr = np.asarray(day)
    c_arr = np.asarray(clock)
    v_arr = values.to_numpy(dtype=float)
    valid = np.isfinite(v_arr)
    if not valid.any():
        return pd.Series(np.nan, index=values.index, dtype=float)
    udays, day_inv = np.unique(d_arr[valid], return_inverse=True)
    uclocks, clk_inv = np.unique(c_arr[valid], return_inverse=True)
    mat = np.full((len(udays), len(uclocks)), np.nan, dtype=float)
    mat[day_inv, clk_inv] = v_arr[valid]
    prior = np.full_like(mat, np.nan)
    if len(udays) > window:
        win = sliding_window_view(mat[:-1], window, axis=0)
        prior[window:] = np.median(win, axis=-1)
    d_pos = np.searchsorted(udays, d_arr)
    c_pos = np.searchsorted(uclocks, c_arr)
    in_d = (d_pos < len(udays)) & (udays[np.minimum(d_pos, len(udays) - 1)] == d_arr)
    in_c = (c_pos < len(uclocks)) & (uclocks[np.minimum(c_pos, len(uclocks) - 1)] == c_arr)
    ok = in_d & in_c
    out = np.full(len(v_arr), np.nan, dtype=float)
    out[ok] = prior[d_pos[ok], c_pos[ok]]
    return pd.Series(out, index=values.index, dtype=float)


def _precompute_sector_returns(sector: pd.DataFrame | None) -> dict[str, pd.Series] | None:
    if sector is None or sector.empty:
        return None
    s = sector.sort_index()
    sday = s.index.normalize().as_unit("ns").asi8
    close = s.Close.astype(float)
    out: dict[str, pd.Series] = {}
    for n, name in ((1, "sector_ret_1b"), (3, "sector_ret_3b"), (12, "sector_ret_12b")):
        r = close.pct_change(n, fill_method=None)
        # pct_change(n) spans n+1 contiguous bars (t-n .. t) inside the same session.
        r.loc[~_contig_mask(s.index, sday, n + 1)] = np.nan
        out[name] = r
    r1 = close.pct_change(1, fill_method=None)
    r1.loc[~_contig_mask(s.index, sday, 2)] = np.nan
    lead = r1.shift(1)
    # Require both t-2..t-1 (in r1) and t-1..t (in lead) to be contiguous in the same session.
    lead.loc[~_contig_mask(s.index, sday, 2)] = np.nan
    out["sector_lead_1b"] = lead
    return out


def _sector_return_frame(sector: pd.DataFrame | None, base_index: pd.DatetimeIndex,
                         precomputed: dict[str, pd.Series] | None = None) -> dict[str, pd.Series]:
    if precomputed is None:
        precomputed = _precompute_sector_returns(sector)
    if precomputed is None:
        return {name: pd.Series(np.nan, index=base_index, dtype=float)
                for name in ("sector_ret_1b", "sector_ret_3b", "sector_ret_12b", "sector_lead_1b")}
    return {name: series.reindex(base_index) for name, series in precomputed.items()}


def candidate_features(x: pd.DataFrame, base: pd.DataFrame,
                       sector_ohlcv: pd.DataFrame | None = None,
                       *, sector_returns: dict[str, pd.Series] | None = None) -> pd.DataFrame:
    """18 causal candidate features on base.index (bars <= t only)."""
    if base.empty:
        return pd.DataFrame(columns=CANDIDATE_FEATURES, index=base.index, dtype=float)
    valid = (np.isfinite(x[["Open", "High", "Low", "Close", "Volume"]]).all(axis=1)
             & x[["Open", "High", "Low", "Close"]].gt(0).all(axis=1)
             & x.High.ge(x.Low) & x.Volume.ge(0))
    clean = x.loc[valid].sort_index()
    if clean.empty:
        return pd.DataFrame(np.nan, columns=CANDIDATE_FEATURES, index=base.index)
    idx = clean.index
    gday = idx.normalize().as_unit("ns").asi8
    day = gday
    pos = pd.Series(0, index=idx).groupby(gday).cumcount()
    clock = idx.hour * 60 + idx.minute
    o, h, l, c, v = (clean[k].astype(float) for k in ("Open", "High", "Low", "Close", "Volume"))

    out = pd.DataFrame(index=base.index, dtype=float)
    # ORB features: first 3 bars (15m) / first 6 bars (30m) of the session.
    h15 = h.where(pos.to_numpy() < 3).groupby(gday).transform("max")
    l15 = l.where(pos.to_numpy() < 3).groupby(gday).transform("min")
    rng15 = (h15 - l15).replace(0, np.nan)
    orb15 = ((c - l15) / rng15).where(pos >= 2)
    h30 = h.where(pos.to_numpy() < 6).groupby(gday).transform("max")
    l30 = l.where(pos.to_numpy() < 6).groupby(gday).transform("min")
    rng30 = (h30 - l30).replace(0, np.nan)
    orb30 = ((c - l30) / rng30).where(pos >= 5)
    pc = c.shift(1)
    tr = pd.Series(np.fmax(np.fmax((h - l).to_numpy(), np.abs(h - pc).to_numpy()),
                           np.abs(l - pc).to_numpy()), index=idx)
    atr12 = _roll_mean(tr, 12, day)
    atr3 = _roll_mean(tr, 3, day)
    atr12 = atr12.where(atr12 > 0)
    brk = pd.Series(0.0, index=idx)
    brk = brk.where(~(c > h30), (c - h30) / atr12)
    brk = brk.where(~(c < l30), (c - l30) / atr12)
    brk = brk.where((pos >= 5) & atr12.notna())
    out["orb_15m_pos"] = orb15.reindex(base.index)
    out["orb_30m_pos"] = orb30.reindex(base.index)
    out["orb_30m_breakout_z"] = brk.reindex(base.index)

    # Gap features. gap_vs_atr20 uses the previous 20 completed sessions' daily true range.
    daily = pd.DataFrame({
        "high": h.groupby(gday).max(), "low": l.groupby(gday).min(), "close": c.groupby(gday).last(),
    })
    dprev = daily.close.shift(1)
    dtr = pd.concat([daily.high - daily.low, (daily.high - dprev).abs(), (daily.low - dprev).abs()], axis=1).max(axis=1)
    datr20 = dtr.rolling(20, min_periods=20).mean().shift(1)
    datr20_pct = datr20 / dprev
    atr_map = datr20_pct.reindex(base.index.normalize().as_unit("ns").asi8).to_numpy()
    out["gap_fade_interaction"] = -base["gap_pct"] * base["session_return"]
    out["gap_vs_atr20"] = base["gap_pct"].to_numpy() / np.where(np.isfinite(atr_map) & (atr_map > 0), atr_map, np.nan)

    # Trailing 20-session same-clock volume/range medians, shifted one session.
    vol = v
    med_vol = _prior_tod_median(vol, day, clock)
    out["rvol_tod_20d"] = (vol / med_vol.where(med_vol > 0)).reindex(base.index)
    cum_vol = vol.groupby(gday).cumsum()
    med_cum = _prior_tod_median(cum_vol, day, clock)
    out["cum_rvol_tod_20d"] = (cum_vol / med_cum.where(med_cum > 0)).reindex(base.index)
    vol3 = _roll_mean(vol, 3, day)
    prev3 = vol3.shift(3)
    accel = (vol3 / prev3.where(prev3 > 0) - 1.0)
    accel.loc[~_contig_mask(idx, day, 6)] = np.nan
    out["rvol_accel_3b"] = accel.reindex(base.index)
    cum_high = h.groupby(gday).cummax()
    cum_low = l.groupby(gday).cummin()
    rng_pct = (cum_high - cum_low) / c
    med_rng = _prior_tod_median(rng_pct, day, clock)
    out["intraday_range_vs_tod_20d"] = (rng_pct / med_rng.where(med_rng > 0)).reindex(base.index)
    out["atr_3b_to_12b_ratio"] = (atr3 / atr12).reindex(base.index)

    # VWAP distance normalised by 12-bar ATR pct; signed rupee flow and Amihud.
    vwap_ratio = base["vwap_ratio"].astype(float)
    atr_pct = base["atr12b_pct"].astype(float).where(base["atr12b_pct"].astype(float) > 0)
    out["vwap_dist_atr_z"] = (vwap_ratio / (1.0 + vwap_ratio)) / atr_pct
    signed_dollar = np.sign(c - o) * c * v
    sdv3 = _roll_sum(signed_dollar, 3, day)
    adtv = base["adtv_20d_inr"].astype(float).where(base["adtv_20d_inr"].astype(float) > 0)
    out["signed_dollar_vol_3b"] = sdv3.reindex(base.index) / adtv
    ret1 = c.pct_change(fill_method=None)
    ret1.loc[~_contig_mask(idx, day, 2)] = np.nan
    dollar = (c * v).replace(0, np.nan)
    amihud_bar = ret1.abs() / dollar
    amihud = _roll_mean(amihud_bar, 12, day)
    out["amihud_12b"] = (1e9 * amihud).reindex(base.index)

    # Market-beta residuals (documented naming follows the research spec).
    beta = base["beta_20d"].astype(float)
    out["nifty_lag1_beta_resid"] = base["ret_1b"].astype(float) - beta * base["mkt_ret_1b"].astype(float)
    out["nifty_lag3_beta_resid"] = base["ret_3b"].astype(float) - beta * base["mkt_ret_3b"].astype(float)

    # Sector relative returns and lagged sector 1-bar return.
    sec = _sector_return_frame(sector_ohlcv, base.index, precomputed=sector_returns)
    out["sector_rel_ret_3b"] = base["ret_3b"].astype(float) - sec["sector_ret_3b"]
    out["sector_rel_ret_12b"] = base["ret_12b"].astype(float) - sec["sector_ret_12b"]
    out["sector_lead_1b"] = sec["sector_lead_1b"]
    out = out.reindex(columns=CANDIDATE_FEATURES)
    return out.replace([np.inf, -np.inf], np.nan).astype("float32")


def observed(series: pd.Series, timestamps: pd.DatetimeIndex) -> np.ndarray:
    values = series.reindex(timestamps).to_numpy(dtype=float)
    return np.where(np.isfinite(values) & (values > 0), values, np.nan)


def _open_wall_series(frame: pd.DataFrame | pd.Series | None) -> pd.Series | None:
    """Execution-price series on wall-time labels.

    OHLC inputs use the Open timestamped at the bar's start (index shifted -5m).
    A close-only benchmark (the PR4 merged NIFTY file) uses observed Close at
    the close stamp, matching PR4 ``build_panel``.
    """
    if frame is None:
        return None
    if isinstance(frame, pd.Series):
        if frame.empty:
            return None
        return frame.astype(float).rename("Close")
    if frame.empty:
        return None
    if "Open" in frame.columns and pd.to_numeric(frame["Open"], errors="coerce").notna().any():
        opens = pd.to_numeric(frame["Open"], errors="coerce").astype(float).copy()
        opens.index = opens.index - BAR
        return opens
    if "Close" in frame.columns and pd.to_numeric(frame["Close"], errors="coerce").notna().any():
        return pd.to_numeric(frame["Close"], errors="coerce").astype(float).rename("Close")
    return None


def make_targets(x: pd.DataFrame, decisions: pd.DatetimeIndex,
                 benchmark_ohlcv: pd.DataFrame | None,
                 sector_ohlcv: pd.DataFrame | None = None) -> pd.DataFrame:
    """Next-bar Open entry at decision time, Open exit at end or 15:10 session exit."""
    opens = x.Open.astype(float).copy()
    opens.index = opens.index - BAR
    days = decisions.normalize()
    stop = days + pd.to_timedelta(SESSION_EXIT_MIN, unit="min")
    allowed = decisions < days + pd.to_timedelta(LAST_ENTRY_MIN, unit="min")
    entry = observed(opens, decisions)
    entry = np.where(allowed, entry, np.nan)
    earlier = observed(opens, stop - BAR)
    fallback = ~stop.isin(opens.index) & np.isfinite(earlier)
    actual_stop = stop.where(~fallback, stop - BAR)
    out = pd.DataFrame(index=decisions)
    out["entry_open"] = entry
    out["exit_fallback"] = fallback
    out["session_exit_ts"] = actual_stop
    b_opens = _open_wall_series(benchmark_ohlcv)
    s_opens = _open_wall_series(sector_ohlcv)
    b_entry = observed(b_opens, decisions) if b_opens is not None else np.full(len(decisions), np.nan)
    s_entry = observed(s_opens, decisions) if s_opens is not None else np.full(len(decisions), np.nan)
    for h, k in HORIZONS.items():
        end = actual_stop if k is None else decisions + k * BAR
        valid = (decisions < end) & (end <= stop) & (end.normalize() == days)
        exit_px = observed(opens, end)
        raw = np.where(valid & np.isfinite(entry), exit_px / entry - 1.0, np.nan)
        out[f"raw_{h}"] = raw
        if b_opens is not None:
            b_exit = observed(b_opens, end)
            mret = np.where(valid & np.isfinite(b_entry), b_exit / b_entry - 1.0, np.nan)
        else:
            mret = np.full(len(decisions), np.nan)
        out[f"mkt_ret_{h}"] = mret
        if s_opens is not None:
            s_exit = observed(s_opens, end)
            sret = np.where(valid & np.isfinite(s_entry), s_exit / s_entry - 1.0, np.nan)
        else:
            sret = np.full(len(decisions), np.nan)
        out[f"sector_ret_{h}"] = sret
    return out


def _fast_rankdata_2d(a: np.ndarray) -> np.ndarray:
    """Row-wise average rank matching scipy.stats.rankdata(a, axis=1, nan_policy='omit')."""
    T, N = a.shape
    nan_mask = ~np.isfinite(a)
    order = np.argsort(a, axis=1, kind="mergesort")
    sorted_a = np.take_along_axis(a, order, axis=1)
    sorted_nan = np.take_along_axis(nan_mask, order, axis=1)
    ranks = np.broadcast_to(np.arange(1.0, N + 1.0), (T, N)).copy()
    ranks[sorted_nan] = np.nan
    has_tie_pair = (sorted_a[:, 1:] == sorted_a[:, :-1]) & ~sorted_nan[:, 1:]
    tie_rows = np.flatnonzero(has_tie_pair.any(axis=1))
    for i in tie_rows:
        m = ~sorted_nan[i]
        vals = sorted_a[i, m]
        k = len(vals)
        if k > 1:
            diffs = np.flatnonzero(vals[1:] != vals[:-1]) + 1
            starts = np.concatenate(([0], diffs))
            ends = np.concatenate((diffs, [k]))
            for s, e in zip(starts, ends):
                if e - s > 1:
                    ranks[i, s:e] = 0.5 * (s + 1 + e)
    out = np.empty_like(ranks)
    out[np.arange(T)[:, None], order] = ranks
    return out

def _session_mean_summary(values: np.ndarray, session_idx: np.ndarray, nsess: int,
                          mask: np.ndarray | None = None) -> tuple[dict[str, float], np.ndarray]:
    """Timestamp series -> per-session means -> session-clustered stats.

    Sessions are equal-weight units: mean = mean(session means), t-stat =
    mean / (std * sqrt(n)), ICIR = mean / std.  This mirrors PR4's session
    clustering of overlapping intraday observations.
    """
    valid = np.isfinite(values)
    if mask is not None:
        valid &= mask
    sess = np.full(nsess, np.nan, dtype=float)
    if valid.any():
        sums = np.bincount(session_idx[valid], weights=values[valid], minlength=nsess)
        cnts = np.bincount(session_idx[valid], minlength=nsess)
        nz = cnts > 0
        sess[nz] = sums[nz] / cnts[nz]
    finite = np.isfinite(sess)
    n = int(finite.sum())
    if n == 0:
        return {"mean": np.nan, "t_stat": np.nan, "icir": np.nan, "n_sessions": 0}, sess
    vals = sess[finite]
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if n >= 2 else np.nan
    t_stat = mean / (std / math.sqrt(n)) if np.isfinite(std) and std > 0 else np.nan
    icir = mean / std if np.isfinite(std) and std > 0 else np.nan
    return {"mean": mean, "t_stat": float(t_stat), "icir": float(icir), "n_sessions": n}, sess


def compute_session_regimes(market: pd.DataFrame | None, nifty_ohlcv: pd.DataFrame | None,
                            sessions: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Descriptive session regimes, computed strictly pre-cutoff.

    vol_regime: prior 20-session NIFTY close-to-close realised vol (shifted one
    session so the regime is known at the open), split at its pre-cutoff
    median: 1=high_vol, 0=low_vol.
    trend_regime: NIFTY 5m intraday efficiency ratio |last-first| / sum|dClose|
    for the session, split at the pre-cutoff median: 1=trend, 0=mean_reverting.
    """
    vol_idx = np.full(len(sessions), -1, dtype=int)
    trend_idx = np.full(len(sessions), -1, dtype=int)
    meta: dict[str, Any] = {}
    if market is not None and len(market) and "Close" in market:
        mclose = market.Close.astype(float).groupby(market.index.normalize()).last().sort_index()
        rets = mclose.pct_change(fill_method=None)
        vol20 = rets.rolling(20, min_periods=20).std().shift(1)
        vol20 = vol20.loc[vol20.index < CUTOFF]
        finite_vol = vol20.dropna()
        if len(finite_vol):
            thr = float(np.median(finite_vol.to_numpy()))
            for i, d in enumerate(sessions):
                v = vol20.get(d, np.nan)
                if np.isfinite(v):
                    vol_idx[i] = 1 if v > thr else 0
            meta.update({"vol_definition": "prior-20-session NIFTY close-to-close realised vol, shifted 1 session",
                         "vol_median_threshold": thr, "vol_sessions_low": int((vol_idx == 0).sum()),
                         "vol_sessions_high": int((vol_idx == 1).sum()),
                         "vol_sessions_unknown": int((vol_idx < 0).sum())})
    src = nifty_ohlcv if nifty_ohlcv is not None and len(nifty_ohlcv) and "Close" in nifty_ohlcv else market
    if src is not None and len(src) and "Close" in src:
        close = src.Close.astype(float).sort_index()
        close = close.loc[close.index < CUTOFF]
        day = close.index.normalize()
        grp = close.groupby(day)
        first = grp.first()
        last = grp.last()
        path = close.diff().abs().groupby(day).sum()
        eff = (last - first).abs() / path.replace(0, np.nan)
        eff = eff.loc[np.isfinite(eff)]
        if len(eff):
            thr = float(np.median(eff.to_numpy()))
            for i, d in enumerate(sessions):
                v = eff.get(d, np.nan)
                if np.isfinite(v):
                    trend_idx[i] = 1 if v > thr else 0
            meta.update({"trend_definition": "NIFTY 5m intraday efficiency ratio |last-first|/sum|dClose| > pre-cutoff median",
                         "trend_median_threshold": thr,
                         "trend_sessions_trend": int((trend_idx == 1).sum()),
                         "trend_sessions_mean_reverting": int((trend_idx == 0).sum()),
                         "trend_sessions_unknown": int((trend_idx < 0).sum())})
    return vol_idx, trend_idx, meta


def tod_bucket_labels(timestamps: pd.DatetimeIndex) -> np.ndarray:
    """09:20-10:15 / 10:15-13:00 / 13:00-14:45, half-open on close stamps."""
    clock = timestamps.hour * 60 + timestamps.minute
    out = np.full(len(timestamps), -1, dtype=int)
    out[(clock >= 9 * 60 + 20) & (clock < 10 * 60 + 15)] = 0
    out[(clock >= 10 * 60 + 15) & (clock < 13 * 60)] = 1
    out[(clock >= 13 * 60) & (clock < 14 * 60 + 45)] = 2
    return out


TOD_LABELS = ["09:20-10:15", "10:15-13:00", "13:00-14:45"]


def pair_metrics(xf: np.ndarray, y: np.ndarray, *, session_idx: np.ndarray, nsess: int,
                 fold_idx_ts: np.ndarray, nfold: int, slice_defs: list[tuple[str, str, np.ndarray]],
                 min_symbols: int = MIN_SYMBOLS) -> dict[str, Any] | None:
    """Model-free cross-sectional IC and decile-tail metrics for one (feature,target)."""
    xf = np.asarray(xf, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if not (np.isfinite(xf).any() and np.isfinite(y).any()):
        return None
    valid = np.isfinite(xf) & np.isfinite(y)
    n_per_ts = valid.sum(axis=1)
    rows = np.where(n_per_ts >= min_symbols)[0]
    if len(rows) == 0:
        return None
    xv = np.where(valid[rows], xf[rows], np.nan)
    yv = np.where(valid[rows], y[rows], np.nan)
    rx = _fast_rankdata_2d(xv)
    ry = _fast_rankdata_2d(yv)
    n = n_per_ts[rows].astype(float)
    mx = np.nansum(rx, axis=1) / n
    my = np.nansum(ry, axis=1) / n
    dx = rx - mx[:, None]
    dy = ry - my[:, None]
    dx = np.where(np.isfinite(dx), dx, 0.0)
    dy = np.where(np.isfinite(dy), dy, 0.0)
    cov = (dx * dy).sum(axis=1)
    vx = (dx * dx).sum(axis=1)
    vy = (dy * dy).sum(axis=1)
    denom = np.sqrt(vx * vy)
    with np.errstate(invalid="ignore", divide="ignore"):
        ic_vals = np.where((vx > 0) & (vy > 0) & np.isfinite(denom), cov / denom, np.nan)
    T = len(xf)
    ic_t = np.full(T, np.nan)
    ic_t[rows] = ic_vals
    ic_global, ic_sess = _session_mean_summary(ic_t, session_idx, nsess)
    mean_ic = ic_global["mean"]
    direction = 1.0 if (not np.isfinite(mean_ic) or mean_ic >= 0) else -1.0
    n_valid_t = int(np.isfinite(ic_vals).sum())
    if n_valid_t == 0:
        return None

    # Decile tails on the same pairwise-valid cross-section, oriented to IC sign.
    # Ties are broken deterministically by original symbol-column order (stable sort).
    scores = np.where(valid[rows], direction * xf[rows], np.nan)
    order = np.argsort(scores, axis=1, kind="stable")
    y_sorted = np.take_along_axis(yv, order, axis=1)
    n_i = n_per_ts[rows]
    k_i = np.maximum(1, np.ceil(0.1 * n_i).astype(int))
    col = np.arange(xf.shape[1])[None, :]
    bottom_mask = col < k_i[:, None]
    top_mask = (col >= (n_i - k_i)[:, None]) & (col < n_i[:, None])
    univ = np.nansum(yv, axis=1) / n_i
    top = np.nansum(np.where(top_mask, y_sorted, 0.0), axis=1) / k_i
    bottom = np.nansum(np.where(bottom_mask, y_sorted, 0.0), axis=1) / k_i
    long_t = np.full(T, np.nan)
    short_t = np.full(T, np.nan)
    long_t[rows] = (top - univ) * 1e4
    short_t[rows] = (univ - bottom) * 1e4
    spread_t = long_t + short_t
    long_sum, _ = _session_mean_summary(long_t, session_idx, nsess)
    short_sum, _ = _session_mean_summary(short_t, session_idx, nsess)
    spread_sum, _ = _session_mean_summary(spread_t, session_idx, nsess)
    mean_long = long_sum["mean"]
    mean_short = short_sum["mean"]
    mean_spread = spread_sum["mean"]
    both_tails = bool(np.isfinite(mean_long) and np.isfinite(mean_short)
                      and mean_long > 0 and mean_short > 0)

    # Quarterly fold stability: calendar quarters from first to last pre-cutoff session.
    fold_rows = []
    fold_ics = np.full(nfold, np.nan)
    fold_sessions = np.zeros(nfold, dtype=int)
    fold_timestamps = np.zeros(nfold, dtype=int)
    for q in range(nfold):
        mask_q = fold_idx_ts == q
        _, sess_vals = _session_mean_summary(ic_t, session_idx, nsess, mask=mask_q)
        finite_sess = np.isfinite(sess_vals)
        vals_fold = sess_vals[finite_sess]
        fold_ic = float(np.mean(vals_fold)) if len(vals_fold) else np.nan
        n_sess_q = int(len(vals_fold))
        n_ts_q = int(np.isfinite(ic_t[mask_q]).sum())
        fold_ics[q] = fold_ic
        fold_sessions[q] = n_sess_q
        fold_timestamps[q] = n_ts_q
        fold_rows.append({
            "fold_idx": q, "fold_mean_ic": fold_ic, "n_sessions": n_sess_q,
            "n_timestamps": n_ts_q,
        })
    overall_sign = 1 if (np.isfinite(mean_ic) and mean_ic > 0) else (-1 if (np.isfinite(mean_ic) and mean_ic < 0) else 0)
    for row, f_ic in zip(fold_rows, fold_ics):
        row["fold_positive_ic"] = bool(np.isfinite(f_ic) and f_ic > 0)
        row["sign_consistent_with_overall"] = bool(
            overall_sign != 0 and np.isfinite(f_ic) and ((f_ic > 0) == (overall_sign > 0))
        )
    finite_folds = fold_ics[np.isfinite(fold_ics)]
    positive_share = float(np.sum(finite_folds > 0) / nfold) if nfold else np.nan
    consistent_share = float(sum(1 for r in fold_rows if r["sign_consistent_with_overall"]) / nfold) if nfold else np.nan
    min_fold_ic = float(np.min(finite_folds)) if len(finite_folds) else np.nan
    max_fold_ic = float(np.max(finite_folds)) if len(finite_folds) else np.nan

    # Conditional slices (TOD buckets + vol/trend session regimes).
    slice_rows = []
    for slice_type, slice_value, ts_mask in slice_defs:
        ic_s, _ = _session_mean_summary(ic_t, session_idx, nsess, mask=ts_mask)
        l_s, _ = _session_mean_summary(long_t, session_idx, nsess, mask=ts_mask)
        sh_s, _ = _session_mean_summary(short_t, session_idx, nsess, mask=ts_mask)
        sp_s, _ = _session_mean_summary(spread_t, session_idx, nsess, mask=ts_mask)
        lv, shv, spv = l_s["mean"], sh_s["mean"], sp_s["mean"]
        slice_rows.append({
            "slice_type": slice_type, "slice_value": slice_value,
            "mean_ic": ic_s["mean"], "session_t_stat": ic_s["t_stat"], "icir": ic_s["icir"],
            "long_bps": lv, "short_bps": shv, "long_minus_short_bps": spv,
            "both_tails_positive": bool(np.isfinite(lv) and np.isfinite(shv) and lv > 0 and shv > 0),
            "n_sessions": ic_s["n_sessions"],
            "n_timestamps": int(np.sum(np.isfinite(ic_t) & ts_mask)),
        })

    n_obs = int(valid[rows].sum())
    return {
        "n_obs": n_obs,
        "n_timestamps": int(len(rows)),
        "n_timestamps_ic": n_valid_t,
        "n_sessions": ic_global["n_sessions"],
        "mean_ts_ic": float(np.nanmean(ic_vals)) if n_valid_t else np.nan,
        "mean_ic": mean_ic,
        "session_t_stat": ic_global["t_stat"],
        "icir": ic_global["icir"],
        "direction": direction,
        "long_bps": mean_long,
        "short_bps": mean_short,
        "long_minus_short_bps": mean_spread,
        "both_tails_positive": both_tails,
        "long_bps_t_stat": long_sum["t_stat"],
        "short_bps_t_stat": short_sum["t_stat"],
        "spread_session_t_stat": spread_sum["t_stat"],
        "positive_fold_share": positive_share,
        "sign_consistent_fold_share": consistent_share,
        "min_fold_ic": min_fold_ic,
        "max_fold_ic": max_fold_ic,
        "n_folds_expected": int(nfold),
        "n_folds_with_data": int(np.isfinite(fold_ics).sum()),
        "fold_ics": [None if not np.isfinite(v) else float(v) for v in fold_ics],
        "fold_rows": fold_rows,
        "slice_rows": slice_rows,
    }

def _normalizers(symbol: Any) -> dict[str, str]:
    s = str(symbol).strip().upper()
    stripped = s
    for suffix in (".NS", ".BO", "-EQ", "_EQ", " NSE", " BSE"):
        if stripped.endswith(suffix):
            stripped = stripped[: -len(suffix)]
    return {"raw_upper": s, "strip_exchange": stripped, "alnum": _alnum_symbol(s)}


def _symbol_set_audit(archive_symbols: list[str], fno_combined: pd.DataFrame,
                      fno_raw_audit: dict[str, Any]) -> dict[str, Any]:
    arch = sorted(set(map(_norm_symbol, archive_symbols)))
    fno_syms = sorted({_norm_symbol(s) for s in fno_combined.get("_sym_norm", pd.Series(dtype=str)).dropna()})
    out = {
        "archive_symbols_total": len(arch),
        "fno_symbols_pre_cutoff_union": len(fno_syms),
        "intersection_counts_by_normalizer": {},
        "special_char_archive_symbols_absent_from_fno": [],
        "special_char_fno_symbols_absent_from_archive": [],
        "intersection_by_fno_file": {},
    }
    for norm in ("raw_upper", "strip_exchange", "alnum"):
        a = {_normalizers(s)[norm] for s in arch}
        f = {_normalizers(s)[norm] for s in fno_syms}
        out["intersection_counts_by_normalizer"][norm] = int(len(a & f))
    archive_special = [s for s in arch if any(not c.isalnum() for c in s)]
    fno_special = [s for s in fno_syms if any(not c.isalnum() for c in s)]
    fno_set = set(fno_syms)
    arch_set = set(arch)
    out["special_char_archive_symbols_absent_from_fno"] = sorted(
        s for s in archive_special if s not in fno_set and _normalizers(s)["alnum"] not in
        {_normalizers(x)["alnum"] for x in fno_syms}
    )
    out["special_char_fno_symbols_absent_from_archive"] = sorted(
        s for s in fno_special if s not in arch_set and _normalizers(s)["alnum"] not in
        {_normalizers(x)["alnum"] for x in arch}
    )
    for fname, info in fno_raw_audit.items():
        slist = info.get("symbols_list")
        if isinstance(slist, list):
            out["intersection_by_fno_file"][fname] = {
                "fno_symbols_pre_cutoff": len(slist),
                "archive_intersection_pre_cutoff": int(len(arch_set & set(slist))),
            }
    inter_alnum = int(out["intersection_counts_by_normalizer"].get("alnum", 0))
    non_fno = max(0, len(arch) - inter_alnum)
    equal_norms = len(set(out["intersection_counts_by_normalizer"].values())) == 1
    out["naming_mismatch_causes_bottleneck"] = not equal_norms
    out["naming_mismatch_explanation"] = (
        f"Normalizers (raw_upper/strip_exchange/alnum) yield {out['intersection_counts_by_normalizer']} "
        f"pre-cutoff archive/FNO intersecting symbols across {len(arch)} archive equities; "
        f"{non_fno} archive symbols are absent from the pre-cutoff FNO union ({len(fno_syms)} symbols), "
        "so universe availability—not symbol-name mismatch—causes the bottleneck."
    )
    return out


def _summary_stats(values: Iterable[float]) -> dict[str, Any]:
    arr = np.asarray(list(values), dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "n": int(len(arr)),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "mean": float(np.mean(arr)),
        "max": float(np.max(arr)),
    }


def _sector_inventory(root: Path, sector_raw: dict[str, pd.DataFrame | None],
                      liquid_symbols: set[str] | None = None) -> dict[str, Any]:
    mapping_counts: dict[str, int] = {}
    for sym, sector in SECTOR_MAP.items():
        mapping_counts[sector] = mapping_counts.get(sector, 0) + 1
    files = {}
    for name in sorted(sector_raw.keys()):
        frame = sector_raw.get(name)
        if frame is None or frame.empty:
            files[name] = {"present_in_local_root": False,
                           "required_by_sector_map": name in REQUIRED_SECTOR_CSV or name in mapping_counts}
            continue
        day = frame.index.normalize()
        files[name] = {
            "present_in_local_root": True,
            "required_by_sector_map": name in REQUIRED_SECTOR_CSV or name in mapping_counts,
            "source": "Kaggle_5m_Equity_Source/" + name + "_5minute.csv",
            "raw_timestamp_convention": "bar-start 09:15..15:25; shifted +5m to close-stamp before use",
            "rows_pre_cutoff_used": int(len(frame)),
            "sessions_pre_cutoff": int(day.nunique()),
            "first_close_stamp_pre_cutoff": str(frame.index.min()),
            "last_close_stamp_pre_cutoff": str(frame.index.max()),
            "bars_per_session_median": float(pd.Series(day).value_counts().median()),
            "columns": list(map(str, frame.columns)),
            "mapped_symbols_count": int(mapping_counts.get(name, 0)),
        }
    map_syms = sorted(SECTOR_MAP)
    liq = sorted(liquid_symbols) if liquid_symbols is not None else []
    liq_unmapped = [s for s in liq if s not in SECTOR_MAP]
    return {
        "sector_map_type": "static business-sector approximation; no point-in-time index membership roster exists in Drive",
        "liquid_fno_universe_pre_cutoff_symbols": len(map_syms),
        "symbols_mapped_to_sector_index": len(map_syms),
        "liquid_symbols_evaluated": len(liq),
        "liquid_symbols_mapped_to_sector_index": len(liq) - len(liq_unmapped),
        "unmapped_symbols": liq_unmapped,
        "symbols_per_sector": dict(sorted(mapping_counts.items())),
        "sector_mapping": dict(sorted(SECTOR_MAP.items())),
        "mapped_symbols": map_syms,
        "raw_sector_csv_inventory": files,
        "other_available_raw_sector_csv_note": (
            "Kaggle_5m_Equity_Source also contains NIFTY CAPITAL MKT (starts 2025-04-01), "
            "CONSR DURBL, CHEMICALS, IND TOURISM, MS IT TELCM, NEW CONSUMP etc. Only the "
            "indices with full 2024-01-01..2026-05-06 pre-cutoff coverage were used; CAPITAL MKT "
            "was not used because it lacks 2024 coverage."
        ),
    }


def _index_file_inventory(root: Path) -> dict[str, Any]:
    meta = root / "research_meta" / "index_5m_files.json"
    names: list[str] = []
    if meta.is_file():
        doc = json.loads(meta.read_text())
        names = doc.get("names", doc if isinstance(doc, list) else [])
        names = sorted(str(n) for n in names)
    elif (root / "research_meta" / "index_5m_files.txt").is_file():
        names = sorted(x.strip() for x in (root / "research_meta" / "index_5m_files.txt").read_text().splitlines() if x.strip())
    index_files = [n for n in names if n.startswith("INDEX__NIFTY")]
    return {
        "drive_5m_archive_files_total": len(names),
        "index_nifty_5m_files_count": len(index_files),
        "index_nifty_5m_files": index_files,
        "all_5m_archive_files": names,
        "schema": ["timestamp", "instrument", "category", "timeframe", "source", "return_1",
                   "return_3", "return_6", "momentum_12", "range_pct", "body_pct",
                   "close_location", "realized_volatility_12"],
        "timestamp_convention": "bar-start 09:15..15:25 IST (raw Kaggle context convention)",
        "probed_schema_and_range": (
            "Earlier Drive probes sampled 6 index files (BANK/IT/AUTO/PHARMA/FMCG/METAL): all "
            "shared this schema and pre-cutoff coverage 2015-01-09 09:15..2026-05-06 15:25 "
            "(~2,791 sessions); derived features only, no OHLCV columns."
        ),
        "pre_cutoff_coverage_note": (
            f"All {len(index_files)} INDEX__NIFTY_*__5minute.parquet files are listed above; raw Kaggle 5m CSVs "
            "(used for sector context) provide OHLCV for all mapped sector indices over "
            "2024-01-01..2026-05-06 pre-cutoff."
        ),
    }

PR4_BASE_COLS = [f for f in M.FEATURES if f not in M.RANKS]


def build_panel_and_audit(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build the pre-cutoff liquid-MIS panel and the complete Part-1 universe audit."""
    root = Path(root)
    fno, fno_combined, fno_sources, fno_raw_audit = load_fno_tables(root)
    nifty_path = R._local_first(root, f"{ARCHIVE_REL}/symbol={R.NIFTY_SYMBOL}", R.NIFTY_FILES)
    if nifty_path is None:
        raise FileNotFoundError(f"missing pre-cutoff NIFTY archive in {root / ARCHIVE_REL}")
    market = load_market_close_only(nifty_path)
    if market.empty:
        raise ValueError("pre-cutoff NIFTY archive is empty")
    mf = F.market_features_5m(market) if len(market) else None
    market_close = market.Close.groupby(market.index.normalize()).last()

    sector_raw = {name: load_sector_ohlcv(root, name) for name in REQUIRED_SECTOR_CSV}
    # Include any extra NIFTY index 5m CSVs present locally in the inventory (never used for
    # signals unless their index is in the mapped 2024-Apr-2026 complete-coverage set).
    kag_dir = root / "Kaggle_5m_Equity_Source"
    if kag_dir.is_dir():
        for csv_path in sorted(kag_dir.glob("NIFTY*_5minute.csv")):
            extra_name = csv_path.name[: -len("_5minute.csv")]
            if extra_name not in sector_raw:
                try:
                    sector_raw[extra_name] = load_raw_context_csv(csv_path)
                except Exception:
                    sector_raw[extra_name] = None
    nifty_target_df = sector_raw.get("NIFTY 50")
    if nifty_target_df is not None and not nifty_target_df.empty:
        benchmark_ohlcv: pd.DataFrame | None = nifty_target_df
        benchmark_target_source = "Kaggle_5m_Equity_Source/NIFTY 50_5minute.csv (next-bar Open, 09:20..15:30)"
    else:
        benchmark_ohlcv = market
        benchmark_target_source = f"{ARCHIVE_REL}/symbol={R.NIFTY_SYMBOL} (Close fallback, 09:25..15:30)"
    sector_rets_cache = {name: _precompute_sector_returns(df) for name, df in sector_raw.items()}
    meta, empty_meta, has_roster, meta_source, roster_exists = load_metadata(root)
    paths = local_archive_paths(root)
    archive_symbols = archive_symbol_names(root)
    symbol_audit = _symbol_set_audit(archive_symbols, fno_combined, fno_raw_audit)

    stage_names = [
        "valid_feature_rows", "decision_before_14_45", "fno_available_member",
        "adtv_ge_25cr", "price_ge_100", "zero_vol_le_2pct", "liquid_mis_ok",
    ]
    stage_row_counts = {name: 0 for name in stage_names}
    stage_records: list[pd.DataFrame] = []
    exit_records: list[pd.DataFrame] = []
    raw_rows_total = 0
    raw_sessions_total = 0
    invalid_ohlcv_rows = 0
    zero_volume_bars = 0
    negative_volume_bars = 0
    session_bar_counts: list[int] = []
    raw_first: list[str] = []
    raw_last: list[str] = []
    processed_symbols: list[str] = []
    liquid_symbols: set[str] = set()
    valid_exit_symbols: set[str] = set()
    symbol_missing_sector: list[str] = []
    prefix_checks: dict[str, bool] = {}
    parts: list[pd.DataFrame] = []

    total_paths = len(paths)
    for sym_i, (sym, path) in enumerate(sorted(paths.items()), 1):
        if sym_i % 100 == 0 or sym_i == total_paths:
            print(f"  processed {sym_i}/{total_paths} archive symbols (liquid={len(liquid_symbols)})", flush=True)
        x = load_archive_frame(path)
        if x.empty:
            continue
        processed_symbols.append(sym)
        raw_rows_total += len(x)
        raw_day = x.index.normalize()
        raw_sessions_total += int(raw_day.nunique())
        session_bar_counts.extend(raw_day.value_counts().sort_index().astype(int).tolist())
        raw_first.append(str(x.index.min()))
        raw_last.append(str(x.index.max()))
        fields = x.reindex(columns=["Open", "High", "Low", "Close", "Volume"]).apply(pd.to_numeric, errors="coerce")
        valid_bar = (np.isfinite(fields[["Open", "High", "Low", "Close", "Volume"]]).all(axis=1)
                     & fields[["Open", "High", "Low", "Close"]].gt(0).all(axis=1)
                     & fields.High.ge(fields.Low) & fields.Volume.ge(0))
        invalid_ohlcv_rows += int((~valid_bar).sum())
        zero_volume_bars += int((fields.Volume == 0).sum())
        negative_volume_bars += int((fields.Volume < 0).sum())

        metadata = meta.get(sym, empty_meta)
        base = M.symbol_features(
            x, mf, market_close, fno.get(sym), metadata,
            has_roster=has_roster, min_adtv_cr=MIN_ADTV_CR, min_price=MIN_PRICE,
        )
        if base.empty:
            continue
        clock_min = base.index.hour * 60 + base.index.minute
        m_valid = pd.Series(True, index=base.index)
        m_clock = pd.Series(clock_min < LAST_ENTRY_MIN, index=base.index)
        m_member = base["fno_available"].eq(1)
        m_adtv = base["adtv_20d_inr"].ge(MIN_ADTV_CR * 1e7)
        m_price = base["prev_close"].ge(MIN_PRICE)
        m_zero = base["zero_vol_bar_share_20d"].le(MAX_ZERO_VOL_SHARE)
        m_excluded = pd.Series(False, index=base.index)
        if has_roster:
            m_excluded = metadata.reindex(base.index.normalize()).reindex(columns=M.SURVEILLANCE).eq(True).any(axis=1).to_numpy()
        cumulative = {
            "valid_feature_rows": m_valid,
            "decision_before_14_45": m_clock,
            "fno_available_member": m_clock & m_member,
            "adtv_ge_25cr": m_clock & m_member & m_adtv,
            "price_ge_100": m_clock & m_member & m_adtv & m_price,
            "zero_vol_le_2pct": m_clock & m_member & m_adtv & m_price & m_zero,
            "liquid_mis_ok": m_clock & m_member & m_adtv & m_price & m_zero & ~m_excluded,
        }
        # Audit by PR4 liquid_mis_ok (which does not include clock) for parity check.
        liquid_mask = base["liquid_mis_ok"].to_numpy(bool)
        if not np.array_equal(liquid_mask & m_clock.to_numpy(bool),
                              np.asarray(cumulative["liquid_mis_ok"], dtype=bool)):
            raise AssertionError(f"{sym}: liquid_mis_ok mask diverged from PR4 symbol_features")
        day_idx = base.index.normalize()
        day_ns = day_idx.as_unit("ns").asi8
        udays_ns, day_inv = np.unique(day_ns, return_inverse=True)
        sess_stage = pd.DataFrame({"session": pd.to_datetime(udays_ns, unit="ns", utc=True).tz_convert(IST)})
        for name, mask in cumulative.items():
            arr = np.asarray(mask, dtype=bool)
            stage_row_counts[name] += int(arr.sum())
            out_day = np.zeros(len(udays_ns), dtype=bool)
            np.logical_or.at(out_day, day_inv, arr)
            sess_stage[name] = out_day
        sess_stage["symbol"] = sym
        stage_records.append(sess_stage)

        decisions = base.index[np.asarray(cumulative["liquid_mis_ok"], dtype=bool)]
        if len(decisions):
            liquid_symbols.add(sym)
        else:
            continue
        sector_name = SECTOR_MAP.get(sym)
        sector_frame = sector_raw.get(sector_name) if sector_name else None
        if sector_frame is None:
            symbol_missing_sector.append(sym)
        cand = candidate_features(
            x, base, sector_frame,
            sector_returns=sector_rets_cache.get(sector_name) if sector_name else None,
        )
        targets = make_targets(x, decisions, benchmark_ohlcv, sector_frame)
        valid_exit = targets["raw_session_exit"].notna().to_numpy()
        dec_day = decisions.normalize()
        exit_frame = pd.DataFrame({
            "session": dec_day, "symbol": sym, "decision_rows": 1,
            "valid_exit_rows": valid_exit.astype(int),
            "entry_valid": np.isfinite(targets["entry_open"].to_numpy()),
            "exit_fallback": targets["exit_fallback"].astype(bool).to_numpy() & valid_exit,
        })
        exit_group = exit_frame.groupby(["session", "symbol"], as_index=False).sum()
        exit_group["symbol_has_valid_exit"] = exit_group["valid_exit_rows"] > 0
        exit_records.append(exit_group)
        if valid_exit.any():
            valid_exit_symbols.add(sym)

        part = base.loc[decisions, PR4_BASE_COLS].astype("float32").copy()
        part["bar_pressure"] = base.loc[decisions, "bar_pressure"].astype("float32")
        part = part.join(cand.loc[decisions, CANDIDATE_FEATURES])
        for col in [c for c in targets.columns if c.startswith(("raw_", "mkt_ret_", "sector_ret_"))]:
            part[col] = targets[col].to_numpy(dtype=float).astype("float32")
        part["symbol"] = sym
        part["decision_ts"] = decisions
        parts.append(part.reset_index(drop=True))

        # Optional prefix-invariance spot-check on the first processed symbol.
        if not prefix_checks and len(decisions) > 30:
            row = min(len(decisions) // 2, len(decisions) - 2)
            stamp = decisions[row]
            prefix_x = x.loc[:stamp]
            prefix_market = market.loc[:stamp]
            prefix_mf = F.market_features_5m(prefix_market) if len(prefix_market) else None
            prefix_mc = prefix_market.Close.groupby(prefix_market.index.normalize()).last()
            prefix_base = M.symbol_features(
                prefix_x, prefix_mf, prefix_mc, fno.get(sym), metadata,
                has_roster=has_roster, min_adtv_cr=MIN_ADTV_CR, min_price=MIN_PRICE,
            )
            prefix_sector = sector_frame.loc[:stamp] if sector_frame is not None else None
            prefix_cand = candidate_features(prefix_x, prefix_base, prefix_sector)
            full_vals = cand.loc[stamp, CANDIDATE_FEATURES].to_numpy(dtype=float)
            pref_vals = prefix_cand.reindex([stamp]).loc[stamp, CANDIDATE_FEATURES].to_numpy(dtype=float)
            prefix_checks[f"{sym}@{stamp.isoformat()}"] = bool(np.allclose(
                full_vals, pref_vals, equal_nan=True, rtol=1e-6, atol=1e-8))

    if not parts:
        audit = {
            "cutoff": str(CUTOFF), "strict_pre_cutoff_only": True,
            "holdout_quarantined": {"start": HOLDOUT_START, "end": HOLDOUT_END},
            "base_branch": BASE_BRANCH,
            "error": "no pre-cutoff liquid MIS decision rows built",
        }
        return pd.DataFrame(index=pd.DatetimeIndex([], tz=IST)), audit

    panel = pd.concat(parts, ignore_index=True)
    # Defensive global cutoff quarantine.
    panel = panel.loc[pd.DatetimeIndex(panel["decision_ts"]) < CUTOFF].copy()
    for h in HORIZONS:
        raw = panel[f"raw_{h}"].to_numpy(dtype=float)
        panel[f"mkt_excess_{h}"] = (raw - panel[f"mkt_ret_{h}"].to_numpy(dtype=float)).astype("float32")
        med = panel.groupby("decision_ts")[f"raw_{h}"].transform("median").to_numpy(dtype=float)
        panel[f"cs_excess_{h}"] = (raw - med).astype("float32")
        panel[f"sector_excess_{h}"] = (raw - panel[f"sector_ret_{h}"].to_numpy(dtype=float)).astype("float32")
    panel["liquid_mis_ok"] = True
    M.add_ranks(panel)
    panel["symbol"] = panel["symbol"].astype("category")
    keep_cols = ["symbol", "decision_ts", *ALL_FEATURES, *TARGET_COLS]
    missing_feat = [c for c in ALL_FEATURES if c not in panel.columns]
    if missing_feat:
        raise ValueError(f"missing panel features: {missing_feat}")
    panel = panel[keep_cols]

    # Aggregate Part-1 funnel.
    stage_df = pd.concat(stage_records, ignore_index=True)
    stage_summary = {}
    for name in stage_names:
        mask = stage_df[name].fillna(False).astype(bool)
        stage_summary[name] = {
            "rows": int(stage_row_counts[name]),
            "symbol_sessions": int(mask.sum()),
            "symbols": int(stage_df.loc[mask, "symbol"].nunique()),
        }
    # Entry/exit label funnel after liquid_mis_ok & <14:45.
    panel_sessions = sorted(pd.DatetimeIndex(panel["decision_ts"]).normalize().unique())
    exit_df = pd.concat(exit_records, ignore_index=True)
    sess_group = exit_df.groupby("session").agg(
        decision_rows=("decision_rows", "sum"), valid_exit_rows=("valid_exit_rows", "sum"),
        symbols_with_decisions=("symbol", "nunique"),
    )
    symbols_valid = exit_df[exit_df["symbol_has_valid_exit"]].groupby("session")["symbol"].nunique()
    sess_group["symbols_with_valid_exit"] = symbols_valid.reindex(sess_group.index, fill_value=0)
    sess_group = sess_group.sort_index()
    valid_exit_rows_by_session = {str(d.date()): int(n) for d, n in sess_group["valid_exit_rows"].items()}
    symbols_with_valid_exit_by_session = {str(d.date()): int(n) for d, n in sess_group["symbols_with_valid_exit"].items()}
    nonzero_valid = sess_group.loc[sess_group["valid_exit_rows"] > 0]
    symbols_counts = nonzero_valid["symbols_with_valid_exit"]
    valid_rows_counts = nonzero_valid["valid_exit_rows"]

    stage_summary["entry_open_valid_and_session_exit_valid"] = {
        "rows": int(exit_df["valid_exit_rows"].sum()),
        "decision_rows": int(exit_df["decision_rows"].sum()),
        "entry_valid_rows": int(exit_df["entry_valid"].sum()),
        "exit_fallback_rows": int(exit_df["exit_fallback"].sum()),
        "symbol_sessions": int(exit_df["symbol_has_valid_exit"].sum()),
        "symbols": int(exit_df.loc[exit_df["symbol_has_valid_exit"], "symbol"].nunique()),
        "zero_coverage_sessions_among_decision_sessions": int((sess_group["valid_exit_rows"] == 0).sum()),
    }
    fno_folder = root / FNO_REL
    fno_local_files = sorted(p.name for p in fno_folder.glob("*")) if fno_folder.is_dir() else []
    intraday_fno_candidates = [n for n in fno_local_files if any(t in n.lower() for t in ("5m", "5min", "intraday", "snapshot", "oi"))]
    safe_fno_audit = {}
    for k, v in fno_raw_audit.items():
        v2 = {kk: vv for kk, vv in v.items() if kk != "symbols_list"}
        if isinstance(v.get("symbols_list"), list):
            v2["symbols_pre_cutoff_count_from_list"] = len(v["symbols_list"])
        safe_fno_audit[k] = v2

    audit = {
        "candidate_only": True,
        "cutoff": str(CUTOFF),
        "strict_pre_cutoff_only": True,
        "holdout_quarantined": {"start": HOLDOUT_START, "end": HOLDOUT_END,
                                "note": "No holdout rows read/evaluated/scored; post-2026-12-11 data untouched."},
        "base_branch": BASE_BRANCH,
        "pr4_settings": {
            "universe_mode": "liquid_mis",
            "min_adtv_cr": MIN_ADTV_CR,
            "min_adtv_inr": MIN_ADTV_CR * 1e7,
            "adtv_units": "INR (rupees); min_adtv_cr * 1e7 = 25 crore = 250,000,000 INR",
            "adtv_formula": "session turnover = sum over 5m bars of Close * Volume; trailing 20 completed sessions mean; shifted 1 session; all 20 prior sessions required",
            "min_price": MIN_PRICE,
            "max_zero_vol_bar_share_20d": MAX_ZERO_VOL_SHARE,
            "last_entry_time_exclusive": "14:45 IST",
            "session_exit_open_time": "15:10 IST (fallback 15:05 only when 15:10 bar open missing)",
            "bar_grid": "5m close-stamped 09:20..15:30 IST",
        },
        "funnel": {
            "archive_symbols_total": int(symbol_audit["archive_symbols_total"]),
            "archive_symbols_downloaded_and_processed": int(len(processed_symbols)),
            "archive_fno_intersection_pre_cutoff": int(symbol_audit["intersection_counts_by_normalizer"].get("alnum", 0)),
            "archive_fno_naming_audit": {
                **{k: v for k, v in symbol_audit.items()
                   if k in ("archive_symbols_total", "fno_symbols_pre_cutoff_union",
                            "intersection_counts_by_normalizer", "intersection_by_fno_file",
                            "special_char_archive_symbols_absent_from_fno",
                            "special_char_fno_symbols_absent_from_archive",
                            "naming_mismatch_causes_bottleneck", "naming_mismatch_explanation")},
            },
            "fno_files_pre_cutoff": safe_fno_audit,
            "fno_sources_loaded": fno_sources,
            "metadata_symbols": int(len(meta)),
            "metadata_source": meta_source,
            "metadata_roster_present": bool(roster_exists),
            "metadata_explanation": (
                "metadata_symbols=0 because production_data/nse_official/context/pit_mis_roster.parquet "
                "is absent (context only has daily_context.parquet) and no --mis-roster was supplied; "
                "PR4 load_metadata returns empty dict and symbol_features falls back to member = fno_available == 1."
                if not roster_exists else "pit_mis_roster.parquet present."
            ),
            "raw_archive_pre_cutoff": {
                "rows": int(raw_rows_total),
                "symbol_sessions": int(raw_sessions_total),
                "invalid_ohlcv_rows_in_downloaded_archive_bars": int(invalid_ohlcv_rows),
                "zero_volume_bars": int(zero_volume_bars),
                "negative_volume_bars": int(negative_volume_bars),
                "bars_per_symbol_session": _summary_stats(session_bar_counts),
                "first_timestamp": min(raw_first) if raw_first else None,
                "last_timestamp": max(raw_last) if raw_last else None,
            },
            "stages_sequential": [
                {"stage": name, **stage_summary[name]} for name in stage_names
            ] + [{"stage": "entry_valid_and_session_exit_valid", **stage_summary["entry_open_valid_and_session_exit_valid"]}],
            "individual_filter_pass_counts_among_valid_feature_rows": {
                "decision_before_14_45": int(stage_row_counts["decision_before_14_45"]),
            },
            "liquid_symbols_count": int(len(liquid_symbols)),
            "valid_exit_symbols_count": int(len(valid_exit_symbols)),
            "processed_symbols": sorted(processed_symbols),
            "valid_exit_rows_by_session_summary": _summary_stats(valid_rows_counts),
            "symbols_with_valid_exit_by_session_summary": _summary_stats(symbols_counts),
            "valid_exit_rows_by_session": valid_exit_rows_by_session,
            "symbols_with_valid_exit_by_session": symbols_with_valid_exit_by_session,
            "missing_exit_bar_drops": {
                "eligible_decision_rows": int(exit_df["decision_rows"].sum()),
                "entry_open_valid_rows": int(exit_df["entry_valid"].sum()),
                "session_exit_valid_rows": int(exit_df["valid_exit_rows"].sum()),
                "rows_with_nan_entry_open": int(exit_df["decision_rows"].sum() - exit_df["entry_valid"].sum()),
                "rows_missing_session_exit_after_valid_entry": int(
                    exit_df["entry_valid"].sum() - exit_df["valid_exit_rows"].sum()),
                "exit_fallback_rows": int(exit_df["exit_fallback"].sum()),
            },
            "benchmark_target_source": benchmark_target_source,
            "root_cause_summary": (
                f"Archive contains {symbol_audit['archive_symbols_total']} symbols "
                f"({len(processed_symbols)} downloaded/processed), of which "
                f"{symbol_audit['intersection_counts_by_normalizer'].get('alnum', 0)} intersect the pre-cutoff "
                f"FNO parquets ({symbol_audit['fno_symbols_pre_cutoff_union']} FNO union symbols). "
                f"With metadata_symbols={len(meta)}, membership uses fno_available==1; after ADTV>=25cr, "
                f"price>=100, zero-vol<=2% and exit-bar filters, {len(liquid_symbols)} symbols pass "
                f"({len(valid_exit_symbols)} with valid session exits; median "
                f"{_summary_stats(symbols_counts)['median']} symbols/session and "
                f"{_summary_stats(valid_rows_counts)['median']} valid exit rows/session)."
            ),
            "index_5m_archive_inventory": _index_file_inventory(root),
            "sector_inventory": _sector_inventory(root, sector_raw, liquid_symbols),
            "fno_intraday_snapshot_inventory": {
                "present": False if not intraday_fno_candidates else True,
                "local_fno_files": fno_local_files,
                "intraday_like_files_found": intraday_fno_candidates,
                "conclusion": (
                    "Drive contains only daily EOD UDiFF-derived F&O feature parquets (fno_daily_features_*.parquet) "
                    "and olo_minute_archive has no intraday F&O price/OI snapshot archive; intraday F&O price/OI snapshots are absent. "
                    "Gap documented: PR4 FNO features are strictly prior-day as-of values (merge_asof backward, <=7 days)."
                ),
            },
            "sector_missing_symbols": sorted(symbol_missing_sector),
            "prefix_invariance_spot_checks": prefix_checks,
            "quarantine_assertions": {
                "panel_min_decision_ts": str(pd.DatetimeIndex(panel["decision_ts"]).min()),
                "panel_max_decision_ts": str(pd.DatetimeIndex(panel["decision_ts"]).max()),
                "all_rows_strictly_before_cutoff": bool((pd.DatetimeIndex(panel["decision_ts"]) < CUTOFF).all()),
            },
        },
        "symbols": sorted(processed_symbols),
        "sector_map": dict(sorted(SECTOR_MAP.items())),
    }
    return panel, audit

IC_COLUMNS = [
    "feature", "feature_group", "target_mode", "horizon",
    "n_obs", "n_timestamps", "n_timestamps_ic", "n_sessions",
    "mean_ts_ic", "mean_ic", "session_t_stat", "icir", "direction",
    "long_bps", "short_bps", "long_minus_short_bps", "both_tails_positive",
    "long_bps_t_stat", "short_bps_t_stat", "spread_session_t_stat",
    "positive_fold_share", "sign_consistent_fold_share",
    "min_fold_ic", "max_fold_ic", "n_folds_expected", "n_folds_with_data",
    "gate_t_stat", "gate_fold_consistency", "gate_both_tails",
    "gate_spread_20bps", "passes_gate", "spread_ge_35bps", "clears_35bps",
]


def _blank_pair_result(nfold: int, slice_defs: list[tuple[str, str, np.ndarray]]) -> dict[str, Any]:
    nan = float("nan")
    return {
        "n_obs": 0, "n_timestamps": 0, "n_timestamps_ic": 0, "n_sessions": 0,
        "mean_ts_ic": nan, "mean_ic": nan, "session_t_stat": nan, "icir": nan,
        "direction": 1.0, "long_bps": nan, "short_bps": nan,
        "long_minus_short_bps": nan, "both_tails_positive": False,
        "long_bps_t_stat": nan, "short_bps_t_stat": nan, "spread_session_t_stat": nan,
        "positive_fold_share": nan, "sign_consistent_fold_share": nan,
        "min_fold_ic": nan, "max_fold_ic": nan,
        "n_folds_expected": int(nfold), "n_folds_with_data": 0,
        "fold_ics": [None] * nfold,
        "fold_rows": [{"fold_idx": q, "fold_mean_ic": nan, "n_sessions": 0,
                       "n_timestamps": 0, "fold_positive_ic": False,
                       "sign_consistent_with_overall": False} for q in range(nfold)],
        "slice_rows": [{"slice_type": st, "slice_value": sv, "mean_ic": nan,
                        "session_t_stat": nan, "icir": nan, "long_bps": nan,
                        "short_bps": nan, "long_minus_short_bps": nan,
                        "both_tails_positive": False, "n_sessions": 0, "n_timestamps": 0}
                       for st, sv, _ in slice_defs],
    }


def evaluate_panel(panel: pd.DataFrame, audit: dict[str, Any], root: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Compute IC matrix, fold stability, top-25 slices and hard-gate qualification."""
    root = Path(root)
    if panel.empty:
        raise ValueError("cannot evaluate an empty panel")
    timestamps = pd.DatetimeIndex(sorted(pd.DatetimeIndex(panel["decision_ts"]).unique()))
    symbols = sorted(map(str, panel["symbol"].astype(str).unique()))
    N = len(symbols)
    T = len(timestamps)
    sym_code = pd.Categorical(panel["symbol"].astype(str), categories=symbols).codes
    ts_code = timestamps.get_indexer(pd.DatetimeIndex(panel["decision_ts"]))
    flat = ts_code.astype(np.int64) * N + sym_code
    if len(np.unique(flat)) != len(flat):
        raise ValueError("panel has duplicate (decision_ts, symbol) rows")
    sessions = pd.DatetimeIndex(timestamps.normalize().unique())
    nsess = len(sessions)
    session_idx = sessions.get_indexer(timestamps.normalize())
    period_index = pd.PeriodIndex(sessions, freq="Q")
    all_periods = pd.period_range(period_index.min(), period_index.max(), freq="Q")
    fold_labels = [str(p) for p in all_periods]
    period_to_fold = {str(p): i for i, p in enumerate(all_periods)}
    session_fold_periods = [str(p) for p in period_index]
    session_fold_idx = np.array([period_to_fold[p] for p in session_fold_periods], dtype=int)
    nfold = len(all_periods)
    fold_idx_ts = session_fold_idx[session_idx]

    nifty_path = R._local_first(root, f"{ARCHIVE_REL}/symbol={R.NIFTY_SYMBOL}", R.NIFTY_FILES)
    market = load_market_close_only(nifty_path) if nifty_path else None
    nifty_raw = load_sector_ohlcv(root, "NIFTY 50")
    vol_sess, trend_sess, regime_meta = compute_session_regimes(market, nifty_raw, sessions)
    vol_ts = vol_sess[session_idx]
    trend_ts = trend_sess[session_idx]
    tod_ts = tod_bucket_labels(timestamps)
    slice_defs: list[tuple[str, str, np.ndarray]] = []
    for b, label in enumerate(TOD_LABELS):
        slice_defs.append(("tod", label, tod_ts == b))
    for val, label in ((0, "low_vol"), (1, "high_vol")):
        slice_defs.append(("vol_regime", label, vol_ts == val))
    for val, label in ((0, "mean_reverting"), (1, "trend")):
        slice_defs.append(("trend_regime", label, trend_ts == val))

    Y: dict[str, np.ndarray] = {}
    for tcol in TARGET_COLS:
        arr = np.full(T * N, np.nan, dtype=np.float64)
        arr[flat] = panel[tcol].to_numpy(dtype=np.float64)
        Y[tcol] = arr.reshape(T, N)

    fold_start = {str(p): str(p.start_time.date()) for p in all_periods}
    fold_end = {str(p): str(p.end_time.date()) for p in all_periods}
    ic_rows: list[dict[str, Any]] = []
    all_fold_rows: list[dict[str, Any]] = []
    all_slice_rows: list[dict[str, Any]] = []
    total_pairs = len(ALL_FEATURES) * len(MODES) * len(HORIZONS)
    done = 0
    for feature in ALL_FEATURES:
        xflat = np.full(T * N, np.nan, dtype=np.float64)
        xflat[flat] = panel[feature].to_numpy(dtype=np.float64)
        xf = xflat.reshape(T, N)
        for horizon in HORIZONS:
            for mode in MODES:
                tcol = f"{mode}_{horizon}"
                res = pair_metrics(
                    xf, Y[tcol], session_idx=session_idx, nsess=nsess,
                    fold_idx_ts=fold_idx_ts, nfold=nfold, slice_defs=slice_defs,
                )
                if res is None:
                    res = _blank_pair_result(nfold, slice_defs)
                row = {
                    "feature": feature, "feature_group": FEATURE_GROUP[feature],
                    "target_mode": mode, "horizon": horizon,
                    **{k: res[k] for k in IC_COLUMNS if k in res},
                }
                ic_rows.append(row)
                for fr in res["fold_rows"]:
                    q = fold_idx = int(fr["fold_idx"])
                    fold_label = fold_labels[q]
                    all_fold_rows.append({
                        "feature": feature, "feature_group": FEATURE_GROUP[feature],
                        "target_mode": mode, "horizon": horizon,
                        "fold": fold_label, "fold_start": fold_start[fold_label],
                        "fold_end": fold_end[fold_label],
                        "n_sessions": int(fr["n_sessions"]), "n_timestamps": int(fr["n_timestamps"]),
                        "fold_mean_ic": fr["fold_mean_ic"],
                        "fold_positive_ic": bool(fr["fold_positive_ic"]),
                        "sign_consistent_with_overall": bool(fr["sign_consistent_with_overall"]),
                    })
                for sr in res["slice_rows"]:
                    all_slice_rows.append({
                        "feature": feature, "feature_group": FEATURE_GROUP[feature],
                        "target_mode": mode, "horizon": horizon,
                        **sr,
                    })
                done += 1
                if done % 200 == 0:
                    print(f"  evaluated {done}/{total_pairs} feature-target pairs", flush=True)

    ic_df = pd.DataFrame(ic_rows)
    for col in ("mean_ic", "session_t_stat", "long_bps", "short_bps", "long_minus_short_bps"):
        ic_df[col] = pd.to_numeric(ic_df[col], errors="coerce")
    ic_df["both_tails_positive"] = ic_df["both_tails_positive"].astype(bool)
    ic_df["gate_t_stat"] = np.isfinite(ic_df["session_t_stat"]) & (ic_df["session_t_stat"].abs() >= 2.0)
    ic_df["gate_fold_consistency"] = np.isfinite(ic_df["sign_consistent_fold_share"]) & (ic_df["sign_consistent_fold_share"] >= 0.75)
    ic_df["gate_both_tails"] = ic_df["both_tails_positive"]
    ic_df["gate_spread_20bps"] = np.isfinite(ic_df["long_minus_short_bps"]) & (ic_df["long_minus_short_bps"] >= 20.0)
    ic_df["passes_gate"] = (ic_df["gate_t_stat"] & ic_df["gate_fold_consistency"]
                            & ic_df["gate_both_tails"] & ic_df["gate_spread_20bps"])
    ic_df["spread_ge_35bps"] = np.isfinite(ic_df["long_minus_short_bps"]) & (ic_df["long_minus_short_bps"] >= 35.0)
    ic_df["clears_35bps"] = ic_df["passes_gate"] & ic_df["spread_ge_35bps"]
    ic_df = ic_df[IC_COLUMNS]

    fold_df = pd.DataFrame(all_fold_rows)
    slice_all_df = pd.DataFrame(all_slice_rows)
    ranked = ic_df.assign(
        _abs_t=ic_df["session_t_stat"].abs(),
        _abs_ic=ic_df["mean_ic"].abs(),
        _abs_spread=ic_df["long_minus_short_bps"].abs(),
    ).sort_values(
        ["_abs_t", "_abs_ic", "_abs_spread", "feature", "target_mode", "horizon"],
        ascending=[False, False, False, True, True, True], na_position="last",
    )
    top25 = ranked.head(25).reset_index(drop=True)
    top25["top_rank"] = np.arange(1, len(top25) + 1)
    slice_key = top25[["feature", "target_mode", "horizon", "top_rank"]]
    slice_df = slice_all_df.merge(slice_key, on=["feature", "target_mode", "horizon"], how="inner")
    slice_cols = ["top_rank", "feature", "feature_group", "target_mode", "horizon",
                  "slice_type", "slice_value", "mean_ic", "session_t_stat", "icir",
                  "long_bps", "short_bps", "long_minus_short_bps",
                  "both_tails_positive", "n_sessions", "n_timestamps"]
    slice_df = slice_df.reindex(columns=slice_cols).sort_values(["top_rank", "slice_type", "slice_value"]).reset_index(drop=True)

    top10_cols = ["feature", "feature_group", "target_mode", "horizon", "mean_ic",
                  "session_t_stat", "icir", "positive_fold_share",
                  "sign_consistent_fold_share", "min_fold_ic", "max_fold_ic",
                  "long_bps", "short_bps", "long_minus_short_bps",
                  "both_tails_positive", "passes_gate", "spread_ge_35bps", "clears_35bps"]
    top10_records = ranked.head(10)[top10_cols].to_dict(orient="records")
    qualified_df = ic_df.loc[ic_df["passes_gate"]].copy()
    qualified_df = qualified_df.sort_values(["session_t_stat"], key=lambda s: s.abs(), ascending=False)
    qualified_records = qualified_df[top10_cols].to_dict(orient="records")
    qualified_35 = int(ic_df["clears_35bps"].sum())
    qualified_doc = {
        "candidate_only": True,
        "strict_pre_cutoff_only": True,
        "cutoff": str(CUTOFF),
        "holdout_quarantined": {"start": HOLDOUT_START, "end": HOLDOUT_END},
        "base_branch": BASE_BRANCH,
        "verdict": "EDGE_FOUND" if len(qualified_records) > 0 else "NO_EDGE",
        "phase2_modeling_justified": bool(len(qualified_records) > 0),
        "total_signals_evaluated": int(len(ic_df)),
        "qualified_count": int(len(qualified_df)),
        "qualified_clearing_35bps_count": int(qualified_35),
        "gate": {
            "abs_session_t_stat_gte": 2.0,
            "sign_consistent_fold_share_gte": 0.75,
            "fold_consistency_definition": "quarterly fold mean IC (session-equal-weighted) has same sign as overall mean_ic; missing/NaN fold counts as non-consistent",
            "both_tails_positive_required": True,
            "long_minus_short_bps_gte": 20.0,
            "clears_35bps_flag": "passes_gate and long_minus_short_bps >= 35.0",
            "orientation": "direction=+1 if mean_ic>=0 else -1; top/bottom decile = max(1, ceil(0.10*n)) oriented symbols",
            "long_bps": "oriented top-decile gross bps minus same-timestamp universe mean, session-equal-weighted, pre-cost",
            "short_bps": "same-timestamp universe mean minus oriented bottom-decile gross bps (positive when short tail underperforms), pre-cost",
            "long_minus_short_bps": "long_bps + short_bps = oriented top-decile minus bottom-decile gross bps, pre-cost",
            "target_entry_exit": "entry next-bar Open at decision wall time t+1 (index-1 bar), exit Open at t+1+h or 15:10 session exit; all targets raw pre-cost gross",
        },
        "qualified_signals": qualified_records,
        "top_10_overall_by_abs_t_stat": top10_records,
        "regime_definitions": regime_meta,
        "folds_expected": fold_labels,
        "notes": [
            "Model-free evaluation only: no tree/ML model trained, no probability threshold/calibration tuned.",
            "All panel rows strictly pre-2026-05-07; 2026-05-07..2026-12-11 quarantined.",
            "Raw gross metrics before transaction costs; hard-gate spread threshold is 20 bps and 35 bps is flagged separately.",
        ],
    }
    return ic_df, fold_df, slice_df, qualified_doc

CANDIDATE_FORMULAS = {
    "orb_15m_pos": "(Close - Low_first3) / (High_first3 - Low_first3), valid bar position>=2",
    "orb_30m_pos": "(Close - Low_first6) / (High_first6 - Low_first6), valid bar position>=5",
    "orb_30m_breakout_z": "signed Close distance from first-6-bar high/low divided by 12-bar ATR, valid position>=5",
    "gap_fade_interaction": "-gap_pct * session_return (both from PR4 bar<=t features)",
    "gap_vs_atr20": "gap_pct / prior-20-session mean daily true range % (daily TR uses prior close; shifted 1 session)",
    "rvol_tod_20d": "bar Volume / trailing-20-session same-clock median Volume (prior sessions only)",
    "cum_rvol_tod_20d": "session cumulative Volume / trailing-20-session same-clock median cumulative Volume",
    "rvol_accel_3b": "3-bar Volume mean / Volume mean of preceding 3 bars - 1",
    "intraday_range_vs_tod_20d": "session range (running High-Low)/Close / trailing-20-session same-clock median",
    "atr_3b_to_12b_ratio": "3-bar ATR / 12-bar ATR (both from True Range within session)",
    "vwap_dist_atr_z": "(Close/VWAP - 1)/(Close/VWAP) / atr12b_pct = (Close-VWAP)/(VWAP*ATR12b_pct)",
    "signed_dollar_vol_3b": "3-bar sum of sign(Close-Open)*Close*Volume divided by prior 20-session ADTV in INR",
    "amihud_12b": "1e9 * 12-bar mean of |ret_1b| / (Close*Volume)",
    "nifty_lag1_beta_resid": "ret_1b - beta_20d * mkt_ret_1b (same 1-bar window; name follows research spec)",
    "nifty_lag3_beta_resid": "ret_3b - beta_20d * mkt_ret_3b (same 3-bar window; name follows research spec)",
    "sector_rel_ret_3b": "ret_3b - sector_index_ret_3b (aligned close-stamped sector Open/Close)",
    "sector_rel_ret_12b": "ret_12b - sector_index_ret_12b",
    "sector_lead_1b": "sector index 1-bar close return shifted one 5m bar within session (lagged sector lead)",
}


def _fmt(value: Any, digits: int = 4) -> str:
    if value is None:
        return "NaN"
    try:
        v = float(value)
    except Exception:
        return str(value)
    if not math.isfinite(v):
        return "NaN"
    return f"{v:.{digits}f}"


def build_report_markdown(audit: dict[str, Any], ic_df: pd.DataFrame, fold_df: pd.DataFrame,
                          slice_df: pd.DataFrame, qualified_doc: dict[str, Any],
                          run_id: str, out_dir: Path) -> str:
    f = audit.get("funnel", {})
    lines: list[str] = []
    lines.append("# Intraday Signal Discovery Report")
    lines.append("")
    lines.append(f"- Run ID: `{run_id}`")
    lines.append(f"- Base branch: `{BASE_BRANCH}` (PR #4 leak-free evaluation harness; candidate-only)")
    lines.append(f"- Strict pre-cutoff boundary: all signals/targets `< {CUTOFF_STR}` IST")
    lines.append(f"- Holdout quarantined (not inspected/evaluated/scored): `{HOLDOUT_START}`..`{HOLDOUT_END}`; post-2026-12-11 untouched")
    lines.append(f"- Model-free raw pre-cost evaluation; no tree/ML model trained, no probability threshold/calibration tuned")
    lines.append("")
    verdict = qualified_doc.get("verdict")
    qcount = qualified_doc.get("qualified_count", 0)
    lines.append("## Verdict")
    lines.append("")
    lines.append(f"**{verdict}** — `{qcount}` signal(s) passed all four hard gate conditions "
                 f"(pre-cost gross tail spread >= 20 bps; `{qualified_doc.get('qualified_clearing_35bps_count', 0)}` also clear 35 bps).")
    lines.append(f"Phase 2 modeling justified: **{'YES' if qualified_doc.get('phase2_modeling_justified') else 'NO'}**.")
    if qcount == 0:
        lines.append("")
        lines.append("No-EDGE verdict: no feature/target/horizon combination passed the pre-registered hard gate on pre-cutoff data. "
                     "Do not proceed to tree/ML modeling on this evidence.")
    lines.append("")

    lines.append("## Part 1 — Universe bottleneck and data inventory audit")
    lines.append("")
    lines.append(f"- Archive symbols in manifest: **{f.get('archive_symbols_total')}**; downloaded/processed for this audit: "
                 f"{f.get('archive_symbols_downloaded_and_processed')}.")
    naming = f.get("archive_fno_naming_audit", {})
    lines.append(f"- FNO pre-cutoff symbols (union): **{naming.get('fno_symbols_pre_cutoff_union')}**; "
                 f"archive/FNO intersection: **{f.get('archive_fno_intersection_pre_cutoff')}**.")
    lines.append(f"- Intersection by normalizer: `{naming.get('intersection_counts_by_normalizer')}`; "
                 f"by FNO file: `{naming.get('intersection_by_fno_file')}`.")
    lines.append(f"- Naming mismatch is NOT the bottleneck: {naming.get('naming_mismatch_explanation', '')}")
    lines.append(f"- `metadata_symbols={f.get('metadata_symbols')}`: {f.get('metadata_explanation')}")
    lines.append("- PR4 ADTV units check: `min_adtv_cr=25.0` -> `25 * 1e7 = 250,000,000 INR` = ₹25 crore. "
                 "ADTV is the trailing 20-session mean of session turnover `sum(Close_5m * Volume_5m)` in INR, shifted 1 session "
                 "(all 20 prior sessions required). Price filter uses prior-session close >= ₹100; zero-volume bar share <= 2%; "
                 "decisions strictly before 14:45 IST; session exit at 15:10 IST Open (15:05 fallback only if 15:10 bar is missing).")
    lines.append(f"- Raw archive pre-cutoff: {f.get('raw_archive_pre_cutoff')}")
    lines.append("")
    lines.append("### Sequential funnel (pre-cutoff, PR4 liquid_mis settings)")
    lines.append("")
    lines.append("| Stage | Rows | Symbol-sessions | Symbols |")
    lines.append("|---|---:|---:|---:|")
    for st in f.get("stages_sequential", []):
        lines.append(f"| {st.get('stage')} | {st.get('rows')} | {st.get('symbol_sessions')} | {st.get('symbols')} |")
    lines.append("")
    vr_sum = f.get("valid_exit_rows_by_session_summary", {})
    sy_sum = f.get("symbols_with_valid_exit_by_session_summary", {})
    lines.append(f"- `valid_exit_rows_by_session` (pre-cutoff): min **{_fmt(vr_sum.get('min'), 1)}**, median "
                 f"**{_fmt(vr_sum.get('median'), 1)}**, max **{_fmt(vr_sum.get('max'), 1)}**; "
                 f"symbols with valid exit per session: min **{_fmt(sy_sum.get('min'), 1)}**, median "
                 f"**{_fmt(sy_sum.get('median'), 1)}**, max **{_fmt(sy_sum.get('max'), 1)}**.")
    lines.append(f"- Missing exit/entry bars: {f.get('missing_exit_bar_drops')}.")
    lines.append(f"- Benchmark target source: `{f.get('benchmark_target_source')}`.")
    lines.append(f"- Root cause: {f.get('root_cause_summary')}")
    lines.append("")
    sec = f.get("sector_inventory", {})
    lines.append("### Data inventory")
    lines.append("")
    idx_inv = f.get("index_5m_archive_inventory", {})
    lines.append(f"- `INDEX__NIFTY_*__5minute.parquet` files listed: **{idx_inv.get('index_nifty_5m_files_count')}** "
                 f"(total 5m archive entries listed: {idx_inv.get('drive_5m_archive_files_total')}). "
                 f"{idx_inv.get('probed_schema_and_range', '')} {idx_inv.get('pre_cutoff_coverage_note', '')}")
    lines.append(f"- Sector mapping: {sec.get('symbols_mapped_to_sector_index')}/{sec.get('liquid_fno_universe_pre_cutoff_symbols')} "
                 f"liquid FNO symbols map to sector indices (static approximation; no PIT sector roster in Drive).")
    lines.append("- Raw Kaggle 5m sector CSVs inventoried (bar-start shifted +5m; 2024-01-01..2026-05-06 pre-cutoff; "
                 "all indices mapped in SECTOR_MAP have full coverage; CAPITAL MKT starts 2025-04-01 and was not used):")
    lines.append("")
    lines.append("| Sector index | Rows pre-cutoff | Sessions | First close stamp | Last close stamp | Mapped symbols |")
    lines.append("|---|---:|---:|---|---|---:|")
    for name, info in sec.get("raw_sector_csv_inventory", {}).items():
        lines.append(f"| {name} | {info.get('rows_pre_cutoff_used', '-')} | {info.get('sessions_pre_cutoff', '-')} | "
                     f"{info.get('first_close_stamp_pre_cutoff', '-')} | {info.get('last_close_stamp_pre_cutoff', '-')} | "
                     f"{info.get('mapped_symbols_count', '-')} |")
    lines.append("")
    lines.append(f"- F&O intraday snapshot inventory: **present={f.get('fno_intraday_snapshot_inventory', {}).get('present')}**. "
                 f"{f.get('fno_intraday_snapshot_inventory', {}).get('conclusion')}")
    lines.append("")

    lines.append("## Part 2 — Features, targets, metrics")
    lines.append("")
    lines.append(f"- Features: **{len(PR4_FEATURES)} PR4 features** + **{len(CANDIDATE_FEATURES)} causal candidate features** "
                 f"= **{len(ALL_FEATURES)}** total. Candidate formulas (all use bars <= t, never future bars):")
    for k, v in CANDIDATE_FORMULAS.items():
        lines.append(f"  - `{k}`: {v}")
    lines.append("- Targets: next-bar Open entry at decision wall time t+1 (PR4 index-1 bar shift), Open exit at t+1+h "
                 "(h=3,6,12,24 bars => 15m/30m/60m/120m) or 15:10 IST session exit; zero lookahead. "
                 "Modes: `raw`, `mkt_excess` (raw - NIFTY50), `cs_excess` (raw - same-timestamp liquid universe median), "
                 "`sector_excess` (raw - mapped sector index return).")
    lines.append("- Metrics: per-timestamp cross-sectional Spearman IC over >=5 finite symbols -> session-equal-weighted "
                 "`mean_ic`, session-clustered `session_t_stat`, `icir=mean/std`; oriented top/bottom deciles "
                 "`max(1, ceil(0.10*n))` vs same-timestamp universe mean (long_bps = top mean - universe mean; "
                 "short_bps = universe mean - bottom mean, positive when short underperforms; spread = long+short); "
                 "chronological non-overlapping calendar-quarter folds pre-cutoff (missing/NaN fold counts as non-consistent).")
    lines.append("- Conditional slices for top-25 signals (by |session_t_stat|): TOD half-open buckets "
                 "`09:20-10:15`, `10:15-13:00`, `13:00-14:45`; NIFTY prior-20-session realised-vol median split (low/high); "
                 "NIFTY intraday efficiency-ratio median split (mean-reverting/trend). Full details in `signal_slices_top25.csv`.")
    lines.append("")

    lines.append("## Top 10 signals overall (by |session t-stat|)")
    lines.append("")
    lines.append("| # | Feature | Group | Mode | Horizon | Mean IC | t-stat | Fold sign-consistent | Pos fold share | Min/Max fold IC | BUY bps | SELL bps | Spread bps | Both tails | Gate | >=35bps |")
    lines.append("|---:|---|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---|---|---|")
    for i, row in enumerate(qualified_doc.get("top_10_overall_by_abs_t_stat", []), 1):
        lines.append(
            f"| {i} | `{row.get('feature')}` | {row.get('feature_group')} | {row.get('target_mode')} | "
            f"{row.get('horizon')} | {_fmt(row.get('mean_ic'), 4)} | {_fmt(row.get('session_t_stat'), 2)} | "
            f"{_fmt(row.get('sign_consistent_fold_share'), 2)} | {_fmt(row.get('positive_fold_share'), 2)} | "
            f"{_fmt(row.get('min_fold_ic'), 3)} / {_fmt(row.get('max_fold_ic'), 3)} | "
            f"{_fmt(row.get('long_bps'), 2)} | {_fmt(row.get('short_bps'), 2)} | "
            f"{_fmt(row.get('long_minus_short_bps'), 2)} | {row.get('both_tails_positive')} | "
            f"{row.get('passes_gate')} | {row.get('spread_ge_35bps')} |"
        )
    lines.append("")
    lines.append("BUY bps = oriented top-decile gross bps vs universe mean; SELL bps = oriented bottom-decile gross bps vs universe mean; "
                 "both pre-cost.")
    lines.append("")
    lines.append("## Part 3 — Hard-gate qualified signals")
    lines.append("")
    lines.append("Gate: `|session_t_stat| >= 2.0` AND same-sign IC in >=75% of expected quarterly folds "
                 "(missing fold fails) AND positive gross contribution BOTH long and short tails AND pre-cost gross tail spread >=20 bps "
                 "(35 bps flagged separately).")
    lines.append("")
    if qcount:
        lines.append("| # | Feature | Mode | Horizon | Mean IC | t-stat | Fold sign-consistent | BUY bps | SELL bps | Spread bps | >=35bps |")
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|")
        for i, row in enumerate(qualified_doc.get("qualified_signals", []), 1):
            lines.append(
                f"| {i} | `{row.get('feature')}` | {row.get('target_mode')} | {row.get('horizon')} | "
                f"{_fmt(row.get('mean_ic'), 4)} | {_fmt(row.get('session_t_stat'), 2)} | "
                f"{_fmt(row.get('sign_consistent_fold_share'), 2)} | {_fmt(row.get('long_bps'), 2)} | "
                f"{_fmt(row.get('short_bps'), 2)} | {_fmt(row.get('long_minus_short_bps'), 2)} | "
                f"{row.get('spread_ge_35bps')} |"
            )
    else:
        lines.append("**0 signals qualified.** Honest verdict: **NO_EDGE** on pre-cutoff data; Phase 2 modeling is not justified by this gate.")
    lines.append("")
    lines.append(f"Artifacts: `universe_audit.json`, `signal_ic_matrix.csv` ({len(ic_df)} rows), "
                 f"`signal_fold_stability.csv` ({len(fold_df)} rows), `signal_slices_top25.csv` ({len(slice_df)} rows), "
                 f"`qualified_signals.json`, `SIGNAL_DISCOVERY_REPORT.md` in `{out_dir}`.")
    lines.append("")
    return "\n".join(lines)


def write_artifacts(out_dir: Path, audit: dict[str, Any], ic_df: pd.DataFrame,
                    fold_df: pd.DataFrame, slice_df: pd.DataFrame,
                    qualified_doc: dict[str, Any], *, run_id: str) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    write_json(out_dir / "universe_audit.json", audit)
    written.append(out_dir / "universe_audit.json")
    ic_df.to_csv(out_dir / "signal_ic_matrix.csv", index=False)
    written.append(out_dir / "signal_ic_matrix.csv")
    fold_df.to_csv(out_dir / "signal_fold_stability.csv", index=False)
    written.append(out_dir / "signal_fold_stability.csv")
    slice_df.to_csv(out_dir / "signal_slices_top25.csv", index=False)
    written.append(out_dir / "signal_slices_top25.csv")
    write_json(out_dir / "qualified_signals.json", qualified_doc)
    written.append(out_dir / "qualified_signals.json")
    report = build_report_markdown(audit, ic_df, fold_df, slice_df, qualified_doc, run_id, out_dir)
    (out_dir / "SIGNAL_DISCOVERY_REPORT.md").write_text(report, encoding="utf-8")
    written.append(out_dir / "SIGNAL_DISCOVERY_REPORT.md")
    return written


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drive-root", type=Path, required=True,
                   help="Local mirror/root containing production_data and Kaggle_5m_Equity_Source")
    p.add_argument("--output-dir", type=Path, default=None,
                   help="Directory for the six artifacts (default: <drive-root>/models/.../<run-id>)")
    p.add_argument("--run-id", default=None, help="UTC timestamp run id (default: now)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    root = args.drive_root
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = args.output_dir or (root / "models/intraday_liquid_mis/signal_discovery" / run_id)
    print(f"RUN_ID={run_id}", flush=True)
    print(f"BUILDING_PANEL root={root}", flush=True)
    panel, audit = build_panel_and_audit(root)
    print(f"PANEL rows={len(panel)} symbols={panel['symbol'].nunique() if len(panel) else 0} "
          f"sessions={pd.DatetimeIndex(panel['decision_ts']).normalize().nunique() if len(panel) else 0}", flush=True)
    ic_df, fold_df, slice_df, qualified_doc = evaluate_panel(panel, audit, root)
    written = write_artifacts(out_dir, audit, ic_df, fold_df, slice_df, qualified_doc, run_id=run_id)
    print(f"VERDICT={qualified_doc['verdict']} qualified={qualified_doc['qualified_count']} "
          f"qualified_35bps={qualified_doc['qualified_clearing_35bps_count']} "
          f"phase2_modeling_justified={qualified_doc['phase2_modeling_justified']}", flush=True)
    for p in written:
        print(f"WROTE {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
