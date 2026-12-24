"""Drop-in model API for all_nse_minute_prediction_capture.py, backed by the nightly champion.

Place this file in the repo root next to all_nse_intraday_model.py. It exposes exactly the hooks the capture
uses today: model_status(), _models(), _latest_features(), active_feature_names(), calibrate_probability(),
signal_thresholds(), plus FEATURES and _drive_download. See INTEGRATION.md for the capture changes.

Rules enforced here
  * fail closed: missing, unreadable or hash-mismatched champion => model_status() reports unavailable
  * serving mode HOLD (stale model, gate not active, live circuit breaker) => thresholds that can never fire
  * the champion's isotonic calibration is the ONLY calibration: calibrate_probability() applies it once;
    the legacy calibration overlay must be bypassed for this model
  * features come from features_5m, the same code as training; the last bar must be a CLOSED, bar-close-stamped
    5-minute candle on the 5-minute grid, otherwise ValueError (the capture then marks the row data-limited)
"""
from __future__ import annotations

import threading
import time
from typing import Any

import numpy as np
import pandas as pd

from all_nse_intraday_model import HORIZON_NAME, _drive_download, model_target_contract  # noqa: F401 (re-exported)
from probability_calibration import apply_probability_calibration
import daily_cycle as D
import pretrain_pipeline as P
from features_5m import DEFAULT_WARMUP, FEATURES_5M, FNO_COLS, make_features_5m, market_features_5m
import features_5m_v2 as F2

FEATURES = list(FEATURES_5M)
_LOCK = threading.Lock()
_POLICY_LOCK = threading.Lock()
_CFG: dict[str, Any] = {"store": None, "session_dates": lambda: [], "holidays": frozenset(), "now": None, "ledger": lambda: pd.DataFrame(columns=D.LEDGER_COLS),
                        "max_lag": 1, "recheck_seconds": 120.0}
_STATE: dict[str, Any] = {"stamp": None, "champion": None, "bundle": None, "error": "not configured", "checked": 0.0, "served_stamp": None,
                          "policy": None, "policy_checked": 0.0, "policy_stamp": None, "policy_day": None}
_NEVER = (1.01, -0.01)           # thresholds that cannot fire: BUY needs p >= 1.01, SELL needs p <= -0.01


def configure(store, session_dates=None, ledger=None, max_lag_sessions: int = 1, recheck_seconds: float = 120.0,
              holidays=(), now=None) -> None:
    """store: daily_cycle.LocalStore or DriveStore. session_dates() -> optional extra stored session dates.
    holidays: NSE holiday dates (YYYY-MM-DD) so a market holiday is not counted as a missed nightly run.
    now: optional callable returning the current IST Timestamp (tests). ledger() -> daily_cycle.read_ledger(store)."""
    _CFG.update(store=store, max_lag=max_lag_sessions, recheck_seconds=recheck_seconds,
                holidays=frozenset(str(h) for h in holidays), now=now)
    if session_dates is not None:
        _CFG["session_dates"] = session_dates
    _CFG["ledger"] = ledger if ledger is not None else (lambda: D.read_ledger(store))
    with _LOCK:
        _STATE.update(stamp=None, champion=None, bundle=None, error="not loaded", checked=0.0,
                      policy=None, policy_checked=0.0, policy_stamp=None, policy_day=None)


def _refresh(force: bool = False) -> None:
    store = _CFG["store"]
    if store is None:
        _STATE.update(champion=None, bundle=None, error="not configured")
        return
    with _LOCK:
        now = time.monotonic()
        if not force and _STATE["bundle"] is not None and now - _STATE["checked"] < _CFG["recheck_seconds"]:
            return
        _STATE["checked"] = now
        stamp = store.stamp("champion.json")
        if not force and stamp == _STATE["stamp"] and _STATE["bundle"] is not None:
            return                                           # nothing changed: keep the verified bundle in memory
        champ, bundle, err = D.load_champion_bundle(store)
        _STATE.update(stamp=stamp, champion=champ, bundle=bundle, error=err,
                      policy=None, policy_checked=0.0, policy_stamp=None, policy_day=None)


def champion_changed() -> bool:
    """True when a newer champion has been published since the capture last bound its models.
    The capture should rebind (call _ensure_model again) at the start of the next decision bar, never mid-batch."""
    _refresh()
    return _STATE["stamp"] != _STATE["served_stamp"]


def _declared(ms: dict) -> list[str]:
    """Feature contract of the bundle (v1 = 42 columns; v2 adds factors and ctx_* columns)."""
    return list(ms.get("features") or FEATURES_5M)


def _target():
    _refresh()
    if _STATE["bundle"] is None:
        raise RuntimeError(f"Champion model unavailable: {_STATE['error']}")
    return _STATE["champion"], _STATE["bundle"]["close"]


def expected_sessions(trained_through: str) -> list[str]:
    """Weekdays after `trained_through` and strictly before today (IST), minus holidays: the sessions whose data
    the model should already contain. Uses the wall clock, so a silently failed nightly job still ages the model."""
    now = _CFG["now"]() if _CFG["now"] else pd.Timestamp.now(tz="Asia/Kolkata")
    days = pd.bdate_range(pd.Timestamp(trained_through) + pd.Timedelta(days=1), now.tz_localize(None).normalize() - pd.Timedelta(days=1))
    return [d.strftime("%Y-%m-%d") for d in days if d.strftime("%Y-%m-%d") not in _CFG["holidays"]]


def serving_policy() -> dict:
    _refresh()
    with _LOCK:
        champ = _STATE["champion"]
        stamp = _STATE["stamp"]
        err = _STATE["error"]
    if champ is None:
        return D._hold_policy(err or "unavailable")
    now_ist = _CFG["now"]() if _CFG["now"] else pd.Timestamp.now(tz="Asia/Kolkata")
    today = pd.Timestamp(now_ist).date()
    recheck = float(_CFG.get("recheck_seconds") or 0.0)
    now_mono = time.monotonic()
    with _LOCK:
        cached = _STATE.get("policy")
        if (
            cached is not None
            and recheck > 0.0
            and _STATE.get("policy_stamp") == stamp
            and _STATE.get("policy_day") == today
            and (now_mono - float(_STATE.get("policy_checked") or 0.0)) < recheck
        ):
            return cached
    with _POLICY_LOCK:
        now_mono = time.monotonic()
        with _LOCK:
            champ = _STATE["champion"]
            stamp = _STATE["stamp"]
            err = _STATE["error"]
            cached = _STATE.get("policy")
            if (
                champ is not None
                and cached is not None
                and recheck > 0.0
                and _STATE.get("policy_stamp") == stamp
                and _STATE.get("policy_day") == today
                and (now_mono - float(_STATE.get("policy_checked") or 0.0)) < recheck
            ):
                return cached
        if champ is None:
            return D._hold_policy(err or "unavailable")
        dates = sorted(set(expected_sessions(champ["trained_through"])) | {str(d) for d in _CFG["session_dates"]()})
        pol = D.serving_policy(champ, dates, _CFG["ledger"](), _CFG["max_lag"])
        with _LOCK:
            _STATE.update(policy=pol, policy_checked=time.monotonic(), policy_stamp=stamp, policy_day=today)
        return pol


def serving_mode() -> str:
    return serving_policy()["horizons"]["close"]["mode"]


def active_feature_names() -> list[str]:
    try:
        return _declared(_target()[1])
    except Exception:                                        # noqa: BLE001 - before the champion is bound
        return list(FEATURES_5M)


def model_status() -> dict[str, Any]:
    _refresh()
    if _STATE["champion"] is None:
        return {"status": "MODEL_ARTIFACT_UNAVAILABLE", "error": _STATE["error"], "manifest_sha256_match": False}
    champ, ms = _target()
    pol = serving_policy()["horizons"]["close"]
    contract = model_target_contract()
    return {"status": "CHAMPION", "model_family": "hgb_logistic_ensemble", "target": contract["target"],
            "artifact_target": champ.get("target"),
            "artifact_feature_module": champ.get("feature_module"),
            "artifact_feature_count": champ.get("feature_count"),
            "artifact_features": list(ms.get("features") or []),
            "feature_set": ms.get("feature_set", "v1"), "target_mode": ms.get("target_mode", "sign"),
            "prediction_horizon": HORIZON_NAME, "model_version": f"{champ['version']}__{champ['bundle_sha256'][:12]}",
            "trained_through": champ["trained_through"], "feature_count": len(_declared(ms)), "manifest_feature_count": len(_declared(ms)),
            "features": _declared(ms), "feature_contract_match": True, "target_contract_match": True,
            "manifest_sha256_match": True, "training_symbols": ms.get("training_symbols", []),
            "probability_calibration_method": (ms.get("calibration") or {}).get("method"),
            "execution": execution_policy(),
            "tradability_passed": ((champ.get("horizons") or {}).get("close") or {}).get("tradability_passed"),
            "serving_mode": pol["mode"], "serving_reason": pol["reason"]}


class _EnsembleClassifier:
    def __init__(self, ms): self._ms = ms

    def predict_proba(self, X):
        p, _ = P.predict_raw(self._ms, X[_declared(self._ms)].astype("float32"))      # RAW: calibrate_probability() is applied once, by the capture
        return np.column_stack([1.0 - p, p])


class _EnsembleRegressor:
    def __init__(self, ms): self._ms = ms

    def predict(self, X):
        return P.predict_raw(self._ms, X[_declared(self._ms)].astype("float32"))[1]


def _models():
    champ, ms = _target()
    with _LOCK:
        _STATE["served_stamp"] = _STATE["stamp"]
    return _EnsembleClassifier(ms), _EnsembleRegressor(ms)


def predict_raw_batch(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Run one batched raw probability + expected-return inference across all rows."""
    _, ms = _target()
    return P.predict_raw(ms, X[_declared(ms)].astype("float32"))


def calibrate_probabilities(probabilities: Any) -> np.ndarray:
    """Vectorized isotonic probability calibration matching calibrate_probability."""
    arr = np.asarray(probabilities, dtype=float)
    try:
        _, ms = _target()
        return np.asarray(apply_probability_calibration(arr, ms.get("calibration")), dtype=float)
    except Exception:                                        # noqa: BLE001 - never take the capture down
        return arr


def calibrate_probability(probability: float) -> float:
    try:
        _, ms = _target()
        return float(apply_probability_calibration([probability], ms.get("calibration"))[0])
    except Exception:                                        # noqa: BLE001 - never take the capture down
        return float(probability)


def signal_thresholds() -> tuple[float, float]:
    """(buy, sell). HOLD mode returns thresholds that cannot fire. PAPER mode returns the real ones: the
    capture must label PAPER rows as not tradable (use serving_mode())."""
    try:
        pol = serving_policy()["horizons"]["close"]
        if pol["mode"] == "HOLD" or not pol.get("thresholds") or pol["thresholds"].get("buy_p") is None:
            return _NEVER
        return float(pol["thresholds"]["buy_p"]), float(pol["thresholds"]["sell_p"])
    except Exception:                                        # noqa: BLE001
        return _NEVER


def execution_policy() -> dict[str, Any]:
    """Execution filters recorded on the active champion (empty dict for legacy champions)."""
    try:
        champ, ms = _target()
    except Exception:                                        # noqa: BLE001 - fail open only for legacy metadata lookup
        return {}
    hz = ((champ or {}).get("horizons") or {}).get("close") or {}
    policy = (champ or {}).get("execution") or hz.get("execution") or ms.get("execution") or {}
    return dict(policy) if isinstance(policy, dict) else {}


def evaluate_execution_filters(
    price: float | None,
    *,
    signal: str,
    bar_volume: float | None = None,
    bar_high: float | None = None,
    bar_low: float | None = None,
) -> tuple[bool, str | None]:
    """Enforce the active champion's tradability filters at live serving time."""
    sig = str(signal or "HOLD").strip().upper()
    if sig not in {"BUY", "SELL"}:
        return True, None
    policy = execution_policy()
    if not policy:
        return True, None
    if policy.get("long_only") and sig == "SELL":
        return False, "LONG_ONLY"
    min_price = float(policy.get("min_price") or 0.0)
    if min_price > 0.0:
        if price is None or not np.isfinite(float(price)) or float(price) < min_price:
            return False, "PRICE_BELOW_MIN"
    strict_bars = bool(
        policy.get("entry_lag_bars")
        or policy.get("min_price")
        or policy.get("min_liquidity_quantile")
    )
    if strict_bars:
        if bar_volume is not None and np.isfinite(float(bar_volume)) and float(bar_volume) <= 0.0:
            return False, "ZERO_VOLUME_BAR"
        if (
            bar_high is not None
            and bar_low is not None
            and np.isfinite(float(bar_high))
            and np.isfinite(float(bar_low))
            and float(bar_high) == float(bar_low)
        ):
            return False, "FLAT_BAR"
    return True, None


def signal_min_edge() -> float | None:
    """Expected-return margin (fraction) a signal must also clear, or None for probability-only signals.
    Enforces the realistic intraday friction floor in both PAPER and LIVE modes so paper metrics match live."""
    try:
        policy = serving_policy()["horizons"]["close"]
        trained_edge = (policy.get("thresholds") or {}).get("min_edge")
        if policy["mode"] not in {"LIVE", "PAPER"}:
            return trained_edge

        from paper_trading import estimate_round_trip_friction_bps

        cost = estimate_round_trip_friction_bps("INTRADAY", 20_000.0)["break_even_return"]
        return max(cost, float(trained_edge or 0.0))
    except Exception:                                        # noqa: BLE001
        return float("inf")


def _norm(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or len(df) == 0:
        return pd.DataFrame()
    x = df.copy()
    x.columns = [str(c).strip() for c in x.columns]
    alias = {"open": "Open", "high": "High", "low": "Low", "close": "Close", "ltp": "Close", "volume": "Volume", "vol": "Volume",
             "timestamp": "Timestamp", "datetime": "Timestamp", "date": "Timestamp", "time": "Timestamp"}
    x = x.rename(columns={c: alias.get(c.lower(), c) for c in x.columns})
    if "Timestamp" in x.columns:
        x = x.set_index("Timestamp")
    idx = pd.DatetimeIndex(pd.to_datetime(x.index))
    x.index = idx.tz_localize("Asia/Kolkata") if idx.tz is None else idx.tz_convert("Asia/Kolkata")
    if "Volume" not in x.columns:
        x["Volume"] = np.nan
    return x[["Open", "High", "Low", "Close", "Volume"]].astype(float).sort_index()


def _fno_overrides(row: pd.Series, fno: dict[str, Any] | None, ctx_columns: list[str]) -> pd.Series:
    """Point-in-time daily context supplied by the capture as one dict per symbol (F&O keys, plus ctx_* keys)."""
    if not fno:
        return row
    for name, keys in (("fno_pcr", ("pcr", "fno_pcr")), ("fno_oi_change", ("oi_change", "fno_oi_change")),
                       ("fno_fut_return", ("fut_return", "fno_fut_return")), ("fno_fut_oi", ("fut_oi", "fno_fut_oi")),
                       ("fno_basis", ("basis", "fno_basis", "fno_fut_basis"))):
        v = next((fno[k] for k in keys if k in fno and fno[k] is not None), np.nan)
        row[name] = pd.to_numeric(v, errors="coerce")
    row["fno_available"] = float(any(np.isfinite(row[c]) for c in FNO_COLS))
    for c in ctx_columns:
        bare = c[4:] if c.startswith("ctx_") else c
        v = next((fno[k] for k in (c, bare) if k in fno and fno[k] is not None), np.nan)
        row[c] = pd.to_numeric(v, errors="coerce")
    return row


def _append_horizon_cols(row: pd.Series, ms: dict) -> pd.Series:
    """Populate horizon columns at the close horizon (k = minutes_to_close / 5) for horizon_model=True bundles."""
    if not ms.get("horizon_model"):
        return row
    left = np.round(float(row["minutes_to_close"]) / 5.0)
    hz = F2.horizon_columns(row.to_frame().T, np.array([left])).iloc[0]
    for k, v in hz.items():
        row[k] = v
    return row


def prepare_market_features(market_df: pd.DataFrame | None) -> pd.DataFrame | None:
    """Precompute benchmark features once per bar across all symbols."""
    if market_df is None or len(market_df) == 0:
        return None
    _, ms = _target()
    mdf = _norm(market_df)
    if mdf.empty:
        return None
    if ms.get("feature_set") == "v2":
        return F2.market_features_5m_v2(mdf)
    return market_features_5m(mdf)


def _latest_features(price_df: pd.DataFrame, market_df: pd.DataFrame | None = None, fno: dict[str, Any] | None = None,
                     decision_timestamp: Any = None, feature_names: list[str] | None = None,
                     prepared_market_features: pd.DataFrame | None = None) -> dict[str, float]:
    x = _norm(price_df)
    if x.empty:
        raise ValueError("No usable intraday OHLC data")
    ts = x.index[-1] if decision_timestamp is None else pd.Timestamp(decision_timestamp)
    ts = ts.tz_localize("Asia/Kolkata") if ts.tzinfo is None else ts.tz_convert("Asia/Kolkata")
    x = x.loc[x.index <= ts]
    _, ms = _target()
    warm = int(ms.get("feature_warmup", DEFAULT_WARMUP))
    if ms.get("feature_set") == "v2":
        ctx_cols = list(ms.get("ctx_columns") or [])
        if prepared_market_features is not None:
            mkt = prepared_market_features
        else:
            mdf = _norm(market_df) if market_df is not None and len(market_df) else None
            mkt = F2.market_features_5m_v2(mdf) if mdf is not None else None
        f = F2.make_features_5m_v2(x, mkt, None, warm, None, ctx_cols, True, include_open=False)
    else:
        ctx_cols = []
        if prepared_market_features is not None:
            mkt = prepared_market_features
        else:
            mdf = _norm(market_df) if market_df is not None and len(market_df) else None
            mkt = market_features_5m(mdf) if mdf is not None else None
        f = make_features_5m(x, mkt, None, warm)
    if ts not in f.index:
        raise ValueError("Feature row unavailable: the decision bar must be a closed 5-minute candle on the grid, with "
                         "enough contiguous history, an on-time session start, and a stamp <= 15:25")
    row = _fno_overrides(f.loc[ts].copy(), fno, ctx_cols)
    row = _append_horizon_cols(row, ms)
    names = list(feature_names) if feature_names else _declared(ms)
    return {n: float(row[n]) for n in names}


def open_features(prior_bars: pd.DataFrame, session_date: Any, open_price: float, fno: dict[str, Any] | None = None,
                  feature_names: list[str] | None = None) -> dict[str, float]:
    """Feature dict for the 09:15 slot before the first 5m bar closes. Raises RuntimeError unless v2 + include_open."""
    _, ms = _target()
    if ms.get("feature_set") != "v2" or not ms.get("include_open"):
        raise RuntimeError("Champion was not trained with 09:15 open rows (needs --feature-set v2 --include-open)")
    names = list(feature_names) if feature_names else _declared(ms)
    ctx_cols = list(ms.get("ctx_columns") or [])
    feats = F2.open_features_from_history(_norm(prior_bars), pd.Timestamp(session_date), float(open_price), fno,
                                          {c: (fno or {}).get(c, (fno or {}).get(c[4:])) for c in ctx_cols}, ctx_cols, names)
    if ms.get("horizon_model"):
        row = _append_horizon_cols(pd.Series(feats), ms)
        feats = {n: float(row.get(n, np.nan)) for n in names}
    return feats


def predict_open(prior_bars: pd.DataFrame, session_date: Any, open_price: float, fno: dict[str, Any] | None = None) -> dict[str, Any]:
    """Probability and expected return for the 09:15 slot, before any bar of the session has closed.

    Only available when the champion is a v2 bundle trained with ``--include-open``; otherwise raises RuntimeError so the
    table shows the slot as unavailable instead of inventing a value."""
    _, ms = _target()
    names = _declared(ms)
    feats = open_features(prior_bars, session_date, open_price, fno, names)
    X = pd.DataFrame([feats], columns=names).astype("float32")
    p, er = P.predict(ms, X)
    return {"probability_up": float(p[0]), "expected_return": float(er[0]), "features": feats,
            "readiness": float(X.notna().mean(axis=1).iloc[0])}


def predict_slot_curve(price_df: pd.DataFrame, market_df: pd.DataFrame | None = None, fno: dict[str, Any] | None = None,
                       decision_timestamp: Any = None, smooth: bool = True) -> pd.DataFrame:
    """Predict an independent forecast curve for every remaining 5-minute slot from a horizon-model champion."""
    import slot_curve

    _, ms = _target()
    if not ms.get("horizon_model"):
        raise RuntimeError("Champion bundle was not trained with --horizon-model")
    x = _norm(price_df)
    if x.empty:
        raise ValueError("No usable intraday OHLC data")
    ts = x.index[-1] if decision_timestamp is None else pd.Timestamp(decision_timestamp)
    ts = ts.tz_localize("Asia/Kolkata") if ts.tzinfo is None else ts.tz_convert("Asia/Kolkata")
    base_names = list(ms.get("base_features") or _declared(ms))
    base_feats = _latest_features(x, market_df=market_df, fno=fno, decision_timestamp=ts, feature_names=base_names)
    price_now = float(x.loc[x.index <= ts, "Close"].iloc[-1])
    return slot_curve.curve_from_features(ms, base_feats, price_now, smooth=smooth)
