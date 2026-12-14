"""Full-session 5-minute slot table (09:15 ... 15:30) in the exact column format of the desk export.

Columns: Slot (IST), Horizon (min), Signal, P(up), Exp. return (%), Target close, Actual (Rs), Status.

Every row is one decision slot and answers: "standing at this slot, where will the 15:30 close be?"
  * Horizon is ALWAYS the exact grid value 15:30 minus the slot (375, 370 ... 0). The old export drifted to 354/339/334...
    because it was measured from the quote's observation time, not from the bar the model used.
  * 09:15            OPEN_PRIOR   model that uses only what is known before the first bar closes
  * 09:20 .. 15:25   PREDICTED    stored live row if there is one, else REPLAYED from the closed bars with the same model
  * after "now"      PROJECTED    the latest forecast carried to the slot: same Target close, expected return and P(up)
                                  shrunk by the time left (drift scales with time, noise with its square root). It is a
                                  statement about the model's current view, not a new observation.
  * 15:30            CLOSE        horizon 0, only the realised price
Signals follow the bundle's thresholds, and are forced to HOLD when the bundle did not pass its gate.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date as _date
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy.stats import norm

IST = "Asia/Kolkata"
OPEN_MIN, CLOSE_MIN = 9 * 60 + 15, 15 * 60 + 30
SLOT_TABLE_COLUMNS = ("Slot (IST)", "Horizon (min)", "Signal", "P(up)", "Exp. return (%)", "Target close", "Actual (₹)", "Status")
DASH = "—"


@dataclass
class Policy:
    buy_p: float | None = None
    sell_p: float | None = None
    min_edge: float | None = None
    active: bool = False            # False => every signal is HOLD (candidate failed its gate, or no thresholds)
    note: str = ""

    @staticmethod
    def from_bundle(bundle: dict, minutes_ahead: int | None = None) -> "Policy":
        thr = bundle.get("thresholds") or {}
        if "by_horizon" in thr:
            from pretrain_pipeline import HORIZON_HEADS

            steps = minutes_ahead / 5 if minutes_ahead is not None else 0
            bucket = next((lo for lo, hi in HORIZON_HEADS if lo <= steps <= hi), None)
            thr = thr["by_horizon"].get(bucket, {})
        gate_ok = str(bundle.get("gate")) == "PASS"
        ok = gate_ok and thr.get("buy_p") is not None and thr.get("sell_p") is not None
        return Policy(thr.get("buy_p"), thr.get("sell_p"), thr.get("min_edge"), ok,
                      "" if ok else ("GATE_FAIL" if not gate_ok else "NO_THRESHOLD"))


def signal_for(p: float, er: float, policy: Policy) -> str:
    if not policy.active or not np.isfinite(p) or not np.isfinite(er):
        return "HOLD"
    edge = policy.min_edge or 0.0
    if p >= policy.buy_p and er > edge:
        return "BUY"
    if p <= policy.sell_p and er < -edge:
        return "SELL"
    return "HOLD"


def horizon_signal(
    bundle: dict, p: float, er: float, minutes_ahead: int, *, execution_allowed: bool,
) -> dict[str, Any]:
    """Describe the forecast direction and independently verify executable edge."""
    from paper_trading import evaluate_friction_entry_filter

    calibration = bundle.get("calibration") or {}
    neutral = float(calibration.get("advisory_neutral_p", 0.5))
    advisory_p = p
    advisory = "HOLD"
    if np.isfinite(p) and np.isfinite(er):
        up_odds = p * (1 - neutral)
        down_odds = (1 - p) * neutral
        advisory_p = up_odds / (up_odds + down_odds)
        if p > neutral and er > 0:
            advisory = "BUY"
        elif p < neutral and er < 0:
            advisory = "SELL"
    policy = Policy.from_bundle(bundle, minutes_ahead)
    proposed = signal_for(p, er, policy)
    side = proposed if proposed != "HOLD" else advisory
    friction = evaluate_friction_entry_filter(er, side=side) if side != "HOLD" else None
    gate = policy.note or "PROBABILITY_THRESHOLD"
    if not execution_allowed:
        gate = "GATE_FAIL"
    elif not policy.note and friction is not None and (
        not friction["passed"] or friction["net_expected_return"] <= 0
    ):
        gate = "INSUFFICIENT_EDGE_FOR_COST"
    elif proposed != "HOLD" and friction is not None:
        gate = "PASS"
    return {
        "signal": proposed if gate == "PASS" else "HOLD",
        "advisory_signal": advisory,
        "advisory_probability_up": advisory_p,
        "execution_gate": gate,
        "net_expected_return": friction["net_expected_return"] if friction is not None else None,
    }


def grid_slots(session_day: Any) -> list[pd.Timestamp]:
    d = pd.Timestamp(session_day).normalize()
    d = d.tz_localize(IST) if d.tzinfo is None else d.tz_convert(IST)
    return [d + pd.Timedelta(minutes=m) for m in range(OPEN_MIN, CLOSE_MIN + 1, 5)]


def horizon_minutes(slot: pd.Timestamp) -> int:
    return int(CLOSE_MIN - (slot.hour * 60 + slot.minute))


def project(p_now: float, er_now: float, target: float, price_now: float, h_now: float, h_slot: float) -> tuple[float, float]:
    """Carry a forecast made with ``h_now`` minutes left to a later slot with ``h_slot`` left.

    Drift accrues linearly in time: expected price at the slot = price_now * (1 + er_now * (1 - h_slot/h_now)).
    Probability: z = Phi^-1(p) scales with sqrt(time left), so it fades to 50% at the close. Returns (p_slot, er_slot) with
    er_slot measured from the expected slot price to the SAME target close."""
    frac = max(0.0, min(1.0, h_slot / h_now)) if h_now > 0 else 0.0
    exp_price = price_now * (1.0 + er_now * (1.0 - frac))
    er_slot = target / exp_price - 1.0 if exp_price > 0 else np.nan
    p_slot = float(norm.cdf(norm.ppf(np.clip(p_now, 1e-4, 1 - 1e-4)) * np.sqrt(frac)))
    return p_slot, er_slot


@dataclass
class SlotRecord:
    slot: pd.Timestamp
    horizon: int
    signal: str = DASH
    p_up: float = np.nan          # fraction 0..1
    exp_ret: float = np.nan       # fraction
    target: float = np.nan
    actual: float = np.nan
    status: str = ""
    extra: dict = field(default_factory=dict)


def _fmt_row(r: SlotRecord) -> dict[str, Any]:
    er = 0.0 if (np.isfinite(r.exp_ret) and abs(r.exp_ret) < 5e-5) else r.exp_ret       # never print "-0.00%"
    return {
        "Slot (IST)": f"{r.slot:%H:%M} IST",
        "Horizon (min)": int(r.horizon),
        "Signal": r.signal,
        "P(up)": float(r.p_up) * 100.0 if np.isfinite(r.p_up) else np.nan,
        "Exp. return (%)": f"{er * 100.0:+.2f}%" if np.isfinite(er) else DASH,
        "Target close": f"₹{r.target:,.2f}" if np.isfinite(r.target) else DASH,
        "Actual (₹)": f"₹{r.actual:,.2f}" if np.isfinite(r.actual) else DASH,
        "Status": r.status,
    }


def to_frame(records: list[SlotRecord]) -> pd.DataFrame:
    return pd.DataFrame([_fmt_row(r) for r in records], columns=list(SLOT_TABLE_COLUMNS))


def write_csv(df: pd.DataFrame, path: str) -> None:
    """Same encoding as the desk export (UTF-8 with BOM, so the rupee sign opens correctly in Excel)."""
    df.to_csv(path, index=False, encoding="utf-8-sig")


def build_records(
    session_day: Any,
    now: pd.Timestamp,
    bar_close: pd.Series,                 # close of the bar stamped s, index = slot timestamps (IST); 09:20 ... now
    open_price: float | None,
    score_bar: Callable[[pd.Timestamp], dict | None],         # slot -> {"p": .., "er": .., "ready": ..} or None
    score_open: Callable[[], dict | None] | None = None,
    stored: dict[pd.Timestamp, dict] | None = None,           # persisted live rows: {"p","er","target","signal","status"}
    policy: Policy | None = None,
    ready_min: float = 0.70,
    curve: pd.DataFrame | None = None,        # per-slot forecasts from slot_curve (index = slot timestamp); replaces PROJECTED
    curve_origin: pd.Timestamp | None = None,
) -> list[SlotRecord]:
    policy = policy or Policy()
    stored = stored or {}
    slots = grid_slots(session_day)
    now = pd.Timestamp(now)
    now = now.tz_localize(IST) if now.tzinfo is None else now.tz_convert(IST)
    out: list[SlotRecord] = []
    last: dict | None = None            # latest forecast, carried to future slots

    for s in slots:
        h = horizon_minutes(s)
        rec = SlotRecord(slot=s, horizon=h)
        is_open, is_close = (s.hour * 60 + s.minute) == OPEN_MIN, h == 0
        actual = float(bar_close.get(s, np.nan)) if not is_open else (float(open_price) if open_price else np.nan)
        rec.actual = actual if (s <= now or np.isfinite(actual)) else np.nan

        if is_close and s <= now:
            rec.status = "CLOSE" if np.isfinite(rec.actual) else "PENDING"
            out.append(rec)
            continue

        if s > now and curve is not None and s in curve.index:
            c = curve.loc[s]
            rec.p_up, rec.exp_ret, rec.target = float(c["p_up"]), float(c["exp_return"]), float(c["target_price"])
            rec.signal = signal_for(rec.p_up, rec.exp_ret, policy)
            tag = f"FORECAST +{int(c['minutes_ahead'])}m · {curve_origin:%H:%M}" if curve_origin is not None else "FORECAST"
            rec.status = tag + (f" · {policy.note}" if policy.note else "")
            out.append(rec)
            continue

        if is_close:
            rec.status = "PENDING"
            out.append(rec)
            continue

        if s > now:
            if last is not None:
                p_s, er_s = project(last["p"], last["er"], last["target"], last["price"], last["h"], h)
                rec.p_up, rec.exp_ret, rec.target = p_s, er_s, last["target"]
                rec.signal = signal_for(p_s, er_s, policy)
                rec.status = f"PROJECTED · {last['slot']:%H:%M}"
            else:
                rec.status = "PENDING"
            out.append(rec)
            continue

        if is_open:
            res = score_open() if score_open else None
            if res and np.isfinite(res.get("p", np.nan)) and np.isfinite(actual):
                rec.p_up, rec.exp_ret = float(res["p"]), float(res["er"])
                rec.target = actual * (1.0 + rec.exp_ret)
                rec.signal = signal_for(rec.p_up, rec.exp_ret, policy)
                rec.status = "OPEN_PRIOR"
                last = {"p": rec.p_up, "er": rec.exp_ret, "target": rec.target, "price": actual, "h": h, "slot": s}
            else:
                rec.status = "NO_OPEN_MODEL"
            out.append(rec)
            continue

        row = stored.get(s)
        if row is not None and np.isfinite(row.get("p", np.nan)):
            rec.p_up, rec.exp_ret = float(row["p"]), float(row["er"])
            rec.target = float(row["target"]) if np.isfinite(row.get("target", np.nan)) else actual * (1.0 + rec.exp_ret)
            rec.signal = str(row.get("signal") or signal_for(rec.p_up, rec.exp_ret, policy))
            rec.status = str(row.get("status") or "PREDICTED")
        else:
            res = score_bar(s) if np.isfinite(actual) else None
            if res and np.isfinite(res.get("p", np.nan)):
                rec.p_up, rec.exp_ret = float(res["p"]), float(res["er"])
                rec.target = actual * (1.0 + rec.exp_ret)
                rec.signal = signal_for(rec.p_up, rec.exp_ret, policy)
                limited = res.get("ready", 1.0) < ready_min
                rec.signal = "HOLD" if limited else rec.signal
                rec.status = "REPLAYED_DATA_LIMITED" if limited else "REPLAYED"
            else:
                rec.status = "WARMING_HISTORY" if not np.isfinite(actual) or res is None else "NO_FEATURES"
        if policy.note and rec.status.startswith(("PREDICTED", "REPLAYED")):
            rec.status += f" · {policy.note}"
        if np.isfinite(rec.p_up) and np.isfinite(rec.target) and np.isfinite(actual):
            last = {"p": rec.p_up, "er": rec.exp_ret, "target": rec.target, "price": actual, "h": h, "slot": s}
        out.append(rec)
    return out


# ----------------------------------------------------------------------------------------------------------
# replay scorer: runs a trained v2 bundle over bars (what the CLI and the tests use)
# ----------------------------------------------------------------------------------------------------------
class BundleScorer:
    """Scores slots of one symbol from its bars with a bundle produced by pretrain_pipeline.py --feature-set v2.

    Works for the to-close bundle and for the multi-horizon bundle (--horizon-model). For the latter the "to the close" score of
    a decision is the k = steps-left forecast and ``curve`` gives the forecast for every later slot."""

    def __init__(self, bundle: dict, bars: pd.DataFrame, market: pd.DataFrame | None, fno_sym: pd.DataFrame | None = None,
                 ctx_sym: pd.DataFrame | None = None):
        import features_5m_v2 as F2
        import pretrain_pipeline as P
        self.F2, self.P = F2, P
        self.b = bundle
        self.horizon = bool(bundle.get("horizon_model"))
        self.names = list(bundle["features"])
        self.base_names = list(bundle.get("base_features") or self.names)
        self.ctx_cols = list(bundle.get("ctx_columns") or [])
        mkt = F2.market_features_5m_v2(market) if market is not None and len(market) else None
        self.bars = bars.sort_index()
        self.mkt, self.fno_sym, self.ctx_sym = mkt, fno_sym, ctx_sym
        self.table = F2.make_features_5m_v2(self.bars, mkt, fno_sym, int(bundle.get("feature_warmup", 0)), ctx_sym, self.ctx_cols,
                                            True, include_open=bool(bundle.get("include_open")))
        self.policy = Policy.from_bundle(bundle)

    def _X(self, ts: pd.Timestamp) -> pd.DataFrame | None:
        if ts not in self.table.index:
            return None
        row = self.table.loc[[ts]]
        if not self.horizon:
            return row[self.names].astype("float32")
        left = np.round(row["minutes_to_close"].to_numpy(float) / 5.0)
        hz = self.F2.horizon_columns(row, left)
        return pd.concat([row[self.base_names], hz], axis=1)[self.names].astype("float32")

    def _score(self, ts: pd.Timestamp) -> dict | None:
        X = self._X(ts)
        if X is None:
            return None
        p, er = self.P.predict(self.b, X)
        ready = float(self.table.loc[[ts], self.base_names].notna().mean(axis=1).iloc[0])
        return {"p": float(p[0]), "er": float(er[0]), "ready": ready}

    def score_bar(self, ts: pd.Timestamp) -> dict | None:
        return self._score(ts)

    def score_open(self, day: Any) -> dict | None:
        d = pd.Timestamp(day)
        d = d.tz_localize(IST) if d.tzinfo is None else d.tz_convert(IST)
        return self._score(d.normalize() + pd.Timedelta(minutes=OPEN_MIN))

    def curve(self, origin: pd.Timestamp, price_now: float) -> pd.DataFrame | None:
        """Forecast for every slot after ``origin`` (a decision row in the feature table); None for to-close-only bundles."""
        if not self.horizon or origin not in self.table.index:
            return None
        import slot_curve
        cv = slot_curve.curve_from_features(self.b, self.table.loc[origin, self.base_names], price_now)
        if cv.empty:
            return None
        cv.index = [origin + pd.Timedelta(minutes=int(m)) for m in cv["minutes_ahead"]]
        return cv


def replay_session(bundle: dict, bars: pd.DataFrame, market: pd.DataFrame | None, session_day: Any, now: Any = None,
                   fno_sym: pd.DataFrame | None = None, ctx_sym: pd.DataFrame | None = None,
                   stored: dict | None = None) -> pd.DataFrame:
    """Build the full-session table for one symbol and day from bars (closed bars only: nothing after ``now`` is read)."""
    day = pd.Timestamp(session_day).normalize()
    now_ts = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=IST)
    now_ts = now_ts.tz_localize(IST) if now_ts.tzinfo is None else now_ts.tz_convert(IST)
    x = bars.sort_index()
    x = x.loc[x.index <= now_ts]                      # causality: the scorer can never see a bar that has not closed
    scorer = BundleScorer(bundle, x, market.loc[market.index <= now_ts] if market is not None else None, fno_sym, ctx_sym)
    d0 = day.tz_localize(IST) if day.tzinfo is None else day.tz_convert(IST)
    today = x.loc[(x.index >= d0) & (x.index < d0 + pd.Timedelta(days=1))]
    first_open = float(today["Open"].iloc[0]) if len(today) else None
    open_px = first_open if now_ts >= d0 + pd.Timedelta(minutes=OPEN_MIN) else None
    curve, origin = None, None
    if scorer.horizon:
        bar_ts = [t for t in today.index if t <= now_ts]
        if bar_ts:
            origin, price_now = bar_ts[-1], float(today["Close"].loc[bar_ts[-1]])
        elif open_px is not None:
            origin, price_now = d0 + pd.Timedelta(minutes=OPEN_MIN), float(open_px)
        else:
            origin, price_now = None, np.nan
        if origin is not None:
            curve = scorer.curve(origin, price_now)
    recs = build_records(d0, now_ts, today["Close"].astype(float), open_px, scorer.score_bar,
                         (lambda: scorer.score_open(d0)) if bundle.get("include_open") else None, stored, scorer.policy,
                         curve=curve, curve_origin=origin)
    return to_frame(recs)
