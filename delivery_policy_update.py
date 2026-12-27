#!/usr/bin/env python3
"""OOS-gated adaptive Delivery decision-policy updater. Never changes model weights."""
from __future__ import annotations
import argparse, io, json
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from persistent_store import GoogleDriveStore
from prediction_ledger import load_records, load_validation_records
from delivery_signal_policy import DEFAULT, MIN_SAMPLES, policy_actions, resolve_policy, valid_thresholds

REMOTE_POLICY="models/all_nse_delivery_multifactor_replacement_2026/ACTIVE_SIGNAL_POLICY.json"
LOCAL_POLICY=Path("/tmp/ACTIVE_SIGNAL_POLICY.json")
MIN_TUNING_ACTIONS=20
MIN_HOLDOUT_ACTIONS=30
TARGET_HOLDOUT_PRECISION=0.80
ACTIVE_DELIVERY_MODEL_VERSIONS = {
    "2026-all-nse-delivery-multifactor-59-replacement-v1",
    "2026-all-nse-delivery-multifactor-59-candidate-v2",
    "2026-all-nse-delivery-multifactor-59-replacement-v2",
}
MIN_UNIQUE_SESSIONS=20
MIN_HOLDOUT_SESSIONS=5

def _load_existing():
    try:
        g=GoogleDriveStore(); parts=REMOTE_POLICY.split("/"); p=g.root_id
        for part in parts[:-1]:
            hit=g._find_child(p,part)
            if not hit: return None
            p=hit["id"]
        hit=g._find_child(p,parts[-1])
        if not hit: return None
        import googleapiclient.http
        buf=io.BytesIO()
        dl=googleapiclient.http.MediaIoBaseDownload(buf,g.service.files().get_media(fileId=hit["id"]))
        done=False
        while not done: _,done=dl.next_chunk()
        return json.loads(buf.getvalue().decode("utf-8"))
    except Exception:
        return None


def _write_policy(policy):
    if not valid_thresholds(policy["buy_probability_threshold"], policy["sell_probability_threshold"],
                            policy["min_expected_return"]):
        raise ValueError("Refusing to write Delivery thresholds outside serving bounds")
    LOCAL_POLICY.write_text(json.dumps(policy, indent=2, default=str), encoding="utf-8")

def _wilson_lower_bound(successes: int, trials: int, z: float = 1.96) -> float:
    """Two-sided 95% Wilson lower bound for a binomial hit rate."""
    if trials <= 0:
        return float("nan")
    p = successes / trials
    denom = 1.0 + z * z / trials
    center = p + z * z / (2.0 * trials)
    margin = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * trials)) / trials)
    return float((center - margin) / denom)

def _precision(df,buy,sell,min_ret):
    p=pd.to_numeric(df["probability_up_next_session"],errors="coerce")
    r=pd.to_numeric(df["predicted_return_next_session"],errors="coerce")
    actual=df["actual_direction_d1"].astype(str).str.upper().to_numpy()
    signal=policy_actions(p,r,buy,sell,min_ret)
    action=np.isin(signal,["BUY","SELL"])
    if not action.any(): return {"precision":np.nan,"wilson_lower_95":np.nan,"actions":0,"coverage":0.0}
    correct=((signal=="BUY")&(actual=="UP"))|((signal=="SELL")&(actual=="DOWN"))
    successes=int(correct[action].sum()); actions=int(action.sum())
    return {"precision":float(successes/actions),"wilson_lower_95":_wilson_lower_bound(successes,actions),
            "actions":actions,"coverage":float(action.mean())}

def _gate_pass(value) -> bool:
    """Parse serialized quality-gate values safely; the string 'False' is false."""
    if value is None or pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "pass", "ready"}
    try:
        return bool(int(value))
    except (TypeError, ValueError, OverflowError):
        return False


def _date_block_split(data: pd.DataFrame, train_fraction: float = 0.70):
    """Split by NSE session date so one session cannot leak across tune/holdout."""
    if data.empty or "decision_timestamp" not in data.columns:
        return None, 0, 0
    x = data.copy()
    ts = pd.to_datetime(x["decision_timestamp"], errors="coerce", utc=True)
    valid = ts.notna()
    x = x.loc[valid].copy()
    ts = ts.loc[valid]
    if x.empty:
        return None, 0, 0
    x["_session_date"] = ts.dt.tz_convert("Asia/Kolkata").dt.strftime("%Y-%m-%d")
    dates = sorted(x["_session_date"].dropna().unique().tolist())
    if len(dates) < MIN_UNIQUE_SESSIONS:
        return None, len(dates), 0
    split_idx = int(len(dates) * train_fraction)
    hold_count = len(dates) - split_idx
    if hold_count < MIN_HOLDOUT_SESSIONS:
        return None, len(dates), hold_count
    split_idx = min(max(1, split_idx), len(dates) - MIN_HOLDOUT_SESSIONS)
    tune_dates, hold_dates = set(dates[:split_idx]), set(dates[split_idx:])
    tune = x[x["_session_date"].isin(tune_dates)].drop(columns=["_session_date"])
    hold = x[x["_session_date"].isin(hold_dates)].drop(columns=["_session_date"])
    if tune.empty or hold.empty:
        return None, len(dates), len(hold_dates)
    # The assertion is deliberately explicit: all rows from a session belong
    # wholly to tuning OR holdout, never both.
    assert set(tune_dates).isdisjoint(hold_dates)
    return (tune, hold), len(dates), len(hold_dates)


def _join():
    p=pd.DataFrame(load_records()); v=pd.DataFrame(load_validation_records())
    if p.empty or v.empty or "prediction_id" not in p.columns or "prediction_id" not in v.columns: return pd.DataFrame()
    p=p[p["mode"].astype(str).str.lower().eq("delivery")].copy()
    # Fail closed: records from the old pilot/engine must not train or validate
    # policy thresholds for the active ALL-NSE 59-feature production model.
    if "model_version" not in p.columns:
        return pd.DataFrame()
    p["model_version"] = p["model_version"].astype(str)
    p = p[p["model_version"].isin(ACTIVE_DELIVERY_MODEL_VERSIONS)].copy()
    if p.empty:
        return pd.DataFrame()
    keep=["prediction_id","symbol","decision_timestamp","probability_up_next_session","predicted_return_next_session","data_readiness_score","production_data_quality_gate","production_data_quality_score","model_version","decision_engine_version"]
    p=p[[c for c in keep if c in p.columns]]
    keepv=["prediction_id","actual_direction_d1","validation_status","actual_d1_return"]
    v=v[[c for c in keepv if c in v.columns]]
    x=p.merge(v,on="prediction_id",how="inner")
    x=x[x["validation_status"].eq("VALIDATED")].copy()
    if "production_data_quality_gate" not in x.columns:
        return pd.DataFrame()
    x=x[x["production_data_quality_gate"].map(_gate_pass)].copy()
    x["decision_timestamp"]=pd.to_datetime(x["decision_timestamp"],errors="coerce",utc=True)
    return x.dropna(subset=["decision_timestamp","probability_up_next_session","predicted_return_next_session","actual_direction_d1"]).sort_values("decision_timestamp").drop_duplicates("prediction_id",keep="last")

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--min-samples",type=int,default=MIN_SAMPLES); args=ap.parse_args()
    stored = _load_existing()
    existing = resolve_policy(stored)
    if existing["samples"] >= MIN_SAMPLES:
        existing = {**stored, **existing}
    data = _join()
    if len(data) < args.min_samples:
        no_active_model = data.empty
        out={**existing,"status":"NO_ACTIVE_MODEL_DATA" if no_active_model else "INSUFFICIENT_HISTORY",
             "samples":int(len(data)),"updated_at":datetime.now(timezone.utc).isoformat(),
             "method":"date-blocked-walk-forward-policy-tuning",
             "reason":"No validated, quality-approved rows from the active ALL-NSE 59-feature Delivery model." if no_active_model else "Validated active-model history is below the minimum required for policy evaluation."}
        _write_policy(out)
        print(json.dumps(out,indent=2)); return
    split_frames, session_count, holdout_session_count = _date_block_split(data)
    if split_frames is None:
        out={**existing,"status":"INSUFFICIENT_SESSION_HISTORY","samples":int(len(data)),
             "unique_sessions":int(session_count),"holdout_sessions_available":int(holdout_session_count),
             "minimum_unique_sessions":MIN_UNIQUE_SESSIONS,"minimum_holdout_sessions":MIN_HOLDOUT_SESSIONS,
             "updated_at":datetime.now(timezone.utc).isoformat(),"method":"date-blocked-walk-forward-policy-tuning"}
        _write_policy(out)
        print(json.dumps(out,indent=2)); return
    tune, hold = split_frames
    cb=float(existing.get("buy_probability_threshold",DEFAULT["buy_probability_threshold"]))
    cs=float(existing.get("sell_probability_threshold",DEFAULT["sell_probability_threshold"]))
    cr=float(existing.get("min_expected_return",DEFAULT["min_expected_return"]))
    baseline=_precision(hold,cb,cs,cr)
    candidates=[]
    for buy in np.arange(0.60,0.861,0.02):
        for sell in np.arange(0.14,0.401,0.02):
            if not valid_thresholds(buy, sell, cr): continue
            t=_precision(tune,round(float(buy),2),round(float(sell),2),cr)
            if t["actions"]<MIN_TUNING_ACTIONS or not np.isfinite(t["precision"]): continue
            # Prefer a conservative confidence-bound estimate over raw precision.
            candidates.append((t["wilson_lower_95"],t["precision"],round(float(buy),2),round(float(sell),2),t))
    chosen={**existing,"status":"UNCHANGED","samples":int(len(data)),"method":"walk-forward-policy-tuning"}
    if candidates:
        _,_,buy,sell,tuned=max(candidates,key=lambda z:(z[0],z[1],z[4]["actions"]))
        ch=_precision(hold,buy,sell,cr)
        improve=np.isfinite(ch["precision"]) and (not np.isfinite(baseline["precision"]) or ch["precision"]>=baseline["precision"]+0.05)
        keepcov=ch["coverage"]>=max(0.02,baseline["coverage"]*0.25)
        # The final chronological holdout must itself meet the user's high-precision
        # objective. Never activate a merely better-than-baseline but weak policy.
        meets_target=np.isfinite(ch["precision"]) and ch["precision"]>=TARGET_HOLDOUT_PRECISION
        if ch["actions"]>=MIN_HOLDOUT_ACTIONS and meets_target and improve and keepcov:
            chosen.update({"status":"ADAPTIVE","buy_probability_threshold":buy,"sell_probability_threshold":sell,"min_expected_return":cr,
                "target_holdout_precision":TARGET_HOLDOUT_PRECISION,
                "selection_tuning_precision":tuned["precision"],"selection_tuning_wilson_lower_95":tuned["wilson_lower_95"],"selection_tuning_actions":tuned["actions"],
                "holdout_precision":ch["precision"],"holdout_wilson_lower_95":ch["wilson_lower_95"],"holdout_actions":ch["actions"],"holdout_coverage":ch["coverage"],
                "baseline_holdout_precision":baseline["precision"],"baseline_holdout_actions":baseline["actions"]})
        else:
            chosen.update({"status":"UNCHANGED_TARGET_NOT_MET","target_holdout_precision":TARGET_HOLDOUT_PRECISION,
                "candidate_holdout_precision":ch["precision"],"candidate_holdout_wilson_lower_95":ch["wilson_lower_95"],
                "candidate_holdout_actions":ch["actions"],"baseline_holdout_precision":baseline["precision"],
                "baseline_holdout_actions":baseline["actions"],
                "reason":"Keep current policy unless the later chronological holdout has >=80% action precision, enough actions, and a meaningful improvement."})
    chosen["updated_at"]=datetime.now(timezone.utc).isoformat()
    g=GoogleDriveStore()
    _write_policy(chosen)
    g.upload_or_update(LOCAL_POLICY,REMOTE_POLICY,mime_type="application/json")
    print(json.dumps(chosen,indent=2,default=str))
if __name__=="__main__": main()
def optimize_cost_aware_policy(
    tune: pd.DataFrame,
    hold: pd.DataFrame,
    *,
    round_trip_cost_bps: float = 30.0,
    min_expected_return: float = 0.0045,
    min_tuning_actions: int = MIN_TUNING_ACTIONS,
    min_holdout_actions: int = MIN_HOLDOUT_ACTIONS,
    ret_col: str = "actual_d1_return",
) -> dict:
    """Optimize thresholds on net-of-cost expectancy & Sharpe instead of an 80% 1d hit-rate gate."""
    cost = float(round_trip_cost_bps) / 10000.0

    def _eval_net(df: pd.DataFrame, buy: float, sell: float, min_ret: float) -> dict:
        p = pd.to_numeric(df["probability_up_next_session"], errors="coerce").to_numpy(dtype=float)
        r = pd.to_numeric(df["predicted_return_next_session"], errors="coerce").to_numpy(dtype=float)
        actual = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(dtype=float)
        sig = policy_actions(p, r, buy, sell, min_ret)
        buys = sig == "BUY"
        valid = buys & np.isfinite(actual)
        n_act = int(valid.sum())
        if n_act == 0:
            return {"actions": 0, "coverage": 0.0, "mean_net_return": np.nan, "sharpe": np.nan, "hit_rate": np.nan}
        net = actual[valid] - cost
        mean_net = float(np.mean(net))
        std_net = float(np.std(net, ddof=1)) if n_act > 1 else np.nan
        sharpe = float(mean_net / max(std_net, 1e-9) * np.sqrt(252.0)) if np.isfinite(std_net) else np.nan
        return {
            "actions": n_act,
            "coverage": float(valid.mean()),
            "mean_net_return": mean_net,
            "sharpe": sharpe,
            "hit_rate": float((net > 0.0).mean()),
        }

    candidates = []
    for buy in np.arange(0.52, 0.781, 0.02):
        for sell in np.arange(0.22, 0.461, 0.02):
            if not valid_thresholds(buy, sell, min_expected_return):
                continue
            t = _eval_net(tune, round(float(buy), 2), round(float(sell), 2), min_expected_return)
            if t["actions"] < min_tuning_actions or not np.isfinite(t["mean_net_return"]):
                continue
            score = t["sharpe"] if np.isfinite(t["sharpe"]) else t["mean_net_return"] * 100.0
            candidates.append((score, t["mean_net_return"], round(float(buy), 2), round(float(sell), 2), t))

    if not candidates:
        return {
            "status": "UNCHANGED_NO_COST_AWARE_CANDIDATE",
            "round_trip_cost_bps": float(round_trip_cost_bps),
            "min_expected_return": float(min_expected_return),
            "method": "date-blocked-cost-aware-expectancy-tuning",
        }

    _, _, best_buy, best_sell, tuned = max(candidates, key=lambda z: (z[0], z[1]))
    held = _eval_net(hold, best_buy, best_sell, min_expected_return)
    approved = (
        held["actions"] >= min_holdout_actions
        and np.isfinite(held["mean_net_return"])
        and held["mean_net_return"] > 0.0
    )
    return {
        "status": "ADAPTIVE_COST_AWARE" if approved else "UNCHANGED_NEGATIVE_NET_EXPECTANCY",
        "buy_probability_threshold": best_buy,
        "sell_probability_threshold": best_sell,
        "min_expected_return": float(min_expected_return),
        "round_trip_cost_bps": float(round_trip_cost_bps),
        "method": "date-blocked-cost-aware-expectancy-tuning",
        "tuning_metrics": tuned,
        "holdout_metrics": held,
    }
