#!/usr/bin/env python3
"""Old vs new per-slot forecasts on SYNTHETIC sessions neither model has seen.

old = intraday_slot_forecast.forecast_unpredicted_slots (per-symbol model trained on that symbol's last <=60 sessions at call time)
new = pooled multi-horizon bundle (pretrain_pipeline.py --horizon-model) frozen on earlier sessions, read through slot_curve

For each held-out (symbol, day, anchor time) and every later slot we compare the forecast return from the anchor price with what
happened, and for the close slot also P(close above the anchor price). Mechanics only: the world is synthetic.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
warnings.filterwarnings("ignore")

import features_5m_v2 as F2  # noqa: E402
import intraday_slot_forecast as OLD  # noqa: E402
import pretrain_pipeline as P  # noqa: E402
import slot_curve  # noqa: E402
from synth_intraday import make_synth  # noqa: E402

IST = "Asia/Kolkata"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=150)
    ap.add_argument("--symbols", type=int, default=8)
    ap.add_argument("--holdout", type=int, default=30)
    ap.add_argument("--day-step", type=int, default=3)
    ap.add_argument("--momentum", type=float, default=0.35)
    ap.add_argument("--gap-revert", type=float, default=0.30)
    ap.add_argument("--out", default="")
    ap.add_argument("--work", default="/tmp/slot_ab", help="checkpoint directory (the run is resumable)")
    ap.add_argument("--stage", choices=["all", "train", "score", "report", "rescore"], default="all")
    ap.add_argument("--budget", type=float, default=1e9, help="seconds of scoring per invocation before saving and exiting")
    a = ap.parse_args()
    import time
    import joblib
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    bars, mkt = make_synth(n_sessions=a.sessions, n_symbols=a.symbols, seed=5, momentum=a.momentum, gap_revert=a.gap_revert)
    ub, _ = P.unify_bars(bars, None, stamp="close")
    feats = [*F2.FEATURES_5M_V2, *F2.HORIZON_FEATURES]
    bundle_path = work / "bundle.joblib"
    if a.stage in ("all", "train") or not bundle_path.exists():
        tbl = F2.build_horizon_table_5m_v2(ub, mkt, None, None, [], True, 3, 0, True, 3, 400_000)
        z = P.prepare_target(tbl, feats, drop_flat=True, label_col="fr_slot", scale_col="exp_move_h", extra_cols=("horizon_min", "minutes_to_close"))
        args = argparse.Namespace(holdout_sessions=a.holdout, min_train_sessions=60, n_splits=2, half_life=None, max_train_rows=400_000,
                                  cost=0.0011, min_trades_cv=100, min_trade_sessions_cv=5, min_trades_holdout=50, min_trade_sessions_holdout=5,
                                  use_edge=True, warmup_bars=0, include_open=True, drop_flat=True, target_mode="zscore",
                                  scale_col="exp_move_h", weight_col="horizon_min")
        res, bundle = P.run_target(z, feats, args, evaluate_only=True)
        cv_last = int(z["sess_id"].max()) + 1 - a.holdout          # first holdout session index; the model never saw it
        sessions = sorted(set(z["session"]))
        joblib.dump({"bundle": bundle, "test_days": sessions[cv_last::a.day_step], "trained_sessions": cv_last - 1}, bundle_path)
        print(f"frozen model trained on {cv_last - 1} sessions (holdout auc {res['holdout_auc']['mean']:.4f}); saved {bundle_path}", flush=True)
        if a.stage == "train":
            return
    saved = joblib.load(bundle_path)
    bundle, test_days = saved["bundle"], saved["test_days"]
    cache = work / "scores.jsonl"
    if a.stage == "rescore":
        # keep the old forecaster's cached outputs, recompute the new model's forecasts with the current bundle
        mk_r = F2.market_features_5m_v2(mkt)
        tables = {}
        for sym, g in ub.groupby("symbol"):
            xs = g.set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
            tables[sym] = (xs, F2.make_features_5m_v2(xs, mk_r, None, 0, None, [], True, include_open=True))
        recs = [json.loads(line) for line in cache.read_text().splitlines()]
        for r in recs:
            xs, tb = tables[r["sym"]]
            hh, mm = (int(v) for v in r["anchor"].split(":"))
            d0 = pd.Timestamp(r["day"]).tz_localize(IST)
            anchor = d0 + pd.Timedelta(hours=hh, minutes=mm)
            p0 = float(xs.loc[anchor, "Close"])
            new = slot_curve.curve_from_features(bundle, tb.loc[anchor, bundle["base_features"]], p0)
            for row in r["rows"]:
                nr = new[new["minutes_ahead"] == row["ahead"]]
                row["new"] = float(nr["exp_return"].iloc[0])
                if r["close"] and row["ahead"] == int(new["minutes_ahead"].max()):
                    r["close"]["new_p"] = float(nr["p_up"].iloc[0])
        cache.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        print(f"rescored {len(recs)} anchors with the current bundle", flush=True)
        a.stage = "report"
    done = set()
    if cache.exists():
        for line in cache.read_text().splitlines():
            r = json.loads(line)
            done.add((r["sym"], r["day"], r["anchor"]))
    print(f"scoring {len(test_days)} unseen days x {a.symbols} symbols x 2 anchors ({len(done)} already done)", flush=True)

    mk2 = F2.market_features_5m_v2(mkt)
    mk2 = F2.market_features_5m_v2(mkt)
    out_f = cache.open("a")
    stop = False
    for sym, g in ub.groupby("symbol"):
        if stop or a.stage == "report":
            break
        x = g.set_index("Timestamp")[["Open", "High", "Low", "Close", "Volume"]].sort_index()
        table = F2.make_features_5m_v2(x, mk2, None, 0, None, [], True, include_open=True)
        for day in test_days:
            d0 = day.tz_convert(IST) if day.tzinfo else day.tz_localize(IST)
            for hh, mm in ((10, 30), (12, 30)):
                key = (sym, str(d0.date()), f"{hh}:{mm}")
                if key in done:
                    continue
                if time.time() - t_start > a.budget:
                    stop = True
                    break
                anchor = d0 + pd.Timedelta(hours=hh, minutes=mm)
                if anchor not in x.index or anchor not in table.index:
                    continue
                p0 = float(x.loc[anchor, "Close"])
                new = slot_curve.curve_from_features(bundle, table.loc[anchor, bundle["base_features"]], p0)
                slots = []
                for ts in pd.date_range(d0 + pd.Timedelta(minutes=555), d0 + pd.Timedelta(minutes=930), freq="5min"):
                    item = {"slot_ist": ts.isoformat()}
                    if ts <= anchor:
                        sub = x[x.index <= ts]
                        item["actual_price"] = float(x.loc[ts, "Close"]) if ts in x.index else float(sub.iloc[-1]["Close"])
                        if ts == anchor:
                            item["prediction"] = {"stored": True}
                    slots.append(item)
                hist = x[x.index <= anchor].rename_axis("Datetime")
                out = OLD.forecast_unpredicted_slots(hist, slots, market_df=mkt)
                rec = {"sym": key[0], "day": key[1], "anchor": key[2], "status": out.get("status"), "rows": [], "close": None}
                if out.get("status") == "OK":
                    for item in [s_ for s_ in slots if s_.get("forecast_prediction")]:
                        ts = pd.Timestamp(item["slot_ist"])
                        if ts not in x.index:
                            continue
                        fp = item["forecast_prediction"]
                        is_close = fp["horizon_minutes"] == 0
                        old_ret = (fp["predicted_price"] if is_close else fp["projected_slot_price"]) / p0 - 1.0
                        ahead = int((ts - anchor).total_seconds() // 60)
                        nr = new[new["minutes_ahead"] == ahead]
                        if nr.empty:
                            continue
                        real = float(x.loc[ts, "Close"]) / p0 - 1.0
                        rec["rows"].append({"ahead": ahead, "real": real, "old": old_ret, "new": float(nr["exp_return"].iloc[0])})
                        if is_close:
                            rec["close"] = {"y": int(real > 0), "old_p": fp["probability_up"], "new_p": float(nr["p_up"].iloc[0]), "real": real}
                out_f.write(json.dumps(rec) + "\n")
                out_f.flush()
                done.add(key)
    out_f.close()
    total = len(test_days) * a.symbols * 2
    print(f"{len(done)} of about {total} anchor evaluations done", flush=True)
    if len(done) < total * 0.9 and a.stage != "report":
        print("not finished: run again to continue", flush=True)
        return
    rows, close_rows = [], []
    for line in cache.read_text().splitlines():
        r = json.loads(line)
        rows += r["rows"]
        if r["close"]:
            close_rows.append(r["close"])
    df, cl = pd.DataFrame(rows), pd.DataFrame(close_rows)

    def block(m: pd.DataFrame) -> dict:
        if len(m) < 50:
            return {"rows": int(len(m))}
        out = {"rows": int(len(m))}
        for name in ("old", "new"):
            nz = (m[name].abs() > 1e-9) & (m["real"] != 0)          # a forecast of "no change" makes no directional call
            out[name] = {"rank_IC": round(float(spearmanr(m[name], m["real"])[0]), 4) if m[name].nunique() > 1 else None,
                         "direction_hit": round(float((np.sign(m[name]) == np.sign(m["real"]))[nz].mean()), 4) if nz.any() else None,
                         "directional_calls_share": round(float(nz.mean()), 3),
                         "R2_vs_zero_forecast": round(float(1 - ((m["real"] - m[name]) ** 2).sum() / (m["real"] ** 2).sum()), 4)}
        return out

    summary = {"all_slots": block(df)}
    for name, lo, hi in (("5_to_30m", 0, 30), ("35_to_120m", 30, 120), ("over_120m", 120, 1e9)):
        summary[name] = block(df[(df["ahead"] > lo) & (df["ahead"] <= hi)])
    if len(cl) > 50 and cl["y"].nunique() == 2:
        summary["close_slot_P_up"] = {"rows": int(len(cl)), "up_rate": round(float(cl["y"].mean()), 4)}
        for name in ("old", "new"):
            p = cl[f"{name}_p"].to_numpy()
            summary["close_slot_P_up"][name] = {"AUC": round(float(roc_auc_score(cl["y"], p)), 4), "Brier": round(float(brier_score_loss(cl["y"], p)), 4),
                                                "mean_P": round(float(p.mean()), 4), "P_range": [round(float(p.min()), 3), round(float(p.max()), 3)]}
    text = json.dumps(summary, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
