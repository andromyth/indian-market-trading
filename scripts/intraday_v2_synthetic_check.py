#!/usr/bin/env python3
"""Mechanics check for feature set v2 + z-score head on SYNTHETIC data with known structure.

Three worlds: STRONG (momentum 1.5, gap reversal 0.8), DEFAULT (0.35 / 0.30), NULL (both zero).
Models are fit on the first 75% of sessions and scored on the sessions after a one-session embargo; AUC and rank-IC are pooled
over the holdout rows (so use 150+ sessions: with only ~30 holdout sessions the session-to-session noise swamps a 0.02 AUC lift).

Shows:    v2 recovers a planted effect that v1 only partly sees, and nothing is "found" in the NULL world.
Does not: say anything about real NSE accuracy. For that run the retrain job with --v2 on Drive data and read
          training_report.json (result.ab_baseline_v1_features_sign_target holds the v1 comparison on the same rows).
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
warnings.filterwarnings("ignore")

import features_5m_v2 as F2  # noqa: E402
import pretrain_pipeline as P  # noqa: E402
from features_5m import FEATURES_5M  # noqa: E402
from synth_intraday import make_synth  # noqa: E402


def run_world(momentum: float, gap_revert: float, seed: int, sessions: int, symbols: int) -> dict:
    bars, mkt = make_synth(n_sessions=sessions, n_symbols=symbols, seed=seed, momentum=momentum, gap_revert=gap_revert)
    ub, _ = P.unify_bars(bars, None, stamp="close")
    tbl = F2.build_training_table_5m_v2(ub, mkt, None, None, [], True, 3, 0, True)
    f2 = list(F2.FEATURES_5M_V2)
    z = P.prepare_target(tbl, f2, drop_flat=True)
    cut = int(z.sess_id.max() * 0.75)
    tr, te = z[z.sess_id < cut], z[z.sess_id > cut + 1]
    y = te.target.to_numpy()
    late = (te.minutes_to_close <= 240).to_numpy()
    out = {}
    for name, feats, zmode in (("v1 features, sign target", FEATURES_5M, False), ("v2 features, sign target", f2, False),
                               ("v2 features, z-score target", f2, True)):
        w = P.train_weights(tr.future_return.to_numpy(), tr.sess_id.to_numpy(), None, tr.minutes_to_close.to_numpy())
        m = P.fit_models(tr[feats].astype("float32"), tr.target.to_numpy(), tr.future_return.to_numpy(), w, 1,
                         zt=tr.z_target.to_numpy() if zmode else None)
        pc, er, zh = P.predict_components(m, te[feats].astype("float32"))
        score = zh if zmode else pc
        out[name] = {"AUC": round(float(roc_auc_score(y, score)), 4), "AUC_last_4h": round(float(roc_auc_score(y[late], score[late])), 4),
                     "rank_IC_of_expected_return": round(float(spearmanr(er, te.future_return)[0]), 4)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=200)
    ap.add_argument("--symbols", type=int, default=16)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    worlds = {"STRONG effect": (1.5, 0.8, 7), "DEFAULT effect": (0.35, 0.30, 5), "NULL (no effect)": (0.0, 0.0, 9)}
    res = {k: run_world(*v, a.sessions, a.symbols) for k, v in worlds.items()}
    text = json.dumps(res, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text)


if __name__ == "__main__":
    main()
