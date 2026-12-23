"""One forecast per remaining 5-minute slot from a multi-horizon bundle (pretrain_pipeline.py --horizon-model).

Standing at a decision time with ``left`` slots to go, the bundle is asked once per k = 1..left: "what is P(price k steps from now
is above the price now) and the expected return?". The last step (k = left) is the forecast of the 15:30 close and is exactly what
the same bundle gives when asked for the close alone, so the curve and the close forecast can never disagree.

Smoothing: the model is evaluated slot by slot, so tree splits on the horizon can leave small steps between neighbours. The
standardised score z and the classifier logit are averaged over a short triangular window along k for k < left; the final step
(the close) is left untouched.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import features_5m_v2 as F2
import pretrain_pipeline as P

KERNEL = np.array([1.0, 2.0, 3.0, 2.0, 1.0])


def _smooth(v: np.ndarray, upto: int) -> np.ndarray:
    """Triangular moving average over v[:upto] with the window truncated (and renormalised) at the edges."""
    out = v.copy()
    half = len(KERNEL) // 2
    n = min(upto, len(v))
    for i in range(n):
        lo, hi = max(0, i - half), min(n, i + half + 1)
        w = KERNEL[lo - i + half: hi - i + half]
        seg = v[lo:hi]
        ok = np.isfinite(seg)
        out[i] = float(np.sum(w[ok] * seg[ok]) / np.sum(w[ok])) if ok.any() else np.nan
    return out


def first_step_forecasts(
    bundle: dict,
    origins: list[tuple[object, pd.Series | dict, float]],
    smooth: bool = True,
) -> dict[object, dict[str, float]]:
    """Batched k=1 (+5m) forecast for multiple ``(key, base_row, price_now)`` origins.

    Matches ``curve_from_features(bundle, base_row, price_now, smooth=smooth).iloc[0]``
    using one batched ``predict_components`` call across all origins.
    """
    if not bundle.get("horizon_model"):
        raise ValueError("bundle was not trained with --horizon-model")
    if not origins:
        return {}
    names = list(bundle["features"])
    scale_col = bundle.get("scale_col", "exp_move_h")
    use_smooth = smooth and ("horizon_heads" not in bundle)

    frames: list[pd.DataFrame] = []
    meta: list[tuple[object, float, int, int]] = []
    offset = 0
    for key, base_row, price_now in origins:
        if price_now is None or not np.isfinite(price_now) or float(price_now) <= 0:
            continue
        base = pd.Series(base_row)
        left = int(round(float(base["minutes_to_close"]) / 5.0))
        if left < 1:
            continue
        n_win = min(left - 1, 3) if (use_smooth and left > 2) else 1
        ks = np.arange(1, n_win + 1)
        frame = pd.DataFrame([base] * n_win).reset_index(drop=True)
        frame = pd.concat([frame, F2.horizon_columns(frame, ks)], axis=1)
        frames.append(frame)
        meta.append((key, float(price_now), offset, n_win))
        offset += n_win

    if not frames:
        return {}

    X = pd.concat(frames, ignore_index=True).reindex(columns=names).astype("float32")
    p_cls, _, z_hat = P.predict_components(bundle, X)
    scale = X[scale_col].to_numpy(float)
    lg_all = P._logit(p_cls)

    lg_first = np.empty(len(meta), dtype=float)
    z_first = np.empty(len(meta), dtype=float)
    scale_first = np.empty(len(meta), dtype=float)
    prices = np.empty(len(meta), dtype=float)
    half = len(KERNEL) // 2

    for idx, (_key, px, start, count) in enumerate(meta):
        prices[idx] = px
        scale_first[idx] = scale[start]
        if count == 1:
            lg_first[idx] = lg_all[start]
            z_first[idx] = z_hat[start]
        else:
            w = KERNEL[half : half + count]
            lg_seg = lg_all[start : start + count]
            z_seg = z_hat[start : start + count]
            ok_lg = np.isfinite(lg_seg)
            ok_z = np.isfinite(z_seg)
            lg_first[idx] = float(np.sum(w[ok_lg] * lg_seg[ok_lg]) / np.sum(w[ok_lg])) if ok_lg.any() else np.nan
            z_first[idx] = float(np.sum(w[ok_z] * z_seg[ok_z]) / np.sum(w[ok_z])) if ok_z.any() else np.nan

    p = 1.0 / (1.0 + np.exp(-lg_first))
    p = P.apply_stacker(bundle.get("stacker"), p, z_first)
    p = P.calibrate(np.clip(p, 0, 1), bundle["calibration"])
    er = z_first * scale_first
    targets = prices * (1.0 + er)

    out: dict[object, dict[str, float]] = {}
    for idx, (key, px, _start, _count) in enumerate(meta):
        out[key] = {
            "p_up": float(p[idx]),
            "exp_return": float(er[idx]),
            "target_price": float(targets[idx]),
            "z_hat": float(z_first[idx]),
            "reference_price": float(px),
        }
    return out


def curve_from_features(bundle: dict, base_row: pd.Series | dict, price_now: float, smooth: bool = True) -> pd.DataFrame:
    """Forecast for every remaining slot. ``base_row`` holds the bundle's base features at the decision time (including
    ``minutes_to_close`` and ``exp_move_to_close``). Returns k, minutes_ahead, p_up, exp_return, target_price, z_hat."""
    if not bundle.get("horizon_model"):
        raise ValueError("bundle was not trained with --horizon-model")
    base = pd.Series(base_row)
    left = int(round(float(base["minutes_to_close"]) / 5.0))
    cols = ["k", "minutes_ahead", "p_up", "exp_return", "target_price", "z_hat"]
    if left < 1 or not np.isfinite(price_now) or price_now <= 0:
        return pd.DataFrame(columns=cols)
    ks = np.arange(1, left + 1)
    frame = pd.DataFrame([base] * left).reset_index(drop=True)
    frame = pd.concat([frame, F2.horizon_columns(frame, ks)], axis=1)
    names = list(bundle["features"])
    X = frame.reindex(columns=names).astype("float32")
    p_cls, _, z_hat = P.predict_components(bundle, X)
    scale = X[bundle.get("scale_col", "exp_move_h")].to_numpy(float)
    lg = P._logit(p_cls)
    if smooth and left > 2 and "horizon_heads" not in bundle:
        lg, z_hat = _smooth(lg, left - 1), _smooth(z_hat, left - 1)
    p = 1.0 / (1.0 + np.exp(-lg))
    p = P.apply_stacker(bundle.get("stacker"), p, z_hat)
    p = P.calibrate(np.clip(p, 0, 1), bundle["calibration"])
    er = z_hat * scale
    return pd.DataFrame({"k": ks, "minutes_ahead": 5 * ks, "p_up": p, "exp_return": er,
                         "target_price": price_now * (1.0 + er), "z_hat": z_hat})
