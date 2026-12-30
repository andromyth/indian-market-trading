"""V3.1-I Guard. One close-only decision for all three delivery horizons."""
from collections import Counter
import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).with_name("swing_i")
VERSION = "v3.1-I-Guard"
FIRST_SIGNAL = "2026-12-28"
STATE = "SWING_V3_1_I_STATE.json"
G_REGISTRY = "SWING_V3_1_G_REGISTRY.json"
FEATURES = ["above20", "breadth_change5", "median_return5", "daily_range5", "sharp_falls5"]
COLUMNS = ["i_rank", "i_sector", "i_weight_pct", "i_component", "i_breadth_pct", "i_reason"]


def choose(x, completed, previous):
    """Guard changes today's basket without changing the learned switching state."""
    if not np.isfinite(x).all():
        raise ValueError("Incomplete V3.1-I market indicators")
    edge, choice, reason = None, "G", "warmup"
    if len(completed) >= 30:
        train = np.array([row["x"] for row in completed])
        target = np.array([row["target"] for row in completed])
        mu, sd = train.mean(axis=0), train.std(axis=0).clip(1e-5)
        z = ((train - mu) / sd).clip(-3, 3)
        beta = np.linalg.solve(z.T @ z + 50 * np.eye(5), z.T @ (target - target.mean()))
        edge = float(target.mean() + ((np.array(x) - mu) / sd).clip(-3, 3) @ beta)
        if not np.isfinite(edge):
            raise ValueError("Invalid V3.1-I training data")
        choice, reason = previous, "keep prior choice"
        if edge > .10:
            choice, reason = "H", "favor H"
        elif edge < -.10:
            choice, reason = "G", "favor G"
    guard = x[0] < 40
    return dict(component="G" if guard else choice, choice=choice, breadth_pct=x[0],
                reason="breadth below 40%" if guard else reason, edge_pp=edge,
                completed=len(completed), last_exit=max((r["exit"] for r in completed), default=None))


def _settle(row, op, low):
    """Only pair fully observed, adjusted open-to-open paths. Never impute an exit."""
    entry = pd.Timestamp(row["entry"])
    if entry not in op.index or not row.get("baskets"):
        return
    i = op.index.get_loc(entry)
    if i + 10 >= len(op):
        return
    scores = {}
    for name, basket in row["baskets"].items():
        prices = op.iloc[i:i+11].reindex(columns=basket).to_numpy()
        lows = low.iloc[i:i+10].reindex(columns=basket).to_numpy()
        if not ((np.isfinite(prices) & (prices > 0)).all() and (np.isfinite(lows) & (lows > 0)).all()):
            return
        scores[name] = []
        for h in (5, 7, 10):
            net = (prices[h] / prices[0] - 1 - .003) @ list(basket.values())
            dips = 100 * (lows[:h].min(axis=0) <= .95 * prices[0]).mean()
            scores[name].append(net - .02 * dips)
    row.update(target=float(np.mean(scores["H"]) - np.mean(scores["G"])),
               exit=op.index[i+10].date().isoformat())


def _history(state, day, op, low):
    seed = pd.read_csv(DATA / "calibration.csv").set_index("decision")
    replay = pd.read_csv(DATA / "replay.csv", keep_default_na=False)
    rows = {}
    for dt, r in seed.loc[seed.index < day].iterrows():
        rows[dt] = dict(x=r[FEATURES].astype(float).tolist(), choice=r.choice)
        if pd.notna(r.exit) and r.exit <= day:
            rows[dt].update(target=float(r.target), exit=r.exit)
    for (dt, model), g in replay.groupby(["decision", "model"]):
        if dt in rows:
            rows[dt]["entry"] = g.entry.iloc[0]
            rows[dt].setdefault("baskets", {})[model] = dict(zip(g.symbol, g.weight_pct))
    # Drive overrides bootstrap rows. A rerun must never train on itself.
    rows.update({k: v for k, v in state.items() if k < day})
    # Store completed labels once so a later 60-session window cannot lose them.
    for dt, row in rows.items():
        if "exit" not in row and "entry" in row:
            _settle(row, op, low)
            if "exit" in row:
                state[dt] = row
    completed = [r for dt, r in sorted(rows.items()) if dt < r.get("exit", "") <= day]
    return completed, rows[max(rows)] if rows else {}


def initial_g():
    return json.loads((DATA / "g_model.json").read_text())


def serving_g(day, download):
    """Only a validated release may replace the bundled model."""
    fallback = initial_g()
    try:
        registry = download()
    except FileNotFoundError:
        return fallback
    except Exception as exc:
        print(f"::warning::G registry unavailable ({type(exc).__name__}), using bundled G")
        return fallback
    for key in ("active", "previous"):
        try:
            release = registry.get(key)
            if not release or release["effective"] > day:
                continue
            model = release["model"]
            if (model["features"] != fallback["features"] or len(model["trees"]) != 70
                    or not model["last_exit"] < model["first_signal"] <= day):
                raise ValueError("G release contract mismatch")
            return model
        except (AttributeError, KeyError, TypeError, ValueError):
            print(f"::warning::Invalid {key} G release, falling back")
    return fallback


def g_matrix(features, columns, rows):
    X = np.stack([features[k].iloc[rows].to_numpy(dtype="f") for k in columns], axis=-1)
    X[~np.isfinite(X)] = np.nan
    return X


def predict_matrix(model, X):
    """Use float64 thresholds with float32 inputs, as in the fitted estimator."""
    X = X.astype(float, copy=False)
    result = np.full(len(X), model["bias"])

    def visit(index, rows):
        node = tree[index]
        if isinstance(node, float):
            result[rows] += node
            return
        col, split, missing_left, left, right = node
        values = X[rows, col]
        mask = np.where(np.isnan(values), bool(missing_left), values <= split)
        visit(left, rows[mask])
        visit(right, rows[~mask])

    for tree in model["trees"]:
        visit(0, np.arange(len(X)))
    if not np.isfinite(result).all():
        raise ValueError("Invalid G scores")
    return result


def _predict_g(features, day, model=None):
    model = model or initial_g()
    if day < model["first_signal"] or day <= model["last_exit"]:
        raise ValueError("V3.1-I G model unavailable at this signal date")
    X = g_matrix(features, model["features"], -1)
    return pd.Series(predict_matrix(model, X), index=features["adv"].columns)


def _g_features(c, o, high, low, cl, a, dv, turn, r):
    def mean(v, n):
        return v.rolling(n, min_periods=int(n * .8)).mean()

    tr = 100 * (high - low) / c
    down = r.clip(upper=0).pow(2).rolling(20, min_periods=10).mean().pow(.5)
    loc = (c - low) / (high - low)
    x = dict(adv=np.log(a.where(a > 0)), price=np.log(cl.where(cl > 0)), delivery=dv,
             delta=dv-mean(dv, 20), del5=mean(dv, 5)-mean(dv, 20),
             rel_delivery=mean(turn*dv, 5)/mean(turn*dv, 20), flow=mean(np.sign(r)*dv, 5),
             vol=turn/a, vol5=mean(turn, 5)/a, dn20=down, up20=mean(r.clip(lower=0)**2, 20)**.5,
             sd5=mean(r**2, 5)**.5, worst10=r.rolling(10).min(), peak10=r.rolling(10).max(),
             range=tr, range20=mean(tr, 20), range5=mean(tr, 5)/mean(tr, 20),
             high20=c/high.shift().rolling(20).max()-1, high50=c/high.rolling(50).max()-1,
             loc=loc, loc5=mean(loc, 5), body=c/o-1, body5=mean(c/o-1, 5),
             overnight20=mean(o/c.shift()-1, 20))
    for n in (1, 3, 5, 10, 20, 40):
        y = 100 * (c / c.shift(n) - 1)
        x[f"r{n}"] = y
        x[f"rel{n}"] = y.sub(y.median(axis=1), axis=0)
    return x, mean(tr, 5).iloc[-1]


def _grids(panel):
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel.date).dt.tz_localize(None).dt.normalize()
    panel["symbol"] = panel.symbol.str.strip().str.upper()
    panel = panel.set_index(["date", "symbol"]).sort_index()

    def grid(key):
        return pd.to_numeric(panel[key], errors="coerce").unstack()

    cl = grid("close")
    c, o, low = [grid("adj_"+k if "adj_"+k in panel else k) for k in ("close", "open", "low")]
    high = grid("high") * c / cl
    turn = cl * grid("volume")
    a = turn.rolling(20, min_periods=5).mean()
    for key in ("adv_20d_inr", "adv20_inr"):
        if key in panel:
            a = grid(key)
            break
    r = 100 * (c / c.shift() - 1)
    return c, o, high, low, cl, a, grid("delivery_pct"), turn, r


def prepare(panel, scored, day, state, g_model=None):
    """Compute both components once, before opening prices or any gap exclusions."""
    c, o, high, low, cl, a, delivery, turn, r = _grids(panel)
    if len(cl) < 50 or cl.index[-1].date().isoformat() != day:
        raise ValueError("V3.1-I needs at least 50 sessions ending at the signal close")
    mask = a.shift().ge(5e6) & cl.shift().ge(20) & c.gt(0) & c.shift().gt(0)
    ma = c.rolling(20).mean()
    above = (c > ma).where(ma.notna())
    breadth = above.where(mask).mean(axis=1) * 100
    x = [breadth.iloc[-1], breadth.diff(5).iloc[-1],
         ((c / c.shift(5) - 1) * 100).where(mask).iloc[-1].median(),
         ((high-low)/o*100).where(mask).median(axis=1).rolling(5).mean().iloc[-1],
         (r <= -3).where(mask & r.notna()).mean(axis=1).rolling(5).mean().iloc[-1] * 100]
    x = list(map(float, x))
    completed, prior = _history(state, day, o, low)
    decision = choose(x, completed, prior.get("choice", "G"))
    last = prior.get("baskets", {})
    df = scored.set_index("symbol")
    valid = df.is_tradable_swing.eq(True) & df.delivery_pct.notna() & df.adv20_inr.notna()
    sectors = pd.read_csv(DATA / "sectors.csv", keep_default_na=False, index_col="symbol").sector
    sector = sectors.reindex(df.index).fillna("Unknown")
    ret = (c / c.shift(20) - 1).iloc[-1]
    group = pd.DataFrame(dict(sector=sector, ret=ret, width=above.iloc[-1].astype(float)))
    stats = group.loc[valid[valid].index].dropna(subset=["ret"]).groupby("sector").agg(
        ret=("ret", "median"), width=("width", "mean"), n=("ret", "count"))
    strength = stats.loc[stats.n >= 10, ["ret", "width"]].rank(pct=True).mean(axis=1)
    bias = sector.map(strength - strength.mean()).fillna(0)

    features, range5 = _g_features(c, o, high, low, cl, a, delivery, turn, r)
    g_model = g_model or initial_g()
    try:
        learned = _predict_g(features, day, g_model)
    except (KeyError, TypeError, ValueError, IndexError, RecursionError):
        print("::warning::G inference failed, retrying with bundled model")
        g_model = initial_g()
        learned = _predict_g(features, day, g_model)
    decision["g_training_exit"] = g_model["last_exit"]
    g = g_adjustment(learned, features["dn20"].iloc[-1], range5, df.adv20_inr, valid, last.get("G", {}))
    h = .025 * df.index.isin(last.get("H", {}))
    return dict(decision=decision, x=x, sector=sector, bias=bias, trail=r.tail(40),
                g=g, h=pd.Series(h, index=df.index))


def g_adjustment(learned, downside, range5, adv, valid, prior):
    def pct(v):
        return v.reindex(valid.index).where(valid).rank(pct=True).fillna(.5) - .5

    return (.075 * pct(learned) - .04 * pct(downside) - .025 * pct(range5)
            + .04 * pct(adv) + .03 * valid.index.isin(prior))


def g_top20(score, adjustment, sector):
    g = (score + adjustment.reindex(score.index)).sort_index().sort_values(ascending=False, kind="stable")
    return g[g.groupby(sector).cumcount() < 4].index[:20]


def _weights(sector, bias):
    if sector.empty:
        return {}
    limits = np.minimum(8., 15. / sector.map(sector.value_counts()).to_numpy())
    w = 1 + bias.loc[sector.index].to_numpy()
    free = np.ones(len(w), dtype=bool)
    while free.any():
        w[free] *= (100 - w[~free].sum()) / w[free].sum()
        hit = free & (w > limits)
        if not hit.any():
            break
        w[hit] = limits[hit]
        free[hit] = False
    return dict(zip(sector.index, w.tolist()))


def baskets(ranked, ctx):
    """Input has already passed the publisher's eligibility checks in blend order."""
    eligible = ranked.loc[ranked.eligible_rank.notna()].set_index("symbol")
    score = eligible.blend_score
    sector = ctx["sector"]
    g = g_top20(score, ctx["g"], sector)
    names = score.index[:200]
    h = (score.loc[names] + ctx["h"].loc[names]).to_numpy(copy=True)
    trail = ctx["trail"].reindex(columns=names).to_numpy()
    h -= .02 * (np.isfinite(trail).sum(axis=0) < 30)
    z = np.nan_to_num(trail.clip(-8, 0), nan=0)
    z -= z.mean(axis=0)
    z /= np.maximum(np.linalg.norm(z, axis=0), 1e-5)
    corr = np.maximum(0, z.T @ z)
    groups = sector.loc[names].to_numpy()
    count, picks, penalty = Counter(), [], np.zeros(len(names))
    for n in range(min(20, len(names))):
        j = np.argmax(h - .10 * penalty / max(n, 1))
        if not np.isfinite(h[j]):
            break
        picks.append(names[j])
        h[j] = -np.inf
        penalty += corr[j]
        count[groups[j]] += 1
        if count[groups[j]] == 4:
            h[groups == groups[j]] = -np.inf
    return {"G": dict.fromkeys(g, 5.), "H": _weights(sector.loc[picks], ctx["bias"])}


def quote_pool(candidates, ctx):
    g = candidates.set_index("symbol").blend_score
    defensive = (g + ctx["g"].loc[g.index]).sort_index().nlargest(60)
    diverse = baskets(candidates, ctx)["H"]
    return list(dict.fromkeys([*g.index[:60], *defensive.index, *diverse]))


def publish_order(ranked, ctx, pair):
    choice = ctx["decision"]
    weights = pair[choice["component"]]
    out = ranked.copy()
    out["i_rank"] = out.symbol.map({s: i+1 for i, s in enumerate(weights)}).astype("Int64")
    out["i_sector"] = out.symbol.map(ctx["sector"])
    out["i_weight_pct"] = out.symbol.map(weights)
    out["i_component"] = choice["component"]
    out["i_breadth_pct"] = choice["breadth_pct"]
    out["i_reason"] = choice["reason"]
    return restore_order(out)


def restore_order(ranked):
    """Keep published ranks after rechecking guards. Reserves cannot bypass the sector cap."""
    out = ranked.sort_values(["i_rank", "eligible_rank"], na_position="last").reset_index(drop=True)
    selected = out.i_rank.notna()
    if (out.loc[selected, "eligible_rank"].isna().any()
            or out.i_rank.dropna().tolist() != list(range(1, selected.sum()+1))):
        raise ValueError("Inconsistent V3.1-I publication")
    reserve = out.eligible_rank.notna() & ~selected
    out["eligible_rank"] = out.i_rank.where(selected, (20 + reserve.cumsum()).where(reserve)).astype("Int64")
    return out
