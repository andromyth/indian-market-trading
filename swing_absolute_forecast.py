"""Absolute NSE swing estimates from completed, comparable open-to-open outcomes.

The XGBoost ranking predicts *relative* returns. This independent historical
simulation never interprets its scores or beat-median probabilities as profits.
"""
from datetime import date, timedelta
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.neighbors import KDTree

from delivery_swing_engine import MIN_ADV20_INR_DEFAULT, MIN_PRICE_INR_DEFAULT
from nse_corporate_actions_layer import MANUAL_CA_OVERRIDES

HORIZONS = (5, 10, 7)  # Preserve the existing 5D/10D CSV column order; append 7D.
FEATURES = ["log_vol", "log_turnover", "momentum_5", "momentum_20"]
NEIGHBORS = 1000
MIN_DATES = 100
HISTORY_DAYS = 3 * 365
MODEL_VERSION = "swing-analogs-2"
DEFAULT_TRADE_INR = 10_000.0


def historical_windows(master: Path, actions: pd.DataFrame, as_of: date,
                       *, history_days: int = HISTORY_DAYS) -> pd.DataFrame:
    """Build causal origin features. Never bridge suspensions, ISIN or capital changes."""
    if actions.empty:
        raise ValueError("Missing corporate action history")
    start = as_of - timedelta(days=history_days)
    events = pd.concat([actions, pd.DataFrame(MANUAL_CA_OVERRIDES)], ignore_index=True)
    events["date"] = pd.to_datetime(events["ex_date"]).dt.normalize()
    # Exclude affected windows, including unparsed ratios. Cash dividends
    # remain part of the quoted price path, without adding dividend income.
    changed = events["subject"].str.contains(
        r"bonus|spli?t|sub[- ]?division|consolidation|rights?|merger|spin[- ]?off|scheme of arrangement",
        case=False, na=False,
    )
    events = events.loc[changed, ["symbol", "date"]].drop_duplicates()
    # Compute outcomes before filtering origin liquidity. A later thin or
    # locked bar must not silently extend the holding period.
    with duckdb.connect(config={"threads": 3}) as con:
        con.register("events", events)
        return con.execute("""
            WITH raw AS (
                SELECT symbol, isin, CAST(date AS DATE) AS date, open, low, high, close, volume,
                       dense_rank() OVER (ORDER BY date) AS sid,
                       count(*) OVER (PARTITION BY symbol, date) AS copies
                FROM read_parquet(?)
                WHERE date BETWEEN ? AND ? AND isin LIKE 'INE____01%'
                  AND series IN ('EQ','BE','BZ','SM','ST','SZ')
            ), bars AS (
                SELECT r.*, e.symbol IS NOT NULL AS changed,
                       ln(close / lag(close) OVER w) AS ret
                FROM raw r LEFT JOIN events e USING(symbol, date)
                WHERE copies=1 AND least(open, low, high, close, volume)>0
                  AND isfinite(open) AND isfinite(close) AND isfinite(low) AND isfinite(high) AND isfinite(volume)
                WINDOW w AS (PARTITION BY r.symbol, isin ORDER BY sid)
            ), panel AS (
                SELECT symbol, date, high, low, close, sid,
                       sid - lag(sid,20) OVER w AS lookback,
                       stddev_samp(ret) OVER w20 AS vol,
                       avg(close * volume) OVER w20 AS adv,
                       bool_or(changed) OVER w20 AS broken,
                       ln(close / lag(close,5) OVER w) AS r5,
                       ln(close / lag(close,20) OVER w) AS r20,
                       lead(open,1) OVER w AS entry_price,
                       lead(date,6) OVER w AS end_5, lead(date,11) OVER w AS end_10,
                       lead(date,8) OVER w AS end_7,
                       IF(lead(sid,6) OVER w = sid+6 AND NOT bool_or(changed) OVER f5,
                          lead(open,6) OVER w, NULL) AS exit_5,
                       IF(lead(sid,11) OVER w = sid+11 AND NOT bool_or(changed) OVER f10,
                          lead(open,11) OVER w, NULL) AS exit_10,
                       IF(lead(sid,8) OVER w = sid+8 AND NOT bool_or(changed) OVER f7,
                          lead(open,8) OVER w, NULL) AS exit_7
                FROM bars
                WINDOW w AS (PARTITION BY symbol, isin ORDER BY sid),
                       w20 AS (w ROWS BETWEEN 19 PRECEDING AND CURRENT ROW),
                       f5 AS (w ROWS BETWEEN 1 FOLLOWING AND 6 FOLLOWING),
                       f7 AS (w ROWS BETWEEN 1 FOLLOWING AND 8 FOLLOWING),
                       f10 AS (w ROWS BETWEEN 1 FOLLOWING AND 11 FOLLOWING)
            )
            SELECT symbol, date, close, ln(vol) AS log_vol, ln(adv) AS log_turnover,
                   r5/(vol*sqrt(5)) AS momentum_5, r20/(vol*sqrt(20)) AS momentum_20,
                   end_5, 100*(exit_5/entry_price-1) AS ret_5, exit_5/close AS price_factor_5,
                   end_10, 100*(exit_10/entry_price-1) AS ret_10, exit_10/close AS price_factor_10,
                   end_7, 100*(exit_7/entry_price-1) AS ret_7, exit_7/close AS price_factor_7
            FROM panel
            WHERE date >= ? AND lookback=20 AND NOT broken AND vol>0 AND high>low
              AND adv>=? AND close>=?
            ORDER BY date, symbol
        """, [str(master), start - timedelta(days=60), as_of, start,
              MIN_ADV20_INR_DEFAULT, MIN_PRICE_INR_DEFAULT]).df()


def matched_outlooks(panel: pd.DataFrame, as_of: date, symbols: list[str],
                     *, horizons: tuple[int, ...] = HORIZONS) -> pd.DataFrame:
    """Match trailing volatility, traded value and standardized 5/20-day momentum."""
    cutoff = pd.Timestamp(as_of)
    query = panel.loc[panel.date.eq(cutoff) & panel.symbol.isin(symbols)]
    query = query.loc[np.isfinite(query[FEATURES]).all(axis=1)]
    if query.empty:
        return pd.DataFrame()
    result = query[["symbol", "close"]].copy().reset_index(drop=True)
    result["outlook_date"] = cutoff.date().isoformat()
    for h in horizons:
        # Every match must have a known exit. The query itself is never in the fit.
        fit = panel.loc[
            (panel.date >= cutoff - pd.Timedelta(days=HISTORY_DAYS))
            & (panel.date < cutoff) & (panel[f"end_{h}"] <= cutoff)
            & np.isfinite(panel[f"ret_{h}"]) & np.isfinite(panel[f"price_factor_{h}"])
        ]
        fit = fit.loc[np.isfinite(fit[FEATURES]).all(axis=1)]
        if len(fit) < NEIGHBORS:
            continue
        x = fit[FEATURES].to_numpy(dtype=float)
        scale = x.std(axis=0)
        scale[scale == 0] = 1
        indexes = KDTree(x / scale).query(query[FEATURES].to_numpy() / scale,
                                          k=NEIGHBORS, return_distance=False)
        days = fit.date.to_numpy()[indexes]
        counts = np.array([len(np.unique(d)) for d in days])
        returns = fit[f"ret_{h}"].to_numpy()[indexes]
        # Price bands include the opening gap. Trade returns start at the next open.
        prices = fit[f"price_factor_{h}"].to_numpy()[indexes] * result.close.to_numpy()[:, None]
        result[f"dates_{h}d"] = counts
        result[f"returns_{h}d"] = [np.sort(r) if n >= MIN_DATES else None for n, r in zip(counts, returns)]
        for p, levels in zip((10, 50, 90), np.percentile(prices, [10, 50, 90], axis=1)):
            result[f"price_p{p}_{h}d"] = np.where(counts >= MIN_DATES, levels.round(2), np.nan)
    return result


def load_outlook_history(store, as_of: date) -> pd.DataFrame:
    """Read the large price archive on the pre-open runner only."""
    from tempfile import TemporaryDirectory
    from nse_corporate_actions_layer import fetch_all_nse_corporate_actions
    from persistent_store import download_drive_file_with_retry
    from refresh_canonical_cash_master_from_bulk_eod import REMOTE_MASTER, _drive_file_id

    archive = "production_data/nse_official/nse_corporate_actions_2016_20261215.parquet"
    with TemporaryDirectory() as tmp:
        for remote in (archive, REMOTE_MASTER):
            file_id = _drive_file_id(store, remote)
            if not file_id:
                raise FileNotFoundError(Path(remote).name)
            download_drive_file_with_retry(store.service, file_id, Path(tmp) / Path(remote).name,
                                           operation="swing_outlook")
        actions = pd.read_parquet(Path(tmp) / Path(archive).name)
        last = pd.to_datetime(actions["ex_date"]).max().date()
        if last < as_of:
            delta = fetch_all_nse_corporate_actions(start=last, end=as_of)
            if delta.empty:
                raise ValueError("Missing recent corporate actions")
            actions = pd.concat([actions, delta], ignore_index=True)
        return historical_windows(Path(tmp) / Path(REMOTE_MASTER).name, actions, as_of)


def attach_outlooks(universe: pd.DataFrame, picks: pd.DataFrame, panel: pd.DataFrame,
                    as_of: date, top_n: int) -> pd.DataFrame:
    """Keep 5D/10D coverage unchanged; publish 7D scenarios for the entire supported NSE universe."""
    from all_nse_delivery_model import _rank_swing_predictions

    relaxed = _rank_swing_predictions(universe, require_delivery_pct=False)
    symbols = relaxed.loc[relaxed.eligible_rank.le(top_n), "symbol"].tolist() + picks.symbol.tolist()
    matched = matched_outlooks(panel, as_of, symbols, horizons=(5, 10))
    # A selected stock need not be in the Top 20 to receive a seven-session
    # price estimate. Unresolved corporate actions must never receive a band.
    safe = universe.loc[~universe["ca_review"].fillna(True).astype(bool), "symbol"].tolist()
    seven = matched_outlooks(panel, as_of, safe, horizons=(7,))
    if matched.empty:
        matched = seven
    elif not seven.empty:
        matched = matched.merge(seven, how="outer", on=["symbol", "close", "outlook_date"],
                                validate="one_to_one")
    if matched.empty:
        raise ValueError("No matching as-of cash history")
    # Never join a price band to a different quote or a different share basis.
    return universe.merge(matched, how="left", on=["symbol", "close"], validate="one_to_one")


def dhan_delivery_net(gross_pct, trade_inr: float):
    """Net P&L and fees in INR for one ordinary NSE cash equity buy and one later sale.

    Dhan equity delivery tariff, https://dhan.co/pricing/ (28 Dec 2026).
    Round STT and stamp to rupees, other levies to paise on each trading day.
    No brokerage, MTF, special orders, slippage or personal income tax.
    """
    if not np.isfinite(trade_inr) or trade_inr < 1:
        raise ValueError("Trade value must be at least one rupee")

    def paise(x):
        return np.floor(x * 100 + .5 + 1e-9) / 100

    def fees(turnover):
        stt = np.floor(turnover * .001 + .5)
        exchange = paise(turnover * .000030699)
        sebi = paise(turnover * .000001)
        ipft = paise(turnover * .000000001)
        taxable = exchange + sebi + ipft
        return stt + taxable + paise(taxable * .18)

    buy = paise(trade_inr)
    sell = paise(buy * (1 + np.asarray(gross_pct, dtype=float) / 100))
    stamp = np.floor(buy * .00015 + .5 + 1e-9)
    dp = 12.50 + paise(12.50 * .18)
    charges = paise(fees(buy) + fees(sell) + stamp + dp)
    return np.round(sell - buy - charges, 2), charges


def forecast_columns(picks: pd.DataFrame, session_date: str, trade_inr: float) -> pd.DataFrame:
    """Reprice every matching sale at the requested Dhan entry turnover."""
    out = pd.DataFrame(index=picks.index)
    out["dhan_entry_inr"] = trade_inr
    for h in HORIZONS:
        suffix = f"_{h}d"
        for field in ("gross_return", "net_return", "prob_net_profit", "net_p10"):
            out[field + suffix + "_pct"] = np.nan
        for field in ("price_p10", "price_p50", "price_p90", "dates", "mean_fees_inr", "mean_pnl_inr"):
            out[field + suffix] = np.nan
        for i, row in picks.iterrows():
            sample = row.get("returns" + suffix)
            if str(row.get("outlook_date")) != session_date or not isinstance(sample, (list, np.ndarray)):
                continue
            gross = np.asarray(sample, dtype=float)
            if gross.shape != (NEIGHBORS,) or not np.isfinite(gross).all() or (gross <= -100).any():
                continue
            pnl, charges = dhan_delivery_net(gross, trade_inr)
            net = 100 * pnl / trade_inr
            out.at[i, "gross_return" + suffix + "_pct"] = round(float(gross.mean()), 2)
            out.at[i, "net_return" + suffix + "_pct"] = round(float(net.mean()), 2)
            out.at[i, "prob_net_profit" + suffix + "_pct"] = round(100 * float((pnl > 0).mean()), 1)
            out.at[i, "net_p10" + suffix + "_pct"] = round(float(np.percentile(net, 10)), 2)
            out.at[i, "mean_fees_inr" + suffix] = round(float(charges.mean()), 2)
            out.at[i, "mean_pnl_inr" + suffix] = round(float(pnl.mean()), 2)
            for field in ("price_p10", "price_p50", "price_p90", "dates"):
                out.at[i, field + suffix] = row[field + suffix]
    return out
