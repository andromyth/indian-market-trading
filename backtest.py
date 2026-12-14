"""Causal backtesting for the stock signal engine.

Key properties of the rebuilt backtest:
* Signal is evaluated at bar i using information known by the close of bar i.
* Entry happens no earlier than bar i+1 (next bar open).
* Stop/target can trigger intrabar; if both are hit in one bar, the stop is
  assumed first (conservative).
* Estimated transaction cost is configurable.
* Intraday positions are force-closed before a new market session.
* Metrics include compounded strategy return, drawdown, profit factor and
  holdout-period results.
"""
from __future__ import annotations

import random

import pandas as pd

from signals import add_indicators, combined_signal, market_regime_score, technical_score


def _session_key(idx) -> object:
    try:
        ts = pd.Timestamp(idx)
        return ts.tz_localize(None).date() if ts.tzinfo is not None else ts.date()
    except Exception:
        return idx


def _trade_return(entry: float, exit_: float, cost_bps: float) -> float:
    gross = (exit_ - entry) / entry
    cost = cost_bps / 10000.0
    return gross - cost


def _summarize(trades_df: pd.DataFrame, closes: pd.Series, start_idx: int) -> dict:
    if trades_df.empty:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "avg_return_per_trade_pct": 0.0,
            "strategy_total_return_pct": 0.0,
            "buy_and_hold_return_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "profit_factor": 0.0,
            "avg_holding_bars": 0.0,
        }

    returns = trades_df["pnl_net_pct"] / 100.0
    equity = (1.0 + returns).cumprod()
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    gains = returns[returns > 0].sum()
    losses = -returns[returns < 0].sum()

    start_price = float(closes.iloc[start_idx])
    end_price = float(closes.iloc[-1])
    buy_hold = (end_price - start_price) / start_price * 100.0

    return {
        "trades": int(len(trades_df)),
        "win_rate_pct": round(float((returns > 0).mean() * 100), 1),
        "avg_return_per_trade_pct": round(float(returns.mean() * 100), 3),
        "strategy_total_return_pct": round(float((equity.iloc[-1] - 1) * 100), 2),
        "buy_and_hold_return_pct": round(float(buy_hold), 2),
        "max_drawdown_pct": round(float(drawdown.min() * 100), 2),
        "profit_factor": round(float(gains / losses), 2) if losses > 0 else float("inf"),
        "avg_holding_bars": round(float(trades_df["holding_bars"].mean()), 1),
    }


def backtest(
    df: pd.DataFrame,
    style: str = "Delivery",
    market_df: pd.DataFrame | None = None,
    fast: int = 20,
    slow: int = 50,
    rsi_period: int = 14,
    stop_atr: float | None = None,
    target_atr: float | None = None,
    max_hold: int | None = None,
    cost_bps: float = 15.0,
    slippage_bps: float = 5.0,
):
    """Backtest directional long-only cash-equity logic with causal execution."""
    if df is None or df.empty or len(df) < slow + 10:
        return pd.DataFrame(), {"trades": 0}

    if style == "Delivery":
        stop_atr = 1.8 if stop_atr is None else stop_atr
        target_atr = 3.0 if target_atr is None else target_atr
        max_hold = 20 if max_hold is None else max_hold
    else:
        stop_atr = 1.2 if stop_atr is None else stop_atr
        target_atr = 2.0 if target_atr is None else target_atr
        max_hold = 30 if max_hold is None else max_hold

    df = add_indicators(df, fast=fast, slow=slow, rsi_period=rsi_period)
    market_df = add_indicators(market_df, fast=fast, slow=slow, rsi_period=rsi_period) if market_df is not None and not market_df.empty else None

    warmup = max(slow, 26, 14) + 2
    if len(df) <= warmup + 2:
        return pd.DataFrame(), {"trades": 0}

    trades = []
    position = None
    equity = 1.0
    total_cost_bps = float(cost_bps + 2.0 * slippage_bps)

    for i in range(warmup, len(df) - 1):
        row = df.iloc[i]
        next_row = df.iloc[i + 1]
        date = df.index[i]

        mkt_score = 0.0
        if market_df is not None and not market_df.empty:
            try:
                date_key = pd.Timestamp(df.index[i])
                eligible_market = market_df.loc[market_df.index <= date_key]
            except Exception:
                eligible_market = market_df.iloc[: min(i + 1, len(market_df))]
            if len(eligible_market) >= slow:
                mkt_score = market_regime_score(eligible_market, fast=fast, slow=slow)
        tech = technical_score(df.iloc[: i + 1], fast=fast, slow=slow, rsi_period=rsi_period)
        # Backtest intentionally has no look-ahead news input. Current implementation
        # validates the price/risk engine; live news is shown separately in the dashboard.
        label, score = combined_signal(tech, None, mkt_score, event_risk=0.0)

        if position is None and label == "BUY":
            if style == "Intraday" and _session_key(next_row.name) != _session_key(date):
                # Never carry an intraday signal across the close into a new session.
                continue
            entry_price = float(next_row["Open"])
            atr = float(row["ATR14"]) if pd.notna(row["ATR14"]) else 0.0
            if atr <= 0 or entry_price <= 0:
                continue
            position = {
                "entry_i": i + 1,
                "entry_date": df.index[i + 1],
                "entry_price": entry_price,
                "stop": entry_price - stop_atr * atr,
                "target": entry_price + target_atr * atr,
                "score": score,
                "session": _session_key(df.index[i + 1]),
            }
            continue

        if position is None:
            continue

        bar_date = df.index[i]
        current_session = _session_key(bar_date)
        entry_session = position["session"]
        holding = i - position["entry_i"] + 1

        exit_price = None
        exit_reason = None

        # Intraday is flat overnight: exit at session close before the session changes.
        exit_date = date
        if style == "Intraday" and current_session != entry_session:
            prev_bar = df.iloc[i - 1]
            exit_price = float(prev_bar["Close"])
            exit_date = prev_bar.name
            exit_reason = "session_close"
        else:
            low = float(row["Low"])
            high = float(row["High"])
            open_price = float(row["Open"])
            if open_price <= position["stop"]:
                exit_price = open_price
                exit_reason = "gap_stop"
            elif open_price >= position["target"]:
                exit_price = open_price
                exit_reason = "gap_target"
            elif low <= position["stop"] and high >= position["target"]:
                exit_price = position["stop"]
                exit_reason = "stop_first_conservative"
            elif low <= position["stop"]:
                exit_price = position["stop"]
                exit_reason = "stop"
            elif high >= position["target"]:
                exit_price = position["target"]
                exit_reason = "target"
            elif label == "SELL" or holding >= max_hold:
                exit_price = float(row["Close"])
                exit_reason = "signal_exit" if label == "SELL" else "max_hold"

        if exit_price is not None:
            pnl_net = _trade_return(position["entry_price"], exit_price, total_cost_bps) * 100.0
            trades.append(
                {
                    "entry_date": position["entry_date"],
                    "exit_date": exit_date,
                    "entry_price": round(position["entry_price"], 4),
                    "exit_price": round(exit_price, 4),
                    "pnl_net_pct": round(pnl_net, 4),
                    "holding_bars": int(holding),
                    "entry_score": round(position["score"], 4),
                    "exit_reason": exit_reason,
                }
            )
            equity *= 1.0 + pnl_net / 100.0
            position = None

    # Close an open position at last close.
    if position is not None:
        exit_price = float(df["Close"].iloc[-1])
        pnl_net = _trade_return(position["entry_price"], exit_price, total_cost_bps) * 100.0
        trades.append(
            {
                "entry_date": position["entry_date"],
                "exit_date": df.index[-1],
                "entry_price": round(position["entry_price"], 4),
                "exit_price": round(exit_price, 4),
                "pnl_net_pct": round(pnl_net, 4),
                "holding_bars": int(len(df) - 1 - position["entry_i"] + 1),
                "entry_score": round(position["score"], 4),
                "exit_reason": "end_of_data",
            }
        )

    trades_df = pd.DataFrame(trades)
    summary = _summarize(trades_df, df["Close"], warmup)
    summary["cost_model_bps"] = round(total_cost_bps, 2)
    summary["style"] = style
    return trades_df, summary


def random_baseline(
    df: pd.DataFrame,
    trade_durations: list[int] | None = None,
    n_sims: int = 300,
    seed: int = 42,
    cost_bps: float = 15.0,
    slippage_bps: float = 5.0,
):
    """Matched-duration random benchmark. It preserves the strategy's trade-count
    and holding-period distribution, reducing the old baseline's mismatch.
    """
    if df is None or df.empty or not trade_durations:
        return {"sims": 0, "mean_return_pct": 0.0, "p05_return_pct": 0.0, "p95_return_pct": 0.0}
    rng = random.Random(seed)
    closes = df["Close"].tolist()
    n = len(closes)
    costs = (cost_bps + 2 * slippage_bps) / 10000.0
    totals = []
    for _ in range(n_sims):
        equity = 1.0
        for dur in trade_durations:
            max_start = n - dur - 2
            if max_start <= 1:
                continue
            start = rng.randint(1, max_start)
            end = min(n - 1, start + max(1, int(dur)))
            r = (closes[end] - closes[start]) / closes[start] - costs
            equity *= 1 + r
        totals.append((equity - 1) * 100)
    totals.sort()
    p05 = totals[max(0, int(len(totals) * 0.05) - 1)]
    p95 = totals[min(len(totals) - 1, int(len(totals) * 0.95))]
    return {
        "sims": n_sims,
        "mean_return_pct": round(sum(totals) / len(totals), 2),
        "p05_return_pct": round(p05, 2),
        "p95_return_pct": round(p95, 2),
    }


def holdout_backtest(df: pd.DataFrame, style: str, market_df: pd.DataFrame | None = None, **kwargs) -> dict:
    """Evaluate the same fixed rules on the last 30% of the supplied history."""
    if df is None or len(df) < 100:
        return {"holdout_bars": 0, "summary": {"trades": 0}}
    split = int(len(df) * 0.70)
    holdout = df.iloc[split:].copy()
    m_hold = market_df.iloc[split:].copy() if market_df is not None and len(market_df) >= len(df) else market_df
    _, summary = backtest(holdout, style=style, market_df=m_hold, **kwargs)
    return {"holdout_bars": len(holdout), "summary": summary}


def _to_ist_bars(df: pd.DataFrame | None) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    x = df.copy()
    idx = pd.DatetimeIndex(pd.to_datetime(x.index, errors="coerce"))
    x = x.loc[~idx.isna()].copy()
    idx = idx[~idx.isna()]
    idx = idx.tz_localize("Asia/Kolkata") if idx.tz is None else idx.tz_convert("Asia/Kolkata")
    x.index = idx
    return x.sort_index()


def _parse_clock(hhmm: str) -> tuple[int, int]:
    parts = str(hhmm).strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"Expected HH:MM time string, got {hhmm!r}")
    return int(parts[0]), int(parts[1])


def run_intraday_session_backtest(
    symbol_frames: dict[str, pd.DataFrame],
    market_df: pd.DataFrame | None = None,
    *,
    capital: float = 100_000.0,
    decision_time: str = "15:00",
    entry_time: str = "15:05",
    exit_time: str = "15:25",
    cost_bps_round_trip: float = 30.0,
    min_edge_cost_multiplier: float = 3.0,
    max_positions: int = 5,
    allow_short: bool = True,
    label_gated: bool = True,
    atr_edge_scale: float = 1.0,
    expected_edges: dict[tuple[str, object], float] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Formalized intraday session backtest (e.g. 15:00 decision -> 15:05 entry -> 15:25 exit).

    Key rules:
    - Label-gated sleeves: longs require combined label == BUY, shorts require SELL
      (when allow_short=True); no forced longs in bearish regimes.
    - Cost-aware entry filter: requires expected gross edge >=
      min_edge_cost_multiplier * round-trip cost (default 3x).
    - Records exact quote_timestamp and bar_completed=True on every fill.
    """
    dec_h, dec_m = _parse_clock(decision_time)
    ent_h, ent_m = _parse_clock(entry_time)
    ext_h, ext_m = _parse_clock(exit_time)

    norm_frames: dict[str, pd.DataFrame] = {}
    all_dates = set()
    for sym, raw in (symbol_frames or {}).items():
        bars = _to_ist_bars(raw)
        if bars.empty or len(bars) < 55:
            continue
        bars = add_indicators(bars, fast=20, slow=50, rsi_period=14, intraday=True)
        norm_frames[sym] = bars
        all_dates.update(bars.index.date)

    mkt_bars = _to_ist_bars(market_df)
    if not mkt_bars.empty and len(mkt_bars) >= 55:
        mkt_bars = add_indicators(mkt_bars, fast=20, slow=50, rsi_period=14, intraday=True)
    else:
        mkt_bars = pd.DataFrame()

    cost_frac = float(cost_bps_round_trip) / 10_000.0
    required_edge = cost_frac * max(1.0, float(min_edge_cost_multiplier))

    trades: list[dict] = []
    skipped_label = 0
    skipped_cost = 0
    sessions_evaluated = 0

    for session_day in sorted(all_dates):
        dec_ts = pd.Timestamp(session_day).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=dec_h, minutes=dec_m)
        ent_ts = pd.Timestamp(session_day).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=ent_h, minutes=ent_m)
        ext_ts = pd.Timestamp(session_day).tz_localize("Asia/Kolkata") + pd.Timedelta(hours=ext_h, minutes=ext_m)
        if not (dec_ts < ent_ts < ext_ts):
            raise ValueError("Require decision_time < entry_time < exit_time within the same session.")

        mkt_score = 0.0
        if not mkt_bars.empty:
            mkt_slice = mkt_bars.loc[mkt_bars.index <= dec_ts]
            if len(mkt_slice) >= 55:
                mkt_score = market_regime_score(mkt_slice, fast=20, slow=50, intraday=True)

        candidates: list[dict] = []
        session_has_bars = False
        for sym, bars in norm_frames.items():
            dec_bars = bars.loc[bars.index <= dec_ts]
            if len(dec_bars) < 55 or dec_bars.index[-1].date() != session_day:
                continue
            ent_bars = bars.loc[(bars.index >= ent_ts) & (bars.index.date == session_day)]
            ext_bars = bars.loc[(bars.index <= ext_ts) & (bars.index >= ent_ts) & (bars.index.date == session_day)]
            if ent_bars.empty or ext_bars.empty:
                continue
            session_has_bars = True

            last_dec = dec_bars.iloc[-1]
            tech = technical_score(dec_bars, fast=20, slow=50, rsi_period=14)
            label, score = combined_signal(tech, None, mkt_score, event_risk=0.0)

            if label_gated:
                if label == "BUY":
                    side = "BUY"
                elif label == "SELL" and allow_short:
                    side = "SELL"
                else:
                    skipped_label += 1
                    continue
            else:
                side = "BUY" if score >= 0 else ("SELL" if allow_short else "HOLD")
                if side == "HOLD":
                    skipped_label += 1
                    continue

            dec_close = float(last_dec["Close"])
            atr_val = float(last_dec["ATR14"]) if pd.notna(last_dec.get("ATR14")) else 0.0
            atr_pct = (atr_val / dec_close) if dec_close > 0 and atr_val > 0 else 0.0
            if expected_edges is not None and (sym, session_day) in expected_edges:
                exp_edge = float(expected_edges[(sym, session_day)])
            else:
                exp_edge = abs(float(score)) * atr_pct * float(atr_edge_scale)

            if exp_edge < required_edge:
                skipped_cost += 1
                continue

            entry_price = float(ent_bars.iloc[0]["Open"])
            exit_price = float(ext_bars.iloc[-1]["Close"])
            if entry_price <= 0 or exit_price <= 0:
                continue
            candidates.append({
                "session_date": session_day.isoformat(),
                "symbol": sym,
                "side": side,
                "label": label,
                "score": float(score),
                "market_regime": float(mkt_score),
                "expected_edge": float(exp_edge),
                "entry_price": entry_price,
                "exit_price": exit_price,
                "quote_timestamp": pd.Timestamp(dec_bars.index[-1]).isoformat(),
                "entry_timestamp": pd.Timestamp(ent_bars.index[0]).isoformat(),
                "exit_timestamp": pd.Timestamp(ext_bars.index[-1]).isoformat(),
                "bar_completed": True,
            })

        if session_has_bars:
            sessions_evaluated += 1
        if not candidates:
            continue

        candidates.sort(key=lambda c: abs(c["score"]), reverse=True)
        selected = candidates[: max(1, int(max_positions))]
        alloc = float(capital) / len(selected)
        for cand in selected:
            sign = 1.0 if cand["side"] == "BUY" else -1.0
            gross_ret = sign * (cand["exit_price"] / cand["entry_price"] - 1.0)
            gross_pnl = alloc * gross_ret
            cost_pnl = alloc * cost_frac
            net_pnl = gross_pnl - cost_pnl
            trades.append({
                **cand,
                "notional": round(alloc, 2),
                "gross_return": round(gross_ret, 6),
                "gross_pnl": round(gross_pnl, 2),
                "costs": round(cost_pnl, 2),
                "net_pnl": round(net_pnl, 2),
            })

    trades_df = pd.DataFrame(trades)
    if trades_df.empty:
        summary = {
            "sessions_evaluated": sessions_evaluated,
            "trades": 0,
            "win_rate_pct": 0.0,
            "gross_pnl": 0.0,
            "total_costs": 0.0,
            "net_pnl": 0.0,
            "gross_pct_of_capital": 0.0,
            "cost_pct_of_capital": 0.0,
            "net_pct_of_capital": 0.0,
            "cost_bps_round_trip": float(cost_bps_round_trip),
            "min_edge_cost_multiplier": float(min_edge_cost_multiplier),
            "required_edge_bps": round(required_edge * 10_000.0, 2),
            "skipped_by_label_gate": skipped_label,
            "skipped_by_cost_filter": skipped_cost,
            "go_no_go": "NO-GO",
        }
        return trades_df, summary

    gross_pnl = float(trades_df["gross_pnl"].sum())
    total_costs = float(trades_df["costs"].sum())
    net_pnl = float(trades_df["net_pnl"].sum())
    win_rate = float((trades_df["net_pnl"] > 0).mean() * 100.0)
    net_pct = (net_pnl / float(capital)) * 100.0
    go = bool(net_pct >= -0.5 and win_rate > 45.0 and len(trades_df) > 0)
    summary = {
        "sessions_evaluated": sessions_evaluated,
        "trades": int(len(trades_df)),
        "win_rate_pct": round(win_rate, 2),
        "gross_pnl": round(gross_pnl, 2),
        "total_costs": round(total_costs, 2),
        "net_pnl": round(net_pnl, 2),
        "gross_pct_of_capital": round((gross_pnl / float(capital)) * 100.0, 3),
        "cost_pct_of_capital": round((total_costs / float(capital)) * 100.0, 3),
        "net_pct_of_capital": round(net_pct, 3),
        "cost_bps_round_trip": float(cost_bps_round_trip),
        "min_edge_cost_multiplier": float(min_edge_cost_multiplier),
        "required_edge_bps": round(required_edge * 10_000.0, 2),
        "skipped_by_label_gate": skipped_label,
        "skipped_by_cost_filter": skipped_cost,
        "go_no_go": "GO" if go else "NO-GO",
    }
    return trades_df, summary


def format_session_report_markdown(summary: dict, trades_df: pd.DataFrame | None = None) -> str:
    """Format a session or backtest summary with an explicit friction budget section."""
    lines = [
        "# Intraday Session & Friction Budget Report",
        "",
        f"- **Sessions evaluated:** {summary.get('sessions_evaluated', 0)}",
        f"- **Trades executed:** {summary.get('trades', 0)} (win rate: {summary.get('win_rate_pct', 0.0):.2f}%)",
        f"- **Go / No-Go:** **{summary.get('go_no_go', 'NO-GO')}**",
        "",
        "## Friction Budget",
        "",
        "| Gross P&L | Total Costs | Net P&L | Cost % of Capital | Net % of Capital |",
        "|---|---|---|---|---|",
        (
            f"| ₹{summary.get('gross_pnl', 0.0):+,.2f} | "
            f"₹{summary.get('total_costs', 0.0):,.2f} | "
            f"₹{summary.get('net_pnl', 0.0):+,.2f} | "
            f"{summary.get('cost_pct_of_capital', 0.0):.3f}% | "
            f"{summary.get('net_pct_of_capital', 0.0):+.3f}% |"
        ),
    ]
    if trades_df is not None and not trades_df.empty:
        lines.extend([
            "",
            f"Recorded fills with completed-bar flag: {int(trades_df['bar_completed'].sum())}/{len(trades_df)}",
        ])
    return "\n".join(lines) + "\n"


def main() -> None:
    import argparse
    import json
    from pathlib import Path
    from data_fetcher import download_universe_histories

    ap = argparse.ArgumentParser(description="Formalized intraday rule-set backtest")
    ap.add_argument("--days", type=int, default=60)
    ap.add_argument("--decision-time", default="15:00")
    ap.add_argument("--entry-time", default="15:05")
    ap.add_argument("--exit-time", default="15:25")
    ap.add_argument("--cost-bps", type=float, default=30.0)
    ap.add_argument("--cost-multiplier", type=float, default=3.0)
    ap.add_argument("--symbols", nargs="+", default=["RELIANCE", "TCS", "HDFCBANK", "INFY", "SBIN", "BPCL", "BANKBARODA", "ADANIENT", "INDUSINDBK"])
    ap.add_argument("--report-out", default="")
    args = ap.parse_args()

    period = f"{max(1, int(args.days))}d"
    frames = download_universe_histories(args.symbols, period=period, interval="5m", fail_on_missing=False)
    mkt_frames = download_universe_histories(["^NSEI"], period=period, interval="5m", fail_on_missing=False)
    mkt_df = mkt_frames.get("^NSEI")
    trades_df, summary = run_intraday_session_backtest(
        frames,
        mkt_df,
        decision_time=args.decision_time,
        entry_time=args.entry_time,
        exit_time=args.exit_time,
        cost_bps_round_trip=args.cost_bps,
        min_edge_cost_multiplier=args.cost_multiplier,
    )
    print(json.dumps(summary, indent=2))
    if args.report_out:
        Path(args.report_out).write_text(format_session_report_markdown(summary, trades_df), encoding="utf-8")


if __name__ == "__main__":
    main()
