"""Modern trading-terminal theme, micro-UI cards, and interactive Altair graphics."""
from __future__ import annotations

import html
import json
from typing import Any

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from forecast_identity import (
    build_locked_horizon_series,
    ist_naive_series,
    normalize_ist_timestamp,
    parse_horizon_label,
)
from slot_table import build_slot_table_rows


# Display only. See INTRADAY_PAUSED.md before restoring the original navigation.
INTRADAY_UI_PAUSED = True
# Set to False to restore the separate Momentum Basket in delivery mode.
SWING_ONLY_UI = INTRADAY_UI_PAUSED


def inject_terminal_theme_css() -> None:
    """Apply clean fintech broker styling across all application modes."""
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"],
        .block-container {
            max-width: 1480px;
            padding-top: 4.5rem;
            padding-bottom: 2.25rem;
        }
        /* Keep the fixed Streamlit header bar unobtrusive and non-overlapping above hero cards */
        [data-testid="stStatusWidget"] { opacity: 0.75; }
        section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #e2e8f0;
        }
        .trading-hero {
            border-radius: 16px;
            padding: 1.05rem 1.4rem;
            margin: 0.1rem 0 0.9rem;
            background: linear-gradient(122deg, #09111f 0%, #0f213d 55%, #0d4b52 100%);
            color: #f8fafc;
            border: 1px solid rgba(148, 163, 184, 0.18);
            box-shadow: 0 10px 28px rgba(15, 23, 42, 0.10);
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 0.75rem;
        }
        .trading-eyebrow {
            font-size: .68rem;
            letter-spacing: .16em;
            text-transform: uppercase;
            color: #5eead4;
            font-weight: 750;
            margin-bottom: .2rem;
        }
        .trading-title {
            font-size: 1.65rem;
            line-height: 1.15;
            font-weight: 800;
            margin: 0;
            letter-spacing: -0.02em;
        }
        .trading-subtitle {
            font-size: .84rem;
            color: #cbd5e1;
            margin-top: .25rem;
        }
        .status-dot-live {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: #10b981;
            box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.28);
            margin-right: 6px;
            vertical-align: middle;
        }
        .status-dot-closed {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 999px;
            background: #94a3b8;
            margin-right: 6px;
            vertical-align: middle;
        }
        .hero-status-chip {
            background: rgba(15, 23, 42, 0.55);
            border: 1px solid rgba(148, 163, 184, 0.25);
            border-radius: 12px;
            padding: 0.45rem 0.85rem;
            font-size: 0.82rem;
            font-weight: 650;
            color: #e2e8f0;
            font-variant-numeric: tabular-nums;
            white-space: nowrap;
        }
        .terminal-card {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 14px;
            padding: .9rem 1.05rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, .035);
            margin-bottom: .75rem;
        }
        .terminal-card-pos { border-top: 3px solid #10b981; }
        .terminal-card-neg { border-top: 3px solid #ef4444; }
        .terminal-card-info { border-top: 3px solid #0f766e; }
        .terminal-label {
            font-size: .71rem;
            text-transform: uppercase;
            letter-spacing: .07em;
            color: #64748b;
            font-weight: 700;
            margin-bottom: .22rem;
        }
        .terminal-value {
            font-size: 1.42rem;
            font-weight: 800;
            color: #0f172a;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
        }
        .terminal-sub {
            font-size: .79rem;
            color: #475569;
            margin-top: .22rem;
            font-variant-numeric: tabular-nums;
        }
        .text-pos { color: #059669 !important; font-weight: 750; }
        .text-neg { color: #dc2626 !important; font-weight: 750; }
        .text-muted { color: #64748b !important; }
        .pill {
            display: inline-block;
            padding: .18rem .62rem;
            border-radius: 999px;
            font-size: .73rem;
            font-weight: 750;
            letter-spacing: .04em;
            text-transform: uppercase;
            vertical-align: middle;
        }
        .pill-buy { background: #dcfce7; color: #166534; border: 1px solid #86efac; }
        .pill-sell { background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }
        .pill-hold { background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }
        .pill-live { background: #ccfbf1; color: #115e59; border: 1px solid #5eead4; }
        .pill-closed { background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }
        .ticket-strip-buy {
            background: linear-gradient(90deg, #059669 0%, #10b981 100%);
            color: #ffffff;
            border-radius: 10px;
            padding: .55rem .9rem;
            font-weight: 750;
            font-size: .9rem;
            margin-bottom: .7rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .ticket-strip-sell {
            background: linear-gradient(90deg, #dc2626 0%, #ef4444 100%);
            color: #ffffff;
            border-radius: 10px;
            padding: .55rem .9rem;
            font-weight: 750;
            font-size: .9rem;
            margin-bottom: .7rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .margin-bar-track, .prob-bar-track {
            width: 100%;
            height: 7px;
            background: #e2e8f0;
            border-radius: 999px;
            overflow: hidden;
            margin-top: .38rem;
        }
        .margin-bar-fill, .prob-bar-fill {
            height: 100%;
            border-radius: 999px;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e2e8f0;
            border-radius: 13px;
            padding: .78rem .95rem;
            box-shadow: 0 2px 8px rgba(15, 23, 42, .03);
            font-variant-numeric: tabular-nums;
        }
        div[data-testid="stMetricLabel"] { color: #64748b; font-weight: 650; }
        div[data-testid="stMetricValue"] {
            color: #0f172a;
            font-weight: 780;
            font-variant-numeric: tabular-nums;
        }
        div.stButton > button {
            border-radius: 10px;
            min-height: 2.38rem;
            font-weight: 650;
        }
        /* Clean segmented tab styling */
        div[data-testid="stTabs"] button[role="tab"] {
            font-weight: 650;
            padding: 0.45rem 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def signal_pill_html(signal: str) -> str:
    """Return color-coded pill HTML for BUY/SELL/HOLD/status strings."""
    clean = str(signal or "HOLD").strip().upper()
    if clean in {"BUY", "BULLISH", "UP", "LONG", "READY", "ACTIVE"}:
        cls = "pill-buy"
    elif clean in {"SELL", "BEARISH", "DOWN", "SHORT", "CALL", "ERROR"}:
        cls = "pill-sell"
    elif clean in {"OPEN", "LIVE", "FRESH", "FRESH BAR"}:
        cls = "pill-live"
    else:
        cls = "pill-hold"
    return f'<span class="pill {cls}">{html.escape(clean)}</span>'


def render_probability_gauge_html(probability: float | None, label: str = "P(up)") -> str:
    """Render a compact visual edge bar for calibrated probabilities."""
    if probability is None or not np.isfinite(float(probability)):
        return '<div class="terminal-sub">Probability gauge: unavailable</div>'
    pct = max(0.0, min(100.0, float(probability) * 100.0))
    fill = "#10b981" if pct >= 55.0 else ("#ef4444" if pct <= 45.0 else "#f59e0b")
    return (
        f'<div class="terminal-sub" style="display:flex;justify-content:space-between;">'
        f'<span>{html.escape(label)}</span><strong>{pct:.1f}%</strong></div>'
        f'<div class="prob-bar-track"><div class="prob-bar-fill" style="width:{pct:.1f}%;background:{fill};"></div></div>'
    )


def _to_ist_naive_timestamp(series: pd.Series) -> pd.Series:
    return ist_naive_series(series)


def _price_scale_domain(values, *extra: float | None) -> list[float] | None:
    """Return a dynamic [low, high] price domain derived from actual prices.

    Each stock is scaled to its own price range instead of a shared/fixed axis,
    so small absolute moves (₹2 on a ₹7 stock, or 20 paise) stay visible just as
    well as larger moves on a stock trading in the 1000s. Extra price levels
    (e.g. a forecast target) are folded in so they remain inside the view.

    Padding is a blend of the data span, the price level, and a small absolute
    floor, which also keeps flat/near-constant series from collapsing to a
    zero-height domain.
    """
    nums = []
    for v in values:
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if np.isfinite(f) and f > 0:
            nums.append(f)
    for v in extra:
        if v is not None and np.isfinite(float(v)) and float(v) > 0:
            nums.append(float(v))
    if not nums:
        return None
    lo, hi = min(nums), max(nums)
    span = hi - lo
    pad = max(span * 0.05, hi * 0.01, 0.05)
    return [max(0.0, lo - pad), hi + pad]


def _normalize_chart_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Lowercase column names and drop duplicate columns before chart serialization."""
    df = frame.copy()
    df.columns = [str(col).strip().lower() for col in df.columns]
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated(keep="first")].copy()
    return df


def _extract_chart_timestamps(df: pd.DataFrame) -> pd.Series:
    """Extract IST-naive timestamps from DatetimeIndex, date/time columns, or index."""
    if isinstance(df.index, pd.DatetimeIndex):
        raw_dt = pd.Series(df.index, index=df.index)
    elif pd.api.types.is_integer_dtype(df.index):
        dt_col = next((c for c in ("date", "datetime", "timestamp", "time") if c in df.columns), None)
        raw_dt = df[dt_col] if dt_col is not None else pd.Series(df.index, index=df.index)
    else:
        raw_dt = pd.Series(df.index, index=df.index)
    return _to_ist_naive_timestamp(raw_dt)


def _select_session_tick_indices(
    total_bars: int,
    forecast_indices: list[int] | None = None,
) -> list[int]:
    """Select well-spaced trading-session bar indices for clean x-axis ticks."""
    if total_bars <= 0:
        return []
    if total_bars <= 12:
        return list(range(total_bars))

    step = max(2, round(total_bars / 10))
    selected: set[int] = set()
    if forecast_indices:
        first_fc = min(forecast_indices)
        last_fc = max(forecast_indices)
        selected.add(first_fc)
        selected.add(last_fc)
        if last_fc - first_fc >= 4:
            selected.add((first_fc + last_fc) // 2)
        cursor = first_fc - step
    else:
        selected.add(total_bars - 1)
        cursor = (total_bars - 1) - step

    while cursor >= 0:
        selected.add(cursor)
        cursor -= step
    if min(selected) >= max(2, step // 2):
        selected.add(0)
    return sorted(selected)


def build_delivery_candlestick_forecast_chart(
    history_df: pd.DataFrame | None,
    ohlc_forecast: dict[str, Any] | None,
    lookback_sessions: int = 35,
) -> alt.Chart | None:
    """Build an interactive candlestick history + 7-session OHLC forecast chart."""
    hist_rows = pd.DataFrame()
    if isinstance(history_df, pd.DataFrame) and not history_df.empty:
        df = _normalize_chart_frame(history_df)
        if {"open", "high", "low", "close"}.issubset(df.columns):
            df["session_dt"] = _extract_chart_timestamps(df).dt.normalize()
            df = df.dropna(subset=["session_dt", "open", "high", "low", "close"]).sort_values("session_dt")
            df = df.drop_duplicates(subset=["session_dt"], keep="last")
            df = df.tail(max(10, int(lookback_sessions))).copy()
            for col in ("open", "high", "low", "close"):
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["open", "high", "low", "close"])
            if not df.empty:
                df["date_str"] = df["session_dt"].dt.strftime("%d %b")
                df["dir"] = np.where(df["close"] >= df["open"], "Up", "Down")
                hist_rows = df[["session_dt", "date_str", "open", "high", "low", "close", "dir"]].copy()

    fc_list = []
    if isinstance(ohlc_forecast, dict) and str(ohlc_forecast.get("status") or "").upper() == "CALCULATED":
        forecasts = ohlc_forecast.get("forecasts", []) or []
        targets = ohlc_forecast.get("target_sessions", []) or []
        for idx, item in enumerate(forecasts):
            if idx >= len(targets):
                break
            close_v = pd.to_numeric(item.get("close"), errors="coerce")
            high_v = pd.to_numeric(item.get("high"), errors="coerce")
            low_v = pd.to_numeric(item.get("low"), errors="coerce")
            open_v = pd.to_numeric(item.get("open"), errors="coerce")
            dt = _to_ist_naive_timestamp(pd.Series([targets[idx]])).dt.normalize().iloc[0]
            if pd.notna(dt) and pd.notna(close_v):
                fc_list.append(
                    {
                        "session_dt": dt,
                        "date_str": dt.strftime("%d %b"),
                        "open": float(open_v) if pd.notna(open_v) else float(close_v),
                        "high": float(high_v) if pd.notna(high_v) else float(close_v),
                        "low": float(low_v) if pd.notna(low_v) else float(close_v),
                        "close": float(close_v),
                        "horizon": f"Day +{int(item.get('horizon', idx + 1))}",
                    }
                )
    fc_df = pd.DataFrame(fc_list)

    if hist_rows.empty and fc_df.empty:
        return None

    # When a forecast is shown, limit the price action to the most recent
    # trading session (d-1) so the chart window spans exactly d-1 through the
    # final forecast session (d+7). A long history would bury the 7-session
    # outlook and make the chart start well before the last trading day.
    if not fc_df.empty and not hist_rows.empty:
        hist_rows = hist_rows.tail(1).copy()

    # Plot historical + forecast sessions on sequential trading-session indices
    # rather than a calendar-day temporal axis so weekend gaps and non-trading
    # weekend axis labels (which visually shift dates relative to bars) do not appear.
    combined_dates: list[pd.Timestamp] = []
    if not hist_rows.empty:
        combined_dates.extend(hist_rows["session_dt"].tolist())
    if not fc_df.empty:
        combined_dates.extend(fc_df["session_dt"].tolist())
    ordered_dates = sorted(set(combined_dates))
    date_to_idx = {dt: i for i, dt in enumerate(ordered_dates)}
    total_bars = len(ordered_dates)

    if not hist_rows.empty:
        hist_rows["bar_idx"] = hist_rows["session_dt"].map(date_to_idx)
    if not fc_df.empty:
        fc_df["bar_idx"] = fc_df["session_dt"].map(date_to_idx)

    fc_indices = fc_df["bar_idx"].tolist() if not fc_df.empty else None
    tick_indices = _select_session_tick_indices(total_bars, forecast_indices=fc_indices)
    label_expr = (
        " : ".join(
            f"datum.value === {idx} ? {json.dumps(ordered_dates[idx].strftime('%d %b'))}"
            for idx in tick_indices
        )
        + ' : ""'
    )
    x_scale = alt.Scale(domain=[-0.7, max(0.7, total_bars - 0.3)], nice=False)
    x_axis = alt.Axis(
        values=tick_indices,
        tickMinStep=1,
        labelExpr=label_expr,
        labelAngle=-25,
        labelAlign="right",
    )

    # Dynamic, stock-value based Y domain: scale to this stock's own price
    # action rather than a fixed axis so small absolute moves stay legible.
    price_values: list[float] = []
    if not hist_rows.empty:
        price_values.extend(
            hist_rows[["open", "high", "low", "close"]].to_numpy(dtype=float).ravel().tolist()
        )
    if not fc_df.empty:
        price_values.extend(
            fc_df[["open", "high", "low", "close"]].to_numpy(dtype=float).ravel().tolist()
        )
    y_domain = _price_scale_domain(price_values)
    y_scale = alt.Scale(domain=y_domain) if y_domain else alt.Scale(zero=False)

    layers: list[alt.Chart] = []
    if not hist_rows.empty:
        color_scale = alt.Scale(domain=["Up", "Down"], range=["#10b981", "#ef4444"])
        wicks = (
            alt.Chart(hist_rows)
            .mark_rule(strokeWidth=1.4)
            .encode(
                x=alt.X("bar_idx:Q", title=None, scale=x_scale, axis=x_axis),
                y=alt.Y("low:Q", title="Price (₹)", scale=y_scale),
                y2="high:Q",
                color=alt.Color("dir:N", scale=color_scale, legend=None),
            )
        )
        candles = (
            alt.Chart(hist_rows)
            .mark_bar(size=6, cornerRadius=1.5)
            .encode(
                x=alt.X("bar_idx:Q", title=None, scale=x_scale),
                y=alt.Y("open:Q", scale=y_scale),
                y2="close:Q",
                color=alt.Color("dir:N", scale=color_scale, legend=None),
                tooltip=[
                    alt.Tooltip("date_str:N", title="Session"),
                    alt.Tooltip("open:Q", title="Open", format=",.2f"),
                    alt.Tooltip("high:Q", title="High", format=",.2f"),
                    alt.Tooltip("low:Q", title="Low", format=",.2f"),
                    alt.Tooltip("close:Q", title="Close", format=",.2f"),
                ],
            )
        )
        layers.extend([wicks, candles])

    if not fc_df.empty:
        # The forecast series must start at the first *target* session, exactly
        # like the forecast table (Day +1). Do not prepend the last historical
        # close to the forecast line: that made the graph's forecast begin on
        # the previous session (before today) while the table began on the next
        # session, so dates appeared shifted by one session across a weekend or
        # holiday.
        line_df = fc_df[["bar_idx", "session_dt", "date_str", "close", "low", "high", "horizon"]].copy()

        band_x = (
            alt.X("bar_idx:Q", title=None, scale=x_scale, axis=x_axis)
            if hist_rows.empty
            else alt.X("bar_idx:Q", title=None, scale=x_scale)
        )
        band = (
            alt.Chart(fc_df)
            .mark_area(color="#0f766e", opacity=0.16)
            .encode(
                x=band_x,
                y=alt.Y("low:Q", scale=y_scale),
                y2="high:Q",
            )
        )
        fc_line = (
            alt.Chart(line_df)
            .mark_line(color="#0f766e", strokeWidth=2.4, strokeDash=[5, 4])
            .encode(
                x=alt.X("bar_idx:Q", title=None, scale=x_scale),
                y=alt.Y("close:Q", scale=y_scale),
            )
        )
        fc_pts = (
            alt.Chart(fc_df)
            .mark_circle(color="#0f766e", size=62, stroke="#ffffff", strokeWidth=1.5)
            .encode(
                x=alt.X("bar_idx:Q", title=None, scale=x_scale),
                y=alt.Y("close:Q", scale=y_scale),
                tooltip=[
                    alt.Tooltip("horizon:N", title="Forecast"),
                    alt.Tooltip("date_str:N", title="Session"),
                    alt.Tooltip("open:Q", title="Pred Open", format=",.2f"),
                    alt.Tooltip("high:Q", title="Pred High", format=",.2f"),
                    alt.Tooltip("low:Q", title="Pred Low", format=",.2f"),
                    alt.Tooltip("close:Q", title="Pred Close", format=",.2f"),
                ],
            )
        )
        layers.extend([band, fc_line, fc_pts])

    return (
        alt.layer(*layers)
        .properties(height=300)
        .configure_axis(gridColor="#e2e8f0", gridOpacity=0.55, domainColor="#cbd5e1", labelColor="#475569")
        .configure_view(strokeWidth=0)
        .interactive()
    )


def build_intraday_price_chart(
    bars_df: pd.DataFrame | None,
    target_close: float | None = None,
    signal: str = "HOLD",
    max_points: int = 90,
) -> alt.Chart | None:
    """Build an interactive TradingView-style intraday area chart with optional target rule."""
    if not isinstance(bars_df, pd.DataFrame) or bars_df.empty:
        return None
    df = _normalize_chart_frame(bars_df)
    if "close" not in df.columns:
        return None
    df["bar_dt"] = _extract_chart_timestamps(df)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df = df.dropna(subset=["bar_dt", "close"]).sort_values("bar_dt").tail(max(10, int(max_points)))
    if df.empty:
        return None
    df["time_str"] = df["bar_dt"].dt.strftime("%d %b %H:%M")
    df = df[["bar_dt", "time_str", "close"]].copy()

    # Dynamic, stock-value based Y domain: use this stock's own price range so
    # a small absolute move stays visible regardless of the share's price band.
    y_domain = _price_scale_domain(df["close"].tolist(), target_close)
    y_scale = alt.Scale(domain=y_domain) if y_domain else alt.Scale(zero=False)

    sig = str(signal or "HOLD").upper()
    accent = "#059669" if sig == "BUY" else ("#dc2626" if sig == "SELL" else "#0f766e")

    area = (
        alt.Chart(df)
        .mark_area(
            line={"color": accent, "width": 2.2},
            color=alt.Gradient(
                gradient="linear",
                stops=[
                    alt.GradientStop(color=accent, offset=1.0),
                    alt.GradientStop(color="rgba(255,255,255,0.0)", offset=0.0),
                ],
                x1=1,
                x2=1,
                y1=1,
                y2=0,
            ),
            opacity=0.28,
        )
        .encode(
            x=alt.X("bar_dt:T", title=None, axis=alt.Axis(format="%H:%M", labelAngle=0)),
            y=alt.Y("close:Q", title="Price (₹)", scale=y_scale),
            tooltip=[
                alt.Tooltip("time_str:N", title="Time (IST)"),
                alt.Tooltip("close:Q", title="Close", format=",.2f"),
            ],
        )
    )
    layers: list[alt.Chart] = [area]
    if target_close is not None and np.isfinite(float(target_close)) and float(target_close) > 0:
        rule_df = pd.DataFrame([{"target": float(target_close), "label": f"Session Target ₹{float(target_close):,.2f}"}])
        rule = (
            alt.Chart(rule_df)
            .mark_rule(color="#f59e0b", strokeDash=[6, 4], strokeWidth=2)
            .encode(
                y=alt.Y("target:Q", scale=y_scale),
                tooltip=[alt.Tooltip("label:N", title="Forecast")],
            )
        )
        layers.append(rule)

    return (
        alt.layer(*layers)
        .properties(height=255)
        .configure_axis(gridColor="#e2e8f0", gridOpacity=0.55, domainColor="#cbd5e1", labelColor="#475569")
        .configure_view(strokeWidth=0)
        .interactive()
    )


def build_horizon_forecast_vs_actual_chart(
    predictions_df: pd.DataFrame | None,
    *,
    symbol: str,
    horizon: str = "h5",
    actual_bars: pd.DataFrame | None = None,
) -> alt.Chart | None:
    """Plot strictly ONE selected horizon's locked lead-time forecasts vs actual bars.

    Every forecast point is locked by composite identity ``(symbol, issued_at, horizon, target_ts)``
    normalized to ``Asia/Kolkata`` so an earlier ``09:15 -> 09:20`` prediction stays intact
    at ``x = 09:20`` and different horizons never collide on the same series.
    """
    locked = build_locked_horizon_series(
        predictions_df if isinstance(predictions_df, pd.DataFrame) else pd.DataFrame(),
        symbol=symbol,
        horizon=horizon,
        actual_bars=actual_bars,
    )
    if locked.empty:
        return None

    df = locked.copy()
    df["actual_price"] = pd.to_numeric(df.get("actual_price"), errors="coerce")
    df["predicted_price"] = pd.to_numeric(df.get("predicted_price"), errors="coerce")
    df["probability_up_pct"] = pd.to_numeric(df.get("probability_up"), errors="coerce") * 100.0
    df["plot_ts_naive"] = ist_naive_series(df["plot_ts"])
    df = df.dropna(subset=["plot_ts_naive"]).sort_values("plot_ts_naive")

    actual_df = df.dropna(subset=["actual_price"]).copy()
    pred_df = df.dropna(subset=["predicted_price"]).copy()
    if actual_df.empty and pred_df.empty:
        return None

    y_vals = actual_df["actual_price"].tolist() + pred_df["predicted_price"].tolist()
    y_domain = _price_scale_domain(y_vals)
    y_scale = alt.Scale(domain=y_domain) if y_domain else alt.Scale(zero=False)

    canon_h, _ = parse_horizon_label(horizon)
    x_title = (
        "Issued at (IST · targeting 15:30 IST close)"
        if canon_h == "session_close"
        else "Target Bar Time (Asia/Kolkata)"
    )

    layers: list[alt.Chart] = []
    if not actual_df.empty:
        actual_df["time_str"] = actual_df["plot_ts"].dt.strftime("%Y-%m-%d %H:%M IST")
        actual_line = (
            alt.Chart(actual_df)
            .mark_line(color="#0f766e", strokeWidth=2.3, point=alt.OverlayMarkDef(color="#0f766e", size=45))
            .encode(
                x=alt.X("plot_ts_naive:T", title=x_title, axis=alt.Axis(format="%H:%M", labelAngle=0)),
                y=alt.Y("actual_price:Q", title="Price (₹)", scale=y_scale),
                tooltip=[
                    alt.Tooltip("time_str:N", title="Bar Time (IST)"),
                    alt.Tooltip("actual_price:Q", title="Actual Close (₹)", format=",.2f"),
                ],
            )
        )
        layers.append(actual_line)

    if not pred_df.empty:
        pred_df["issued_str"] = pd.Series(
            [
                ts.strftime("%Y-%m-%d %H:%M IST") if pd.notna(ts) else "—"
                for ts in pred_df["issued_at"].tolist()
            ],
            index=pred_df.index,
        )
        pred_df["target_str"] = pd.Series(
            [
                ts.strftime("%Y-%m-%d %H:%M IST") if pd.notna(ts) else "—"
                for ts in pred_df["target_ts"].tolist()
            ],
            index=pred_df.index,
        )
        pred_df["signal_str"] = pred_df.get("signal", pd.Series("HOLD", index=pred_df.index)).fillna("HOLD").astype(str)
        pred_df["horizon_str"] = str(canon_h)

        pred_line = (
            alt.Chart(pred_df)
            .mark_line(color="#2563eb", strokeWidth=2.0, strokeDash=[5, 4])
            .encode(
                x=alt.X("plot_ts_naive:T", title=x_title, axis=alt.Axis(format="%H:%M", labelAngle=0)),
                y=alt.Y("predicted_price:Q", title="Price (₹)", scale=y_scale),
            )
        )
        pred_pts = (
            alt.Chart(pred_df)
            .mark_circle(color="#2563eb", size=68, stroke="#ffffff", strokeWidth=1.5)
            .encode(
                x=alt.X("plot_ts_naive:T", title=x_title, axis=alt.Axis(format="%H:%M", labelAngle=0)),
                y=alt.Y("predicted_price:Q", title="Price (₹)", scale=y_scale),
                tooltip=[
                    alt.Tooltip("horizon_str:N", title="Horizon"),
                    alt.Tooltip("issued_str:N", title="Issued At (IST)"),
                    alt.Tooltip("target_str:N", title="Target (IST)"),
                    alt.Tooltip("signal_str:N", title="Signal"),
                    alt.Tooltip("predicted_price:Q", title="Predicted (₹)", format=",.2f"),
                    alt.Tooltip("probability_up_pct:Q", title="P(up) %", format=".1f"),
                ],
            )
        )
        layers.extend([pred_line, pred_pts])

    return (
        alt.layer(*layers)
        .properties(height=275)
        .configure_axis(gridColor="#e2e8f0", gridOpacity=0.55, domainColor="#cbd5e1", labelColor="#475569")
        .configure_view(strokeWidth=0)
        .interactive()
    )


def build_slot_trajectory_chart(
    slots: list[dict[str, Any]] | None,
    *,
    target_horizon: str | None = None,
) -> alt.Chart | None:
    """Plot expected return (%) and P(up) across 5-minute intraday slots without mixing horizons."""
    if not slots:
        return None
    requested_h = parse_horizon_label(target_horizon)[0] if target_horizon else None
    rows = []
    for item in slots:
        pred = item.get("prediction") or item.get("forecast_prediction") or {}
        if not pred:
            continue
        slot_ts = normalize_ist_timestamp(item.get("slot_ist") or item.get("slot_ts") or item.get("slot"))
        issued_ts = normalize_ist_timestamp(pred.get("issued_at") or pred.get("forecast_origin_ist") or slot_ts)
        tgt_ts = normalize_ist_timestamp(pred.get("target_ts") or pred.get("target_timestamp"))
        h_raw = pred.get("horizon") or pred.get("prediction_horizon") or pred.get("model_target")
        if h_raw is None and item.get("prediction"):
            h_raw = "session_close"
        h_label, _ = parse_horizon_label(
            h_raw,
            pred.get("minutes_ahead") or pred.get("horizon_minutes"),
            issued_at=issued_ts,
            target_ts=tgt_ts,
        )
        if requested_h and h_label != requested_h:
            continue
        exp_ret = pd.to_numeric(pred.get("expected_return"), errors="coerce")
        prob = pd.to_numeric(pred.get("probability_up"), errors="coerce")
        if pd.isna(exp_ret) and pd.isna(prob):
            continue
        rows.append(
            {
                "slot": str(item.get("slot_label") or item.get("minute_key") or ""),
                "exp_pct": float(exp_ret) * 100.0 if pd.notna(exp_ret) else 0.0,
                "prob_pct": float(prob) * 100.0 if pd.notna(prob) else 50.0,
                "signal": str(pred.get("signal") or "HOLD"),
                "horizon": h_label,
                "issued_ist": issued_ts.strftime("%H:%M IST") if pd.notna(issued_ts) else str(item.get("slot_label") or "—"),
                "target_ist": tgt_ts.strftime("%H:%M IST") if pd.notna(tgt_ts) else "—",
                "dir": "Positive" if (pd.notna(exp_ret) and float(exp_ret) >= 0) else "Negative",
            }
        )
    if not rows:
        return None
    df = pd.DataFrame(rows)
    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("slot:N", title=None, sort=None, axis=alt.Axis(labelAngle=-35)),
            y=alt.Y("exp_pct:Q", title="Expected Move (%)"),
            color=alt.Color(
                "dir:N",
                scale=alt.Scale(domain=["Positive", "Negative"], range=["#10b981", "#ef4444"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("slot:N", title="Slot"),
                alt.Tooltip("horizon:N", title="Horizon"),
                alt.Tooltip("issued_ist:N", title="Issued At"),
                alt.Tooltip("target_ist:N", title="Target"),
                alt.Tooltip("signal:N", title="Signal"),
                alt.Tooltip("exp_pct:Q", title="Exp Move %", format="+.2f"),
                alt.Tooltip("prob_pct:Q", title="P(up) %", format=".1f"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"y": [0.0]})).mark_rule(color="#94a3b8", strokeWidth=1).encode(y="y:Q")
    return (
        alt.layer(zero_rule, bars)
        .properties(height=210)
        .configure_axis(gridColor="#e2e8f0", gridOpacity=0.55, domainColor="#cbd5e1", labelColor="#475569")
        .configure_view(strokeWidth=0)
    )


def build_market_breadth_chart(rows_df: pd.DataFrame | None) -> alt.Chart | None:
    """Horizontal signal-breadth distribution bar across scanned NSE stocks."""
    if not isinstance(rows_df, pd.DataFrame) or rows_df.empty or "signal" not in rows_df.columns:
        return None
    counts = (
        rows_df["signal"]
        .dropna()
        .astype(str)
        .str.strip()
        .str.upper()
        .value_counts()
        .rename_axis("signal")
        .reset_index(name="count")
    )
    if counts.empty:
        return None
    color_scale = alt.Scale(
        domain=["BUY", "HOLD", "SELL"],
        range=["#10b981", "#f59e0b", "#ef4444"],
    )
    return (
        alt.Chart(counts)
        .mark_bar(height=22, cornerRadiusEnd=6)
        .encode(
            x=alt.X("count:Q", title="Symbols", stack="zero"),
            color=alt.Color("signal:N", scale=color_scale, legend=alt.Legend(orient="top", title=None)),
            tooltip=[alt.Tooltip("signal:N", title="Signal"), alt.Tooltip("count:Q", title="Count", format=",")],
        )
        .properties(height=68)
        .configure_view(strokeWidth=0)
        .configure_axis(gridColor="#e2e8f0", domainColor="#cbd5e1")
    )


def build_watchlist_buzz_chart(stocks: list[dict[str, Any]] | None) -> alt.Chart | None:
    """Horizontal bar chart comparing watchlist mentions & multi-publisher coverage."""
    if not stocks:
        return None
    rows = []
    for item in stocks[:12]:
        sym = str(item.get("symbol") or "").strip().upper().replace(".NS", "")
        if not sym:
            continue
        rows.append(
            {
                "symbol": sym,
                "mentions": int(item.get("mention_count") or 0),
                "publishers": int(item.get("source_count") or 0),
            }
        )
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=5, color="#0f766e")
        .encode(
            x=alt.X("mentions:Q", title="News Mentions"),
            y=alt.Y("symbol:N", sort="-x", title=None),
            tooltip=[
                alt.Tooltip("symbol:N", title="Symbol"),
                alt.Tooltip("mentions:Q", title="Mentions"),
                alt.Tooltip("publishers:Q", title="Publishers"),
            ],
        )
        .properties(height=min(320, max(140, 26 * len(df))))
        .configure_axis(gridColor="#e2e8f0", gridOpacity=0.55, domainColor="#cbd5e1")
        .configure_view(strokeWidth=0)
    )


def build_portfolio_allocation_chart(positions_df: pd.DataFrame | None) -> alt.Chart | None:
    """Donut chart of open gross exposure across held symbols in a paper book."""
    if not isinstance(positions_df, pd.DataFrame) or positions_df.empty:
        return None
    work = positions_df.copy()
    long_val = pd.to_numeric(work.get("Long market value"), errors="coerce").fillna(0.0)
    short_val = pd.to_numeric(work.get("Short liability"), errors="coerce").fillna(0.0)
    work["Exposure"] = long_val + short_val
    work = work.loc[work["Exposure"] > 0, ["Symbol", "Position", "Exposure"]]
    if work.empty:
        return None
    return (
        alt.Chart(work)
        .mark_arc(innerRadius=48, outerRadius=86, cornerRadius=4)
        .encode(
            theta=alt.Theta("Exposure:Q"),
            color=alt.Color("Symbol:N", scale=alt.Scale(scheme="tableau10"), legend=alt.Legend(orient="right", title="Holdings")),
            tooltip=[
                alt.Tooltip("Symbol:N", title="Symbol"),
                alt.Tooltip("Position:N", title="Side"),
                alt.Tooltip("Exposure:Q", title="Value (₹)", format=",.2f"),
            ],
        )
        .properties(height=220)
        .configure_view(strokeWidth=0)
    )


def build_realised_equity_curve_chart(
    fills: list[dict[str, Any]] | None,
    starting_capital: float,
) -> alt.Chart | None:
    """Plot cumulative book cash + notional balance step trajectory across paper fills."""
    if not fills:
        return None
    ordered = sorted(
        fills,
        key=lambda row: str(row.get("timestamp_utc") or row.get("timestamp_ist") or row.get("id") or ""),
    )
    points = [{"trade": "Start", "idx": 0, "charges_cum": 0.0, "turnover_cum": 0.0}]
    cum_charges = 0.0
    cum_turnover = 0.0
    for idx, fill in enumerate(ordered, start=1):
        cum_charges += float(fill.get("charges") or 0.0)
        cum_turnover += float(fill.get("gross") or 0.0)
        points.append(
            {
                "trade": f"#{idx} {fill.get('side', '')} {fill.get('symbol', '')}",
                "idx": idx,
                "charges_cum": round(cum_charges, 2),
                "turnover_cum": round(cum_turnover, 2),
                "remaining_cap": round(float(starting_capital) - cum_charges, 2),
            }
        )
    df = pd.DataFrame(points)
    return (
        alt.Chart(df)
        .mark_area(
            line={"color": "#0f766e", "width": 2.2},
            color="#0f766e",
            opacity=0.18,
        )
        .encode(
            x=alt.X("idx:Q", title="Fill Sequence", axis=alt.Axis(tickMinStep=1)),
            y=alt.Y("turnover_cum:Q", title="Cumulative Turnover (₹)"),
            tooltip=[
                alt.Tooltip("trade:N", title="Order"),
                alt.Tooltip("turnover_cum:Q", title="Turnover (₹)", format=",.2f"),
                alt.Tooltip("charges_cum:Q", title="Charges (₹)", format=",.2f"),
            ],
        )
        .properties(height=210)
        .configure_axis(gridColor="#e2e8f0", gridOpacity=0.55, domainColor="#cbd5e1")
        .configure_view(strokeWidth=0)
    )


def build_daily_history_chart(
    history_rows: list[dict[str, Any]] | None,
) -> alt.Chart | None:
    """Plot daily net balance/equity trajectory and daily P&L bars across trading days."""
    if not history_rows:
        return None
    records = []
    for item in history_rows:
        day = str(item.get("trading_date") or "").strip()[:10]
        if not day:
            continue
        equity = pd.to_numeric(item.get("ending_equity"), errors="coerce")
        daily_pnl = pd.to_numeric(item.get("daily_pnl"), errors="coerce")
        total_pnl = pd.to_numeric(item.get("total_pnl"), errors="coerce")
        starting_cap = pd.to_numeric(item.get("starting_capital"), errors="coerce")
        if pd.isna(equity):
            continue
        dpnl = float(daily_pnl) if pd.notna(daily_pnl) else 0.0
        records.append(
            {
                "trading_date": day,
                "ending_equity": round(float(equity), 2),
                "starting_capital": round(float(starting_cap), 2) if pd.notna(starting_cap) else round(float(equity), 2),
                "daily_pnl": round(dpnl, 2),
                "total_pnl": round(float(total_pnl), 2) if pd.notna(total_pnl) else 0.0,
                "trades_count": int(item.get("trades_count") or 0),
                "pnl_dir": "Gain" if dpnl >= 0 else "Loss",
            }
        )
    if not records:
        return None

    df = pd.DataFrame(records).sort_values("trading_date").reset_index(drop=True)
    equity_area = (
        alt.Chart(df)
        .mark_area(
            line={"color": "#0f766e", "width": 2.4},
            color="#0f766e",
            opacity=0.16,
            point={"color": "#0f766e", "size": 52},
        )
        .encode(
            x=alt.X("trading_date:N", title=None, sort=None, axis=alt.Axis(labelAngle=-25)),
            y=alt.Y("ending_equity:Q", title="Ending Balance (₹)", scale=alt.Scale(zero=False)),
            tooltip=[
                alt.Tooltip("trading_date:N", title="Date (IST)"),
                alt.Tooltip("ending_equity:Q", title="Balance / Equity (₹)", format=",.2f"),
                alt.Tooltip("total_pnl:Q", title="Cumulative P&L (₹)", format="+,.2f"),
                alt.Tooltip("daily_pnl:Q", title="Day P&L (₹)", format="+,.2f"),
                alt.Tooltip("trades_count:Q", title="Trades"),
            ],
        )
        .properties(height=190)
    )
    pnl_bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
        .encode(
            x=alt.X("trading_date:N", title="Trading Date (IST)", sort=None, axis=alt.Axis(labelAngle=-25)),
            y=alt.Y("daily_pnl:Q", title="Daily P&L (₹)"),
            color=alt.Color(
                "pnl_dir:N",
                scale=alt.Scale(domain=["Gain", "Loss"], range=["#10b981", "#ef4444"]),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("trading_date:N", title="Date (IST)"),
                alt.Tooltip("daily_pnl:Q", title="Day P&L (₹)", format="+,.2f"),
                alt.Tooltip("total_pnl:Q", title="Cumulative P&L (₹)", format="+,.2f"),
                alt.Tooltip("trades_count:Q", title="Trades"),
            ],
        )
        .properties(height=130)
    )
    return (
        alt.vconcat(equity_area, pnl_bars, spacing=8)
        .configure_axis(gridColor="#e2e8f0", gridOpacity=0.55, domainColor="#cbd5e1", labelColor="#475569")
        .configure_view(strokeWidth=0)
    )


def _slot_predictions_status(
    slot_predictions: dict[str, Any],
) -> tuple[bool, str | None, str | None]:
    """Shared status gate for the slot section header and the table grid."""
    status = slot_predictions.get("status")
    if status == "DRIVE_UNAVAILABLE":
        return (
            False,
            str(slot_predictions.get("reason") or "Per-slot predictions unavailable (Drive unreachable)."),
            "warning",
        )
    if status in {"SESSION_CLOSED", "PRE_OPEN_RESET"}:
        return (
            False,
            "The intraday prediction table resets two hours before the next NSE open.",
            "info",
        )
    if status != "OK":
        reason = str(slot_predictions.get("reason") or "").strip()
        message = f"Per-slot predictions unavailable ({status})" + (f": {reason}" if reason else ".")
        return False, message, "warning"
    if not (slot_predictions.get("slots") or []):
        return False, "No 5-minute prediction slots found for today's session.", "info"
    return True, None, None


def _show_slot_predictions_status(slot_predictions: dict[str, Any]) -> bool:
    ok, message, kind = _slot_predictions_status(slot_predictions)
    if not ok and message:
        if kind == "warning":
            st.warning(message)
        else:
            st.info(message)
    return ok


def render_slot_predictions_head(slot_predictions: dict[str, Any], selected_symbol: str) -> None:
    """Render the slot-section title, context captions and trajectory chart.

    This is the slower-moving part of the slot section; the grid can rerun on
    its own 60-second cadence without repainting this header or chart.
    """
    if not _show_slot_predictions_status(slot_predictions):
        return

    slots = slot_predictions.get("slots") or []
    session_date = slot_predictions.get("session_date", "today")
    st.markdown(f"#### 5-Minute Session Slots · {selected_symbol} ({session_date})")

    if slot_predictions.get("retained_after_close"):
        retention_ts = pd.to_datetime(
            slot_predictions.get("retention_until"), errors="coerce"
        )
        if pd.notna(retention_ts):
            if retention_ts.tzinfo is None:
                retention_ts = retention_ts.tz_localize("Asia/Kolkata")
            else:
                retention_ts = retention_ts.tz_convert("Asia/Kolkata")
            retention_label = retention_ts.strftime("%d %b %Y %H:%M IST")
        else:
            retention_label = "07:15 IST on the next trading day"
        st.caption(
            "Last completed NSE session · retained after close until "
            f"{retention_label} (two hours before the next NSE open)."
        )

    stored_slots = [slot for slot in slots if slot.get("prediction")]
    forecast_count = sum(1 for slot in slots if not slot.get("prediction") and slot.get("forecast_prediction"))
    carried_count = sum(1 for slot in slots if not slot.get("prediction") and not slot.get("forecast_prediction") and slot.get("carried_prediction"))
    chained_count = sum(
        1 for slot in stored_slots
        if str(
            (slot.get("prediction") or {}).get("reference_price_source") or ""
        ).upper() == "PREVIOUS_PREDICTED_CLOSE"
    )
    forecast_meta = slot_predictions.get("forecast_meta") or {}
    if stored_slots or forecast_count:
        parts = [f"{len(stored_slots)} stored cycle(s)"]
        if stored_slots:
            latest_label = stored_slots[-1].get("slot_label", "—")
            parts.append(f"latest {latest_label}")
        if chained_count:
            parts.append(f"{chained_count} chained missing-quote cycle(s)")
        if forecast_count:
            if forecast_meta.get("model_family") == "pooled_horizon_v2":
                ver = forecast_meta.get("model_version") or "v2"
                gate = forecast_meta.get("gate") or "UNKNOWN"
                parts.append(
                    f"{forecast_count} slot(s) via pooled horizon v2 ({ver}, gate {gate})"
                )
            else:
                parts.append(
                    f"{forecast_count} forward slot(s) via per-symbol fallback (no promoted horizon champion yet)"
                )
        if carried_count:
            parts.append(f"{carried_count} fallback slot(s) carried (status LATEST)")
        st.caption(" · ".join(parts) + ".")
    else:
        st.info(
            "No stored 5-minute prediction is available for this symbol in the "
            "displayed window yet. The desk never fabricates a forecast: slots "
            "stay PENDING until the capture worker persists them."
        )

    traj_chart = build_slot_trajectory_chart(slots)
    if traj_chart is not None:
        st.altair_chart(traj_chart, width="stretch")


def render_slot_predictions_grid(slot_predictions: dict[str, Any], selected_symbol: str) -> None:
    """Render only the formatted slot table grid.

    Safe to rerun every 60 seconds: no title, captions or chart are redrawn.
    """
    del selected_symbol  # kept for a stable, explicit signature alongside head()
    ok, _, _ = _slot_predictions_status(slot_predictions)
    if not ok:
        return  # status messages are rendered by render_slot_predictions_head()

    table_rows = build_slot_table_rows(slot_predictions.get("slots") or [])
    st.dataframe(
        table_rows,
        width="stretch",
        hide_index=True,
        height=min(520, 42 + 34 * len(table_rows)),
        column_config={
            "Target close": st.column_config.TextColumn(
                "Target price",
                help="Predicted price for this slot from T-5m (or latest FORECAST +Xm for future slots; 09:15 targets 15:30 IST).",
            ),
            "Exp. return (%)": st.column_config.TextColumn(
                "Exp. return (%)", help="FORECAST +Xm returns are cumulative from the displayed origin."
            ),
            "Horizon (min)": st.column_config.NumberColumn(format="%d"),
            "P(up)": st.column_config.ProgressColumn(
                "P(up)", format="%.1f%%", min_value=0, max_value=100
            ),
            # Exp. return, Target close and Actual are pre-formatted strings:
            # a formatted NumberColumn prints null cells as the literal "None".
        },
    )


def build_delivery_basket_holdings_chart(
    positions_df: pd.DataFrame | None,
    targets_df: pd.DataFrame | None = None,
    *,
    top_n: int = 25,
) -> alt.Chart | None:
    """Horizontal bar chart of top DELIVERY positions with Unrealised Return & Target Weight ticks."""
    if not isinstance(positions_df, pd.DataFrame) or positions_df.empty:
        return None
    work = positions_df.copy()
    long_val = pd.to_numeric(work.get("Long market value"), errors="coerce").fillna(0.0)
    short_val = pd.to_numeric(work.get("Short liability"), errors="coerce").fillna(0.0)
    work["Exposure"] = long_val + short_val
    work = work[work["Exposure"] > 0].copy()
    if work.empty:
        return None
    total_exp = float(work["Exposure"].sum())
    work["Actual Wt %"] = (work["Exposure"] / total_exp * 100.0) if total_exp > 0 else 0.0
    work["Unrealised P&L"] = pd.to_numeric(work.get("Unrealised P&L"), errors="coerce").fillna(0.0)
    work["Unrealised return %"] = pd.to_numeric(work.get("Unrealised return %"), errors="coerce").fillna(0.0)
    work["P&L Status"] = np.where(
        work["Unrealised P&L"] > 0.01,
        "Gain",
        np.where(work["Unrealised P&L"] < -0.01, "Loss", "Flat"),
    )

    if isinstance(targets_df, pd.DataFrame) and not targets_df.empty and {"symbol", "target_weight"}.issubset(targets_df.columns):
        tmap = targets_df.copy()
        tmap["Symbol"] = tmap["symbol"].astype(str).str.strip().str.upper()
        tmap["Target Wt %"] = pd.to_numeric(tmap["target_weight"], errors="coerce") * 100.0
        work["Symbol_key"] = work["Symbol"].astype(str).str.strip().str.upper()
        work = work.merge(
            tmap[["Symbol", "Target Wt %"]].drop_duplicates("Symbol"),
            left_on="Symbol_key",
            right_on="Symbol",
            how="left",
            suffixes=("", "_tgt"),
        )
        if "Symbol_tgt" in work.columns:
            work = work.drop(columns=["Symbol_tgt"])
    else:
        work["Target Wt %"] = np.nan

    top = work.sort_values("Exposure", ascending=False).head(max(1, int(top_n))).copy()
    order = top["Symbol"].tolist()
    height = max(240, 22 * len(top) + 40)

    bars = (
        alt.Chart(top)
        .mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4)
        .encode(
            y=alt.Y("Symbol:N", sort=order, title=None),
            x=alt.X("Actual Wt %:Q", title="Portfolio Exposure Weight (%)"),
            color=alt.Color(
                "P&L Status:N",
                scale=alt.Scale(domain=["Gain", "Flat", "Loss"], range=["#10b981", "#64748b", "#ef4444"]),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Symbol:N", title="Symbol"),
                alt.Tooltip("Actual Wt %:Q", title="Actual Wt %", format=".2f"),
                alt.Tooltip("Target Wt %:Q", title="Target Wt %", format=".2f"),
                alt.Tooltip("Exposure:Q", title="Value (₹)", format=",.2f"),
                alt.Tooltip("Unrealised P&L:Q", title="Unrealised P&L (₹)", format="+,.2f"),
                alt.Tooltip("Unrealised return %:Q", title="Return %", format="+.2f"),
            ],
        )
    )
    layers: list[alt.Chart] = [bars]
    if top["Target Wt %"].notna().any():
        ticks = (
            alt.Chart(top.dropna(subset=["Target Wt %"]))
            .mark_point(shape="diamond", filled=True, size=64, color="#0f172a")
            .encode(
                y=alt.Y("Symbol:N", sort=order),
                x=alt.X("Target Wt %:Q"),
                tooltip=[
                    alt.Tooltip("Symbol:N", title="Symbol"),
                    alt.Tooltip("Target Wt %:Q", title="Target Wt %", format=".2f"),
                ],
            )
        )
        layers.append(ticks)

    return (
        alt.layer(*layers)
        .properties(height=height)
        .configure_axis(gridColor="#e2e8f0", gridOpacity=0.55, domainColor="#cbd5e1")
        .configure_view(strokeWidth=0)
    )


def build_delivery_vs_universe_chart(health_report: dict[str, Any] | None) -> alt.Chart | None:
    """Grouped bar chart comparing live blend_ma10_mom60 net return vs Non-F&O benchmark."""
    if not isinstance(health_report, dict) or not health_report:
        return None
    perf = health_report.get("performance") or {}
    rows: list[dict[str, Any]] = []
    for label, key in (
        ("1M (21d)", "trailing_1m_21d"),
        ("3M (63d)", "trailing_3m_63d"),
        (f"Since {health_report.get('inception_date', '2026-05-07')}", "since_inception"),
    ):
        w = perf.get(key) or {}
        net_ret = pd.to_numeric(w.get("net_ret_pct"), errors="coerce")
        univ_ret = pd.to_numeric(w.get("univ_ret_pct"), errors="coerce")
        if pd.notna(net_ret):
            rows.append({"Window": label, "Series": "blend_ma10_mom60 (Net %)", "Return %": float(net_ret)})
        if pd.notna(univ_ret):
            rows.append({"Window": label, "Series": "Non-F&O Equal-Wt Univ (%)", "Return %": float(univ_ret)})
    if not rows:
        return None
    df = pd.DataFrame(rows)
    return (
        alt.Chart(df)
        .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
        .encode(
            x=alt.X("Window:N", sort=["1M (21d)", "3M (63d)", f"Since {health_report.get('inception_date', '2026-05-07')}"], title=None),
            xOffset=alt.XOffset("Series:N"),
            y=alt.Y("Return %:Q", title="Return (%)"),
            color=alt.Color(
                "Series:N",
                scale=alt.Scale(
                    domain=["blend_ma10_mom60 (Net %)", "Non-F&O Equal-Wt Univ (%)"],
                    range=["#0f766e", "#94a3b8"],
                ),
                legend=alt.Legend(orient="top", title=None),
            ),
            tooltip=[
                alt.Tooltip("Window:N", title="Window"),
                alt.Tooltip("Series:N", title="Portfolio"),
                alt.Tooltip("Return %:Q", title="Return (%)", format="+.2f"),
            ],
        )
        .properties(height=230)
        .configure_axis(gridColor="#e2e8f0", gridOpacity=0.55, domainColor="#cbd5e1")
        .configure_view(strokeWidth=0)
    )


def render_slot_predictions_table(slot_predictions: dict[str, Any], selected_symbol: str) -> None:
    """Backward-compatible combined renderer used by the paper-trading view."""
    render_slot_predictions_head(slot_predictions, selected_symbol)
    render_slot_predictions_grid(slot_predictions, selected_symbol)
