import numpy as np
import pandas as pd
import pytest

from scripts import intraday_sip_orb_discovery as S


def _make_sessions(n_days=16, base_price=200.0, volume_0920=100_000.0, post_cutoff_jump=False):
    days = pd.bdate_range("2025-01-01", periods=n_days, tz=S.IST).normalize()
    frames = []
    for i, d in enumerate(days):
        idx = pd.date_range(d + pd.Timedelta(hours=9, minutes=20), periods=75, freq="5min")
        px = base_price + i * 0.2
        if post_cutoff_jump and d >= S.CUTOFF:
            px *= 10.0
        o = np.full(len(idx), px)
        c = np.full(len(idx), px + 0.1)
        h = np.full(len(idx), px + 0.3)
        l = np.full(len(idx), px - 0.3)
        v = np.full(len(idx), 50_000.0)
        v[0] = volume_0920
        frames.append(pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c, "Volume": v}, index=idx))
    return pd.concat(frames)


def test_causal_14d_rvol_and_overnight_boundary_isolation():
    # 24 warmup days (2024-12-02..2025-01-02) + 2 eval days (2025-01-03, 2025-01-06)
    days = pd.bdate_range("2024-12-02", periods=26, tz=S.IST).normalize()
    frames = []
    for i, d in enumerate(days):
        idx = pd.date_range(d + pd.Timedelta(hours=9, minutes=20), periods=75, freq="5min")
        px = 200.0
        v = np.full(len(idx), 100_000.0)
        # Day 24 (2025-01-03) has 300k at 09:20 -> RVOL = 3.0
        v[0] = 300_000.0 if i == 24 else 100_000.0
        frames.append(
            pd.DataFrame(
                {"Open": px, "High": px + 1.0, "Low": px - 1.0, "Close": px + 0.5, "Volume": v},
                index=idx,
            )
        )
    df = pd.concat(frames)
    # Add post-cutoff rows that must be completely quarantined
    post_d = pd.Timestamp("2026-05-07", tz=S.IST)
    post_idx = pd.date_range(post_d + pd.Timedelta(hours=9, minutes=20), periods=75, freq="5min")
    df_with_post = pd.concat(
        [
            df,
            pd.DataFrame({"Open": 9999.0, "High": 9999.0, "Low": 9999.0, "Close": 9999.0, "Volume": 1e9}, index=post_idx),
        ]
    )
    mkt_close = df["Close"].groupby(df.index.normalize()).last()
    sess, _ = S.compute_session_table(df_with_post, mkt_close, None)
    assert not sess.empty
    assert (sess.index < S.CUTOFF).all()

    d24 = days[24]
    assert sess.at[d24, "rvol_5m"] == pytest.approx(3.0)
    # Mutating day 25 (future) must not change day 24's RVOL or ADTV or ATR14
    df2 = df.copy()
    df2.loc[df2.index.normalize() == days[25], "Volume"] = 9_999_999.0
    sess2, _ = S.compute_session_table(df2, mkt_close, None)
    assert sess2.at[d24, "rvol_5m"] == pytest.approx(3.0)
    assert sess2.at[d24, "adtv_20d_inr"] == pytest.approx(sess.at[d24, "adtv_20d_inr"])
    assert sess2.at[d24, "atr_14d"] == pytest.approx(sess.at[d24, "atr_14d"])
    # Day 25's 14-day RVOL average now includes day 24's 300k: (13*100k + 300k)/14
    expected_mean = (13 * 100_000.0 + 300_000.0) / 14.0
    assert sess.at[days[25], "rvol_5m"] == pytest.approx(100_000.0 / expected_mean)


def test_gap_through_entry_fill_and_pessimistic_intrabar_stop_priority():
    day = pd.Timestamp("2025-03-03", tz=S.IST)
    idx = pd.date_range(day + pd.Timedelta(hours=9, minutes=20), periods=75, freq="5min")
    df = pd.DataFrame(
        {
            "Open": np.full(len(idx), 205.0),
            "High": np.full(len(idx), 206.0),
            "Low": np.full(len(idx), 204.0),
            "Close": np.full(len(idx), 205.5),
            "Volume": np.full(len(idx), 50_000.0),
        },
        index=idx,
    )
    # Opening 09:20 bar: green bar Open=200, High=202, Low=199, Close=201.5 (body=1.5/3=0.5 >= 0.3)
    df.iloc[0, :4] = [200.0, 202.0, 199.0, 201.5]
    # 09:25 bar gaps UP above High0=202 -> Open=204 -> fill must be max(202, 204) = 204
    df.iloc[1, :4] = [204.0, 205.0, 203.5, 204.5]
    # Exit at 15:10 IST wall open (= Open of 15:15 close-stamped bar)
    exit_ts = day + pd.Timedelta(hours=15, minutes=15)
    df.loc[exit_ts, "Open"] = 210.0

    # With atr_14d=20.0, atr_mult=0.25 -> 0.25*20=5.0, entry-5=199 == Low0=199
    trade = S.simulate_orb_trade(df, atr_14d=20.0, atr_mult=0.25, exit_mode="hold_to_1510")
    assert trade is not None
    assert trade["entry_price"] == pytest.approx(204.0)
    assert trade["stop_price"] == pytest.approx(199.0)
    assert trade["exit_price"] == pytest.approx(210.0)
    assert trade["exit_reason"] == "hard_1510"

    # Pessimistic intra-bar rule: if entry bar itself hits BOTH High > H0 AND Low <= stop_price,
    # stop-loss MUST fill first on the entry bar!
    df_ambig = df.copy()
    # Entry bar 09:25 opens at 201, spikes to 203 (>202 trigger -> fill 202), and drops to 198 (<=199 stop)
    df_ambig.iloc[1, :4] = [201.0, 203.0, 198.0, 202.5]
    trade_stop = S.simulate_orb_trade(df_ambig, atr_14d=20.0, atr_mult=0.25, exit_mode="hold_to_1510")
    assert trade_stop is not None
    assert trade_stop["entry_price"] == pytest.approx(202.0)
    assert trade_stop["stop_price"] == pytest.approx(199.0)
    assert trade_stop["exit_price"] == pytest.approx(199.0)
    assert trade_stop["exit_reason"] == "stop_entry_bar"
    assert trade_stop["gross_r"] == pytest.approx(-1.0)


def test_entry_window_cutoff_and_be_and_vwap_management():
    day = pd.Timestamp("2025-03-04", tz=S.IST)
    idx = pd.date_range(day + pd.Timedelta(hours=9, minutes=20), periods=75, freq="5min")
    df = pd.DataFrame(
        {
            "Open": np.full(len(idx), 200.5),
            "High": np.full(len(idx), 201.0),
            "Low": np.full(len(idx), 200.0),
            "Close": np.full(len(idx), 200.5),
            "Volume": np.full(len(idx), 50_000.0),
        },
        index=idx,
    )
    df.iloc[0, :4] = [200.0, 202.0, 199.0, 201.5]
    # Trigger happens only at 10:20 (AFTER 10:15 window) -> must be cancelled (None)
    late_ts = day + pd.Timedelta(hours=10, minutes=20)
    df.loc[late_ts, ["Open", "High", "Low", "Close"]] = [202.5, 205.0, 202.0, 204.0]
    assert S.simulate_orb_trade(df, atr_14d=20.0, atr_mult=0.25, exit_mode="hold_to_1510") is None

    # Move trigger to 09:30, then test be_1R_then_1510:
    # entry=202, stop=199, risk=3 -> +1R at 205. At 09:35 hits 205.5, then at 09:40 drops to 201.5 -> BE exit at 202!
    t_0930 = day + pd.Timedelta(hours=9, minutes=30)
    t_0935 = day + pd.Timedelta(hours=9, minutes=35)
    t_0940 = day + pd.Timedelta(hours=9, minutes=40)
    df.loc[late_ts, ["Open", "High", "Low", "Close"]] = [200.5, 201.0, 200.0, 200.5]
    df.loc[t_0930, ["Open", "High", "Low", "Close"]] = [201.5, 202.5, 201.0, 202.2]
    df.loc[t_0935, ["Open", "High", "Low", "Close"]] = [202.2, 205.5, 202.0, 205.0]
    df.loc[t_0940, ["Open", "High", "Low", "Close"]] = [204.5, 204.5, 201.5, 201.8]
    be_trade = S.simulate_orb_trade(df, atr_14d=20.0, atr_mult=0.25, exit_mode="be_1R_then_1510")
    assert be_trade is not None
    assert be_trade["exit_reason"] == "be_stop"
    assert be_trade["exit_price"] == pytest.approx(202.0)

    # Also test short side gap-through fill and ATR tighter stop
    df_short = df.copy()
    df_short.iloc[0, :4] = [202.0, 203.0, 200.0, 200.5]  # Red opening bar, Low0=200
    df_short.loc[t_0930, ["Open", "High", "Low", "Close"]] = [199.0, 199.5, 198.0, 198.5]  # Gaps down below 200 -> fill 199
    # atr_14d=4.0, atr_mult=0.25 -> 1.0 -> stop = min(203, 199 + 1.0) = 200.0
    st = S.simulate_orb_trade(df_short, atr_14d=4.0, atr_mult=0.25, exit_mode="hold_to_1510", allow_short=True)
    assert st is not None
    assert st["side"] == -1
    assert st["entry_price"] == pytest.approx(199.0)
    assert st["stop_price"] == pytest.approx(200.0)
    # Long-only universe rejects short setups
    assert S.simulate_orb_trade(df_short, atr_14d=4.0, atr_mult=0.25, exit_mode="hold_to_1510", allow_short=False) is None


def test_resample_1m_to_5m_pre_cutoff_alignment():
    d = pd.Timestamp("2025-02-03", tz=S.IST)
    # 1m bars stamped 09:15:59..09:19:59 -> close-stamped 09:20:00
    ts = pd.date_range(d + pd.Timedelta(hours=9, minutes=15, seconds=59), periods=10, freq="1min")
    df_1m = pd.DataFrame(
        {
            "Open": np.arange(10, dtype=float) + 100.0,
            "High": np.arange(10, dtype=float) + 102.0,
            "Low": np.arange(10, dtype=float) + 99.0,
            "Close": np.arange(10, dtype=float) + 101.0,
            "Volume": np.full(10, 1000.0),
        },
        index=ts,
    )
    out = S.resample_1m_to_5m_pre_cutoff(df_1m)
    assert len(out) == 2
    assert out.index[0] == d + pd.Timedelta(hours=9, minutes=20)
    assert out.index[1] == d + pd.Timedelta(hours=9, minutes=25)
    assert out.iloc[0]["Open"] == 100.0
    assert out.iloc[0]["High"] == 106.0
    assert out.iloc[0]["Low"] == 99.0
    assert out.iloc[0]["Close"] == 105.0
    assert out.iloc[0]["Volume"] == 5000.0


def test_vwap_trail_exit_and_hard_pass_gate_single_side_collapse():
    day = pd.Timestamp("2025-03-05", tz=S.IST)
    idx = pd.date_range(day + pd.Timedelta(hours=9, minutes=20), periods=75, freq="5min")
    df = pd.DataFrame(
        {
            "Open": np.full(len(idx), 205.0),
            "High": np.full(len(idx), 206.0),
            "Low": np.full(len(idx), 204.0),
            "Close": np.full(len(idx), 205.5),
            "Volume": np.full(len(idx), 10_000.0),
        },
        index=idx,
    )
    # 09:20 green bar: O=200, H=202, L=199, C=201.5, V=10k -> VWAP ~ 200.83
    df.iloc[0, :5] = [200.0, 202.0, 199.0, 201.5, 10_000.0]
    # 09:25 triggers Long at 202.0 and rallies to 206 (huge volume pushes VWAP up to ~204.5)
    df.iloc[1, :5] = [201.5, 206.0, 201.0, 205.5, 100_000.0]
    # 09:30 closes at 202.5 (< VWAP ~ 204.2, above stop=199) -> exits at 09:35 Open=202.3
    df.iloc[2, :5] = [205.0, 205.2, 202.0, 202.5, 10_000.0]
    df.iloc[3, :5] = [202.3, 203.0, 202.0, 202.8, 10_000.0]
    vt = S.simulate_orb_trade(df, atr_14d=20.0, atr_mult=0.25, exit_mode="vwap_trail_1510")
    assert vt is not None
    assert vt["exit_reason"] == "vwap_cross"
    assert vt["exit_price"] == pytest.approx(202.3)

    # Gate check: 180 trades (36 dates x 5/day = 180) across 6 quarters where Long wins but Short collapses
    q_starts = [
        "2025-02-03",
        "2025-05-05",
        "2025-08-04",
        "2025-11-03",
        "2026-02-02",
        "2026-04-20",
    ]
    all_dates = [pd.Timestamp(s, tz=S.IST) + pd.Timedelta(days=off) for s in q_starts for off in range(6)]
    n = 180
    syms = [f"SYM{i % 5}_{i // 5:02d}" for i in range(n)]
    sess_list = [all_dates[i // 5] for i in range(n)]
    sides = np.array([1 if i % 2 == 0 else -1 for i in range(n)])
    gross_ret = np.where(sides == 1, 0.0105, -0.0025)  # +105 bps long, -25 bps short (~+40 bps avg gross)
    sessions_df = pd.DataFrame(
        {
            "symbol": syms,
            "session": sess_list,
            "base_liq_ok": True,
            "body_conviction": 0.6,
            "rvol_5m": 3.0,
            "fno_available": True,
            "in_olo_5m": True,
            "atr_14d_pct": 0.03,
            "gap_pct": 0.01,
            "Open": np.where(sides == 1, 200.0, 202.0),
            "Close": np.where(sides == 1, 202.0, 200.0),
            "vwap_0920": 201.0,
        }
    )
    exec_df = pd.DataFrame(
        {
            "symbol": syms,
            "session": sess_list,
            "quarter": [f"{d.year}Q{(d.month - 1) // 3 + 1}" for d in sess_list],
            "atr_mult": 0.25,
            "exit_mode": "hold_to_1510",
            "side": sides,
            "entry_price": 200.0,
            "risk_price": 1.0,
            "gross_ret": gross_ret,
            "gross_r": gross_ret / 0.005,
        }
    )
    m_collapse, _, _ = S.evaluate_config_trades(
        "fno_test",
        sessions_df,
        exec_df,
        allow_short=True,
        require_fno=True,
        require_olo_5m=True,
        atr_filter=True,
        rvol_min=2.0,
        gap_filter="unrestricted",
        top_k=5,
        vwap_filter=False,
        atr_mult=0.25,
        exit_mode="hold_to_1510",
    )
    assert m_collapse["trades"] == 180
    assert m_collapse["net_bps_50k_15"] > 10.0
    assert m_collapse["side_ok"] is False
    assert m_collapse["gate_pass"] is False

    # Now make Short also profitable (+80 bps gross -> +54 bps net) -> gate_pass must be True
    exec_df["gross_ret"] = 0.0080
    exec_df["gross_r"] = 0.0080 / 0.005
    m_pass, _, _ = S.evaluate_config_trades(
        "fno_test",
        sessions_df,
        exec_df,
        allow_short=True,
        require_fno=True,
        require_olo_5m=True,
        atr_filter=True,
        rvol_min=2.0,
        gap_filter="unrestricted",
        top_k=5,
        vwap_filter=False,
        atr_mult=0.25,
        exit_mode="hold_to_1510",
    )
    assert m_pass["side_ok"] is True
    assert m_pass["pos_quarters"] == 6
    assert m_pass["gate_pass"] is True
