import pandas as pd
import pytest

from nse_corporate_actions_layer import (
    apply_corporate_actions,
    compute_multiweek_forward_returns,
    map_ca_to_security_uid,
    parse_corporate_action_subject,
)


def test_parse_corporate_action_subject_handles_splits_bonuses_and_edge_cases():
    p_split = parse_corporate_action_subject(
        "Face Value Split (Sub-Division) - From Rs 10/- Per Share To Re 1/- Per Share"
    )
    assert p_split["split_factor"] == pytest.approx(10.0)
    assert p_split["bonus_factor"] == pytest.approx(1.0)
    assert p_split["dividend_cash"] == pytest.approx(0.0)  # 'Sub-Division' must not trigger dividend
    assert p_split["action_types"] == "SPLIT"

    p_abbr = parse_corporate_action_subject("Fv Splt Frm Rs 10 To Rs 2")
    assert p_abbr["split_factor"] == pytest.approx(5.0)
    assert p_abbr["action_types"] == "SPLIT"

    p_cons = parse_corporate_action_subject(
        "Consolidation Of Equity Shares From Re 1 Per Share To Rs 10 Per Share"
    )
    assert p_cons["split_factor"] == pytest.approx(0.1)

    p_bon = parse_corporate_action_subject("Bonus 13:10")
    assert p_bon["bonus_factor"] == pytest.approx(2.3)

    p_ncrps = parse_corporate_action_subject("Scheme Of Arrangement - Bonus Ncrps 4:1")
    assert p_ncrps["bonus_factor"] == pytest.approx(1.0)
    assert p_ncrps["is_demerger"] is False

    p_deb = parse_corporate_action_subject(
        "Scheme Of Arangement- Bonus - 1 Debenture For 1 Equity Share Held"
    )
    assert p_deb["bonus_factor"] == pytest.approx(1.0)

    p_div = parse_corporate_action_subject("Interim Dividend - Re 0.80/- Per Share")
    assert p_div["dividend_cash"] == pytest.approx(0.80)

    p_div_dash = parse_corporate_action_subject("Dividend Rs - 12/- Per Share")
    assert p_div_dash["dividend_cash"] == pytest.approx(12.0)

    p_dem = parse_corporate_action_subject("Scheme Of Arrangement")
    assert p_dem["is_demerger"] is True


def test_apply_corporate_actions_handles_isin_change_halted_exdate_and_mega_dividend():
    cash = pd.DataFrame(
        {
            "security_uid": ["INE509F01_CUPID"] * 3
            + ["INE03RS01_DRCSYSTEMS"] * 2
            + ["INE898S01_AURUM"] * 2,
            "canonical_symbol": ["CUPID"] * 3 + ["DRCSYSTEMS"] * 2 + ["AURUM"] * 2,
            "symbol": ["CUPID"] * 3 + ["DRCSYSTEMS"] * 2 + ["MAJESCO"] * 2,
            "date": pd.to_datetime(
                [
                    "2024-04-03",
                    "2024-04-04",
                    "2024-04-05",
                    "2022-03-14",
                    "2022-03-21",
                    "2020-12-22",
                    "2020-12-23",
                ]
            ),
            "series": ["BE"] * 5 + ["EQ"] * 2,
            "isin": [
                "INE509F01011",
                "INE509F01011",
                "INE509F01029",
                "INE03RS01019",
                "INE03RS01027",
                "INE898S01029",
                "INE898S01029",
            ],
            "economic_security_id": ["x"] * 7,
            "listing_id": ["y"] * 7,
            "open": [2400.0, 120.0, 123.0, 380.0, 40.0, 980.0, 12.2],
            "high": [2410.0, 123.0, 129.0, 385.0, 40.5, 990.0, 12.5],
            "low": [2340.0, 120.0, 122.0, 370.0, 39.0, 970.0, 12.0],
            "close": [2343.30, 123.00, 129.15, 381.30, 40.05, 985.65, 12.20],
            "last": [2343.30, 123.00, 129.15, 381.30, 40.05, 985.65, 12.20],
            "prev_close": [2353.85, 2343.30, 123.00, 366.00, 38.15, 975.65, 985.65],
            "research_price": [2332.00, 123.00, 129.15, 381.30, 40.05, 985.65, 12.20],
            "volume": [1000.0, 20000.0, 25000.0, 500.0, 5000.0, 10000.0, 5000.0],
            "traded_value": [1e6] * 7,
            "num_trades": [100.0] * 7,
        }
    )

    ca_mapped = pd.DataFrame(
        {
            "security_uid": [
                "INE509F01_CUPID",
                "INE509F01_CUPID",
                "INE03RS01_DRCSYSTEMS",
                "INE898S01_AURUM",
            ],
            "ex_date": pd.to_datetime(["2024-04-04", "2024-04-04", "2022-03-16", "2020-12-23"]),
            "split_factor": [10.0, 1.0, 10.0, 1.0],
            "bonus_factor": [1.0, 2.0, 1.0, 1.0],
            "dividend_cash": [0.0, 0.0, 0.0, 974.0],
            "is_demerger": [False, False, False, False],
            "is_rights": [False, False, False, False],
        }
    )

    out = apply_corporate_actions(cash, ca_mapped)

    # CUPID: 20x split+bonus on 2024-04-04
    cupid = out[out["security_uid"] == "INE509F01_CUPID"].sort_values("date")
    assert cupid.iloc[0]["adj_factor"] == pytest.approx(0.05)
    assert cupid.iloc[1]["adj_factor"] == pytest.approx(1.0)
    assert cupid.iloc[1]["ret_split_adj"] == pytest.approx((123.0 * 20.0) / 2343.30 - 1.0)
    assert cupid.iloc[1]["ret_total"] == pytest.approx(cupid.iloc[1]["ret_split_adj"])
    assert cupid.iloc[0]["adj_volume"] == pytest.approx(1000.0 * 20.0)

    # DRCSYSTEMS: 2022-03-16 ex_date attaches to first traded date 2022-03-21
    drc = out[out["security_uid"] == "INE03RS01_DRCSYSTEMS"].sort_values("date")
    assert drc.iloc[1]["ca_split_bonus_factor"] == pytest.approx(10.0)
    assert drc.iloc[1]["ret_split_adj"] == pytest.approx((40.05 * 10.0) / 381.30 - 1.0)

    # MAJESCO/AURUM: Rs 974 mega-dividend included in ret_total
    maj = out[out["security_uid"] == "INE898S01_AURUM"].sort_values("date")
    assert maj.iloc[1]["ret_raw"] == pytest.approx(12.20 / 985.65 - 1.0)
    assert maj.iloc[1]["ret_total"] == pytest.approx((12.20 + 974.0) / 985.65 - 1.0)


def test_parse_dividend_rs0125_typo_and_manual_overrides():
    p_typo = parse_corporate_action_subject("Annual General Meeting/Dividend - Rs.0125 Per Share")
    assert p_typo["dividend_cash"] == pytest.approx(0.125)

    uid_pairs = pd.DataFrame(
        {
            "symbol": ["JSLL", "GICL"],
            "isin": ["INE0J5801029", "INE947T01022"],
            "isin9": ["INE0J5801", "INE947T01"],
            "security_uid": ["INE0J5801_JSLL", "INE947T01_GICL"],
            "dmax": pd.to_datetime(["2026-05-06", "2026-05-06"]),
        }
    )
    empty_ca = pd.DataFrame(columns=["symbol", "series", "isin", "ex_date", "subject"])
    mapped = map_ca_to_security_uid(empty_ca, uid_pairs)
    jsll = mapped[mapped["security_uid"] == "INE0J5801_JSLL"]
    gicl = mapped[mapped["security_uid"] == "INE947T01_GICL"]
    assert len(jsll) == 1
    assert jsll.iloc[0]["split_factor"] == pytest.approx(5.0)
    assert (gicl["split_factor"] * gicl["bonus_factor"]).prod() == pytest.approx(4.0)


def test_compute_multiweek_forward_returns_masks_demergers_and_large_gaps():
    # 5 sessions for S1: clean, clean, demerger on day 2, clean, clean
    # 4 sessions for S2: clean, 30-day gap on day 2, clean, clean
    df = pd.DataFrame(
        {
            "security_uid": ["S1"] * 5 + ["S2"] * 4,
            "date": pd.to_datetime(
                [
                    "2026-01-01",
                    "2026-01-02",
                    "2026-01-05",
                    "2026-01-06",
                    "2026-01-07",
                    "2026-01-01",
                    "2026-01-02",
                    "2026-02-05",
                    "2026-02-06",
                ]
            ),
            "ret_total": [float("nan"), 0.02, -0.50, 0.03, 0.01, float("nan"), 0.05, 0.40, 0.01],
            "prev_trade_gap_days": [float("nan"), 1.0, 3.0, 1.0, 1.0, float("nan"), 1.0, 34.0, 1.0],
            "is_demerger_ex": [False, False, True, False, False, False, False, False, False],
            "is_rights_ex": [False] * 9,
        }
    )
    out = compute_multiweek_forward_returns(df, horizons=(2,), max_gap_days=21)
    s1 = out[out["security_uid"] == "S1"].reset_index(drop=True)
    # t=0 -> (t=1, t=2) crosses demerger at t=2 => NaN
    assert pd.isna(s1.loc[0, "fwd_ret_2d"])
    # t=1 -> (t=2, t=3) crosses demerger at t=2 => NaN
    assert pd.isna(s1.loc[1, "fwd_ret_2d"])
    # t=2 -> (t=3, t=4) both clean => (1.03 * 1.01) - 1
    assert s1.loc[2, "fwd_ret_2d"] == pytest.approx(1.03 * 1.01 - 1.0)

    s2 = out[out["security_uid"] == "S2"].reset_index(drop=True)
    # t=0 -> (t=1, t=2) crosses 34-day gap at t=2 => NaN
    assert pd.isna(s2.loc[0, "fwd_ret_2d"])
    # t=1 -> (t=2, t=3) crosses 34-day gap at t=2 => NaN
    assert pd.isna(s2.loc[1, "fwd_ret_2d"])
