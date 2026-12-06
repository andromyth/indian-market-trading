import pandas as pd

from data_fetcher import _normalize_historical_frame


def test_normalizer_accepts_official_nse_security_history_schema():
    dates = pd.to_datetime(["2026-09-01", "2026-09-02"])
    raw = pd.DataFrame(
        {
            "Symbol": ["SBIN", "SBIN"],
            "Series": ["EQ", "EQ"],
            "Prev Close": [1060.0, 1034.5],
            "Open Price": [1051.3, 1026.0],
            "High Price": [1051.3, 1035.3],
            "Low Price": [1027.1, 1017.3],
            # Deliberately differ so the test proves Close Price takes precedence.
            "Last Price": [1034.0, 1020.0],
            "Close Price": [1034.5, 1020.9],
            "Total Traded Quantity": [7605132, 13843678],
        },
        index=dates,
    )

    result = _normalize_historical_frame(raw)

    assert len(result) == 2
    assert result["Open"].tolist() == [1051.3, 1026.0]
    assert result["High"].tolist() == [1051.3, 1035.3]
    assert result["Low"].tolist() == [1027.1, 1017.3]
    assert result["Close"].tolist() == [1034.5, 1020.9]
    assert result["Volume"].tolist() == [7605132, 13843678]


def test_normalizer_still_uses_last_price_when_close_price_absent():
    raw = pd.DataFrame(
        {
            "Open Price": [100.0],
            "High Price": [102.0],
            "Low Price": [99.0],
            "Last Price": [101.0],
            "Total Traded Quantity": [123456],
        },
        index=pd.to_datetime(["2026-09-01"]),
    )

    result = _normalize_historical_frame(raw)

    assert len(result) == 1
    assert result["Close"].iloc[0] == 101.0
    assert result["Volume"].iloc[0] == 123456


def test_nse_equity_history_does_not_produce_duplicate_symbol_columns():
    from nse_data_layer import normalize_equity_history
    import ui_charts

    dates = pd.date_range("2026-11-01", periods=12, freq="B").strftime("%d-%b-%Y").tolist()
    raw = pd.DataFrame(
        {
            "Symbol": ["SBIN"] * 12,
            "Series": ["EQ"] * 12,
            "Date": dates,
            "Open Price": [100.0 + i for i in range(12)],
            "High Price": [103.0 + i for i in range(12)],
            "Low Price": [98.0 + i for i in range(12)],
            "Close Price": [101.0 + i for i in range(12)],
        }
    )

    nse_norm = normalize_equity_history(raw, "SBIN")
    assert [str(c).lower() for c in nse_norm.columns].count("symbol") == 1

    df_norm = _normalize_historical_frame(nse_norm.set_index("date"))
    assert [str(c).lower() for c in df_norm.columns].count("symbol") == 1

    chart = ui_charts.build_delivery_candlestick_forecast_chart(df_norm, None)
    assert chart is not None
    assert "layer" in chart.to_dict()


def test_nse_equity_history_preserves_iso_dates_without_dayfirst_inversion():
    from nse_data_layer import normalize_equity_history

    raw = pd.DataFrame(
        {
            "Symbol": ["SBIN", "SBIN"],
            "Series": ["EQ", "EQ"],
            "Date": ["2026-12-01", "2026-12-04"],
            "OPEN": [60.0, 62.0],
            "HIGH": [61.0, 63.0],
            "LOW": [59.0, 61.0],
            "CLOSE": [60.5, 62.36],
        }
    )

    out = normalize_equity_history(raw, "SBIN")
    assert [d.strftime("%Y-%m-%d") for d in out["date"]] == ["2026-12-01", "2026-12-04"]
