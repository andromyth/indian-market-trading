"""Offline regression checks for research submissions and provider precedence."""
import ast
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock


def test_research_watchlist_changes_only_on_submit():
    # Exercise the actual form and its handler without starting the whole dashboard.
    path = Path(__file__).with_name("app.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    form = next(node for node in ast.walk(tree) if isinstance(node, ast.With)
                and isinstance(node.items[0].context_expr, ast.Call)
                and ast.unparse(node.items[0].context_expr.func) == "st.sidebar.form"
                and any(isinstance(arg, ast.Constant) and arg.value == "watchlist_form"
                        for arg in node.items[0].context_expr.args))
    handler = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                   and ast.unparse(node.test) == "analyze_watchlist")
    code = compile(ast.Module(body=[form, handler], type_ignores=[]), str(path), "exec")
    st = MagicMock()
    st.session_state = {"active_watchlist": "TCS", "watchlist_revision": 3}
    st.text_area.return_value = " SBIN, , INFY "
    st.form_submit_button.side_effect = [False, True]
    exec(code, {"st": st})
    assert st.session_state == {"active_watchlist": "TCS", "watchlist_revision": 3}
    exec(code, {"st": st})
    assert st.session_state == {"active_watchlist": "SBIN, INFY", "watchlist_revision": 4}


def test_history_uses_cache_then_chart_then_yfinance(monkeypatch):
    import pandas as pd
    import data_fetcher as fetcher

    bars = pd.DataFrame({"Open": [100], "High": [102], "Low": [99], "Close": [101],
                         "Volume": [1000]}, index=pd.to_datetime(["2026-12-11 10:00"]))
    local = Mock(return_value=bars)
    chart = Mock(return_value=bars)
    backup = Mock()
    backup.download.return_value = bars
    monkeypatch.setattr(fetcher, "_local_persistent_history", local)
    monkeypatch.setattr(fetcher, "_yahoo_chart_history", chart)
    monkeypatch.setattr(fetcher, "indstocks_configured", lambda: False)
    monkeypatch.setattr(fetcher, "_dhan_configured", lambda: False)
    monkeypatch.setitem(sys.modules, "yfinance", backup)

    args = ("SBIN.NS", "5d", "5m")
    assert fetcher.get_historical(*args) is bars
    chart.assert_not_called()
    assert fetcher.get_historical(*args, force_refresh=True) is bars
    local.assert_called_once_with(*args)
    chart.assert_called_once_with(*args)
    backup.download.assert_not_called()

    chart.return_value = pd.DataFrame()
    result = fetcher.get_historical(*args, force_refresh=True)
    backup.download.assert_called_once()
    assert backup.download.call_args.kwargs["interval"] == "5m"
    assert result["Close"].iloc[0] == 101
    backup.download.side_effect = TimeoutError
    assert fetcher.get_historical(*args, force_refresh=True).empty


def test_source_diagnostics_handles_unavailable_provider(monkeypatch):
    import data_fetcher as fetcher

    monkeypatch.setattr(fetcher, "nse_last_diagnostic", lambda: {"status": "OK"})
    assert fetcher.source_diagnostics() == {"status": "OK"}
    monkeypatch.setattr(fetcher, "nse_last_diagnostic", None)
    assert fetcher.source_diagnostics() == {}
