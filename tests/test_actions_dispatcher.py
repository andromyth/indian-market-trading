from __future__ import annotations

from datetime import datetime

import pytest

import actions_dispatcher as dispatcher


def test_resolve_workflow_accepts_stage_and_allowlisted_filename():
    assert dispatcher.resolve_workflow({"stage": "2"}) == "compile_nse_predictions_pipeline.yml"
    assert (
        dispatcher.resolve_workflow({"workflow": "daily_snapshot_backfill_pipeline.yml"})
        == "daily_snapshot_backfill_pipeline.yml"
    )
    assert dispatcher.resolve_workflow({"stage": 3}) == "model_retraining_pipeline.yml"


@pytest.mark.parametrize("payload", [{}, {"stage": "4"}, {"workflow": "deploy_everything.yml"}])
def test_resolve_workflow_rejects_unknown_or_unsafe_target(payload):
    with pytest.raises(ValueError):
        dispatcher.resolve_workflow(payload)


def test_ist_close_cutoff_uses_1530_ist_and_previous_day_before_close():
    before = datetime(2026, 12, 3, 9, 0, tzinfo=dispatcher.IST)
    after = datetime(2026, 12, 3, 17, 2, tzinfo=dispatcher.IST)
    assert dispatcher.ist_close_cutoff(before) == "2026-12-02T10:00:00Z"
    assert dispatcher.ist_close_cutoff(after) == "2026-12-03T10:00:00Z"


def test_already_succeeded_ignores_failures_and_older_runs():
    cutoff = "2026-12-03T10:00:00Z"
    runs = {
        "workflow_runs": [
            {"created_at": "2026-12-02T11:00:00Z", "conclusion": "success"},
            {"created_at": "2026-12-03T10:30:00Z", "conclusion": "failure"},
        ]
    }
    assert dispatcher.already_succeeded(runs, cutoff) is False
    runs["workflow_runs"].append({"created_at": "2026-12-03T11:32:00Z", "conclusion": "success"})
    assert dispatcher.already_succeeded(runs, cutoff) is True
