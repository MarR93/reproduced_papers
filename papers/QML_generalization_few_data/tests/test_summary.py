"""Sweep aggregation and predeclared selection."""

from __future__ import annotations

import math

import pytest
from lib.summary import aggregate_runs, select_candidates


def _metrics(loss, success):
    return {"final": {"validation_loss": loss, "success": success, "confusion": [[1]]}}


def test_aggregate_runs_mean_std_and_booleans():
    summary = aggregate_runs({0: _metrics(0.1, True), 1: _metrics(0.3, False)})
    assert summary["validation_loss"]["mean"] == pytest.approx(0.2)
    assert summary["validation_loss"]["std"] == pytest.approx(math.sqrt(0.02))
    assert summary["success"]["values"] == [1.0, 0.0]
    assert "confusion" not in summary


def test_aggregate_runs_rejects_non_finite():
    with pytest.raises(ValueError, match="Non-finite"):
        aggregate_runs({0: _metrics(float("nan"), True)})


def test_select_candidates_reports_ties():
    aggregates = {
        "a": aggregate_runs({0: _metrics(0.100, True)}),
        "b": aggregate_runs({0: _metrics(0.104, True)}),
        "c": aggregate_runs({0: _metrics(0.200, True)}),
    }
    assert select_candidates(aggregates, "validation_loss", "min", 0.005) == ["a", "b"]
    assert select_candidates(aggregates, "validation_loss", "min", 0.0) == ["a"]
