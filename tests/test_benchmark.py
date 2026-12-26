"""Tests for livecheck.benchmark."""

import pytest

from livecheck.benchmark import measure_ms, summarize_ms


def test_summarize_ms_reports_median_percentile_and_mean() -> None:
    summary = summarize_ms([1.0, 2.0, 3.0, 4.0, 100.0])
    assert summary["p50_ms"] == 3.0
    assert summary["mean_ms"] == pytest.approx(22.0)
    assert 4.0 < summary["p95_ms"] <= 100.0
    assert summary["runs"] == 5


def test_measure_ms_warms_up_then_times_each_run() -> None:
    calls = []
    summary = measure_ms(lambda: calls.append(1), runs=7, warmup=3)
    assert len(calls) == 10 and summary["runs"] == 7
    assert summary["p50_ms"] >= 0
