"""Tests for livecheck.metrics."""

import numpy as np
import pandas as pd
import pytest

from livecheck.metrics import (
    acer,
    apcer,
    bpcer,
    eer_threshold,
    error_rates_by_group,
    evaluate_split,
    false_match_rate,
    false_non_match_rate,
    roc_auc,
    summarize,
    threshold_at_fmr,
    wilson_interval,
)

LABELS = np.array([0, 0, 0, 0, 1, 1, 1, 1])  # 1 = spoof
SCORES = np.array([0.1, 0.2, 0.3, 0.7, 0.4, 0.6, 0.8, 0.9])  # higher = more likely spoof


def test_apcer_counts_spoofs_scored_below_threshold() -> None:
    assert apcer(LABELS, SCORES, threshold=0.5) == pytest.approx(1 / 4)


def test_bpcer_counts_live_scored_at_or_above_threshold() -> None:
    assert bpcer(LABELS, SCORES, threshold=0.5) == pytest.approx(1 / 4)
    assert bpcer(LABELS, SCORES, threshold=0.7) == pytest.approx(1 / 4)


def test_acer_is_mean_of_apcer_and_bpcer() -> None:
    assert acer(LABELS, SCORES, threshold=0.65) == pytest.approx((2 / 4 + 1 / 4) / 2)


def test_roc_auc_matches_pairwise_count() -> None:
    pairs = [(spoof, live) for spoof in SCORES[LABELS == 1] for live in SCORES[LABELS == 0]]
    expected = np.mean([1.0 if spoof > live else 0.5 if spoof == live else 0.0 for spoof, live in pairs])
    assert roc_auc(LABELS, SCORES) == pytest.approx(expected)


def test_roc_auc_is_one_for_perfect_and_half_for_constant_scores() -> None:
    assert roc_auc(LABELS, LABELS.astype(float)) == 1.0
    assert roc_auc(LABELS, np.full(len(LABELS), 0.5)) == 0.5


def test_eer_threshold_balances_the_two_errors() -> None:
    threshold = eer_threshold(LABELS, SCORES)
    assert apcer(LABELS, SCORES, threshold) == pytest.approx(bpcer(LABELS, SCORES, threshold))


def test_summarize_returns_all_metrics() -> None:
    assert set(summarize(LABELS, SCORES, 0.5)) == {"auc", "apcer", "bpcer", "acer", "threshold"}


def test_wilson_interval_contains_the_rate_and_stays_in_bounds() -> None:
    low, high = wilson_interval(5, 100)
    assert 0 < low < 0.05 < high < 1
    assert wilson_interval(0, 50)[0] == 0.0
    assert wilson_interval(50, 50)[1] == 1.0


def _example_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "is_spoof": LABELS,
            "score": SCORES,
            "spoof_type": ["live"] * 4 + ["photo", "photo", "pad", "pad"],
        }
    )


def test_error_rates_by_group_uses_apcer_for_spoofs_and_bpcer_for_live() -> None:
    by_type = error_rates_by_group(_example_table(), "spoof_type", threshold=0.5).set_index("spoof_type")
    assert by_type.loc["photo", "metric"] == "APCER" and by_type.loc["photo", "rate"] == 0.5
    assert by_type.loc["pad", "rate"] == 0.0
    assert by_type.loc["live", "metric"] == "BPCER" and by_type.loc["live", "rate"] == 0.25


def test_evaluate_split_reports_worst_attack() -> None:
    result = evaluate_split(_example_table(), threshold=0.5)
    assert result["worst_attack"] == "photo"
    assert result["apcer_max"] == 0.5


def test_false_match_and_non_match_rates() -> None:
    assert false_match_rate(np.array([0.1, 0.2, 0.5, 0.9]), threshold=0.5) == 0.5
    assert false_non_match_rate(np.array([0.3, 0.6, 0.8, 0.9]), threshold=0.5) == 0.25


def test_threshold_at_fmr_keeps_false_matches_within_target() -> None:
    impostors = np.random.default_rng(0).normal(size=10_000)
    for target in (0.1, 0.01, 0.001):
        threshold = threshold_at_fmr(impostors, target)
        assert false_match_rate(impostors, threshold) <= target
        assert false_match_rate(impostors, threshold - 1e-3) > target - 1e-4
