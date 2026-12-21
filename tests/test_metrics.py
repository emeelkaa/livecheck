"""Tests for livecheck.metrics."""

import numpy as np
import pytest

from livecheck.metrics import acer, apcer, bpcer, eer_threshold, roc_auc, summarize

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
