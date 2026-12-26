"""Tests for livecheck.reporting (skipped where matplotlib isn't installed)."""

import pandas as pd
import pytest

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")  # draw without a screen

from livecheck.reporting import misclassified, plot_score_distributions  # noqa: E402


def example_table() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "spoof_type": ["live", "live", "live", "photo", "photo", "pad"],
            "is_spoof": [0, 0, 0, 1, 1, 1],
            "score": [0.001, 0.02, 0.9, 0.99, 0.01, 0.0],
        }
    )


def test_misclassified_finds_both_error_kinds_most_confident_first() -> None:
    errors = misclassified(example_table(), threshold=0.05)
    assert errors["error"].tolist() == ["rejected_live", "missed_spoof", "missed_spoof"]
    assert errors["score"].tolist() == [0.9, 0.0, 0.01]


def test_plot_has_one_row_per_group_with_live_first() -> None:
    fig = plot_score_distributions(example_table(), threshold=0.05, title="test")
    labels = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]
    assert labels == ["live", "pad", "photo"]
