"""Failure analysis and README figures. Figures show scores only, never face images (dataset terms)."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROBABILITY_FLOOR = 1e-6  # keeps 0 and 1 drawable on a logit axis
AXIS_TICKS = [1e-5, 1e-3, 0.1, 0.5, 0.9, 0.999, 0.99999]


def misclassified(table: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Wrong decisions at a threshold: missed spoofs (accepted as live) and rejected live faces.

    Expects 'is_spoof' and 'score' columns. Adds 'error' and 'margin' (distance from the threshold in
    log-odds); the most confident mistakes come first.
    """
    is_spoof = table["is_spoof"] == 1
    missed_spoof = is_spoof & (table["score"] < threshold)
    rejected_live = ~is_spoof & (table["score"] >= threshold)
    errors = table[missed_spoof | rejected_live].copy()
    errors["error"] = np.where(errors["is_spoof"] == 1, "missed_spoof", "rejected_live")
    errors["margin"] = (logit(errors["score"]) - logit(threshold)).abs()  # same scale as the figure's axis
    return errors.sort_values("margin", ascending=False, ignore_index=True)


def logit(probability: float | pd.Series) -> float | pd.Series:
    """Log-odds of a probability (clipped away from 0 and 1), so distances near 0 and near 1 are comparable."""
    clipped = np.clip(probability, PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    return np.log(clipped / (1 - clipped))


def plot_score_distributions(table: pd.DataFrame, threshold: float, title: str) -> plt.Figure:
    """One row of dots per spoof type (live at the top), spoof probability on a logit axis, threshold as a line."""
    groups = ["live"] + sorted(set(table["spoof_type"]) - {"live"})
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(groups) + 1.5))
    rng = np.random.default_rng(0)
    for row, group in enumerate(groups):
        scores = table.loc[table["spoof_type"] == group, "score"].clip(PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
        is_error = scores >= threshold if group == "live" else scores < threshold
        jitter = rng.uniform(-0.25, 0.25, size=len(scores))
        ax.scatter(scores[~is_error], row + jitter[~is_error], s=6, alpha=0.35, color="tab:blue")
        ax.scatter(scores[is_error], row + jitter[is_error], s=14, color="tab:red")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1, label=f"threshold {threshold:.4f}")
    ax.set_xscale("logit")
    ax.set_xlim(PROBABILITY_FLOOR, 1 - PROBABILITY_FLOOR)
    ax.set_xticks(AXIS_TICKS, [f"{tick:g}" for tick in AXIS_TICKS])
    ax.minorticks_off()
    ax.set_yticks(range(len(groups)), groups)
    ax.invert_yaxis()
    ax.set_xlabel("spoof probability (logit scale)", labelpad=2)
    ax.set_title(title)
    ax.scatter([], [], s=14, color="tab:red", label="wrong decision")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig
