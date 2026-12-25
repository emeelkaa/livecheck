"""Anti-spoofing metrics (ISO/IEC 30107-3): APCER, BPCER, ACER, plus ROC-AUC and the EER threshold.

Convention: label 1 = spoof (attack), 0 = live (bona fide); a higher score means "more likely spoof",
and a sample is called spoof when score >= threshold.
"""
import math

import numpy as np
import pandas as pd


def apcer(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Attack Presentation Classification Error Rate: share of spoofs accepted as live."""
    spoof_scores = scores[labels == 1]
    return float(np.mean(spoof_scores < threshold))


def bpcer(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Bona fide Presentation Classification Error Rate: share of live faces rejected as spoof."""
    live_scores = scores[labels == 0]
    return float(np.mean(live_scores >= threshold))


def acer(labels: np.ndarray, scores: np.ndarray, threshold: float) -> float:
    """Average Classification Error Rate: mean of APCER and BPCER."""
    return (apcer(labels, scores, threshold) + bpcer(labels, scores, threshold)) / 2


def roc_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    """Area under the ROC curve, via the rank formula (ties count as half)."""
    is_spoof = labels == 1
    n_spoof = int(is_spoof.sum())
    n_live = len(labels) - n_spoof
    ranks = pd.Series(scores).rank(method="average").to_numpy()
    return float((ranks[is_spoof].sum() - n_spoof * (n_spoof + 1) / 2) / (n_spoof * n_live))


def eer_threshold(labels: np.ndarray, scores: np.ndarray) -> float:
    """Threshold where APCER and BPCER are closest (the equal error rate point)."""
    spoof_sorted = np.sort(scores[labels == 1])
    live_sorted = np.sort(scores[labels == 0])
    candidates = np.unique(scores)
    apcers = np.searchsorted(spoof_sorted, candidates, side="left") / len(spoof_sorted)
    bpcers = 1 - np.searchsorted(live_sorted, candidates, side="left") / len(live_sorted)
    return float(candidates[np.argmin(np.abs(apcers - bpcers))])


def summarize(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    """AUC plus APCER, BPCER and ACER at one threshold."""
    return {
        "auc": roc_auc(labels, scores),
        "apcer": apcer(labels, scores, threshold),
        "bpcer": bpcer(labels, scores, threshold),
        "acer": acer(labels, scores, threshold),
        "threshold": threshold,
    }


def wilson_interval(errors: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for an error rate (Wilson score interval; stays sensible near 0 and 1)."""
    if n == 0:
        return math.nan, math.nan
    rate = errors / n
    denominator = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denominator
    half_width = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denominator
    return max(0.0, center - half_width), min(1.0, center + half_width)


def error_rates_by_group(table: pd.DataFrame, group_col: str, threshold: float) -> pd.DataFrame:
    """Error rate per group with 95% intervals: APCER for spoof groups, BPCER for live groups.

    Expects columns 'is_spoof', 'score' and group_col. Sorted from the worst group down.
    """
    is_spoof = table["is_spoof"].to_numpy() == 1
    scores = table["score"].to_numpy()
    is_error = np.where(is_spoof, scores < threshold, scores >= threshold)
    rows = []
    for group, part in table.assign(is_error=is_error).groupby(group_col):
        n_errors, n = int(part["is_error"].sum()), len(part)
        ci_low, ci_high = wilson_interval(n_errors, n)
        spoof_share = part["is_spoof"].mean()
        metric = "APCER" if spoof_share == 1 else "BPCER" if spoof_share == 0 else "mixed"
        rows.append(
            {
                group_col: group,
                "metric": metric,
                "n": n,
                "errors": n_errors,
                "rate": n_errors / n,
                "ci_low": ci_low,
                "ci_high": ci_high,
            }
        )
    return pd.DataFrame(rows).sort_values("rate", ascending=False, ignore_index=True)


def evaluate_split(table: pd.DataFrame, threshold: float) -> dict[str, float | str]:
    """Overall metrics at one threshold, plus the worst spoof type (APCER_max, as ISO/IEC 30107-3 reports)."""
    labels = table["is_spoof"].to_numpy()
    scores = table["score"].to_numpy()
    by_type = error_rates_by_group(table[labels == 1], "spoof_type", threshold)
    return {
        **summarize(labels, scores, threshold),
        "apcer_max": float(by_type["rate"].iloc[0]),
        "worst_attack": str(by_type["spoof_type"].iloc[0]),
    }


# ---------------------------------------------------------------- face verification (same person or not)


def false_match_rate(impostor_scores: np.ndarray, threshold: float) -> float:
    """Share of different-person pairs wrongly accepted as the same person (score >= threshold)."""
    return float(np.mean(np.asarray(impostor_scores) >= threshold))


def false_non_match_rate(genuine_scores: np.ndarray, threshold: float) -> float:
    """Share of same-person pairs wrongly rejected (score < threshold)."""
    return float(np.mean(np.asarray(genuine_scores) < threshold))


def threshold_at_fmr(impostor_scores: np.ndarray, target_fmr: float) -> float:
    """Lowest threshold whose false match rate is at most target_fmr."""
    descending = np.sort(np.asarray(impostor_scores, dtype=np.float64))[::-1]
    allowed = int(np.floor(target_fmr * len(descending)))
    return float(np.nextafter(descending[allowed], np.inf))
