"""Anti-spoofing metrics (ISO/IEC 30107-3): APCER, BPCER, ACER, plus ROC-AUC and the EER threshold.

Convention: label 1 = spoof (attack), 0 = live (bona fide); a higher score means "more likely spoof",
and a sample is called spoof when score >= threshold.
"""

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
