"""Binary classification metrics. Pneumonia is the positive class."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score, classification_report, precision_recall_curve, roc_auc_score, roc_curve,
)


def confusion(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, int]:
    predicted, actual = scores >= threshold, labels == 1
    return {
        "tn": int((~predicted & ~actual).sum()),
        "fp": int((predicted & ~actual).sum()),
        "fn": int((~predicted & actual).sum()),
        "tp": int((predicted & actual).sum()),
    }


def threshold_metrics(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict[str, float]:
    c = confusion(labels, scores, threshold)

    def ratio(a: int, b: int) -> float:
        return a / b if b else 0.0

    recall = ratio(c["tp"], c["tp"] + c["fn"])
    specificity = ratio(c["tn"], c["tn"] + c["fp"])
    return {
        "accuracy": ratio(c["tp"] + c["tn"], len(labels)),
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": ratio(c["tp"], c["tp"] + c["fp"]),
        "recall": recall,
        "specificity": specificity,
        "f1": ratio(2 * c["tp"], 2 * c["tp"] + c["fp"] + c["fn"]),
    }


def ranking_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "roc_auc": float(roc_auc_score(labels, scores)),
        "pr_auc": float(average_precision_score(labels, scores)),
    }


def expected_calibration_error(labels: np.ndarray, scores: np.ndarray, bins: int = 10) -> float:
    """Average gap between mean score and observed pneumonia rate across score bins."""
    which = np.minimum((scores * bins).astype(int), bins - 1)
    return float(sum(
        (which == b).mean() * abs(scores[which == b].mean() - labels[which == b].mean())
        for b in np.unique(which)
    ))


def selective_metrics(
    labels: np.ndarray, scores: np.ndarray, threshold: float, band: tuple[float, float]
) -> dict[str, Any]:
    """Results when scores inside the uncertain band are withheld."""
    decided = ~is_uncertain(scores, band)
    result: dict[str, Any] = {
        "uncertain": int((~decided).sum()),
        "coverage": float(decided.mean()),
    }
    if decided.any():
        result.update(threshold_metrics(labels[decided], scores[decided], threshold))
    return result


def is_uncertain(scores, band: tuple[float, float]):
    """True strictly inside the band; an empty band (low == high) marks nothing."""
    return (scores > band[0]) & (scores < band[1])


def bootstrap_intervals(
    labels: np.ndarray, scores: np.ndarray, threshold: float, groups: np.ndarray,
    rounds: int = 2000, seed: int = 0, ranking: bool = True,
) -> dict[str, list[float]]:
    """95% percentile intervals from a patient-level (cluster) bootstrap.

    Each round draws whole patients with replacement, as many as there are, and keeps all
    images of each drawn patient. Images of one patient are not independent, so resampling
    single images would make the intervals too narrow. The threshold stays fixed.
    `ranking=False` skips the slower ROC-AUC and PR-AUC intervals.
    """
    rng = np.random.default_rng(seed)
    _, which = np.unique(groups, return_inverse=True)
    members = [np.flatnonzero(which == g) for g in range(which.max() + 1)]
    samples: dict[str, list[float]] = {}
    while rounds:
        index = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        if len(np.unique(labels[index])) < 2:
            continue
        rounds -= 1
        values = {
            **threshold_metrics(labels[index], scores[index], threshold),
            **(ranking_metrics(labels[index], scores[index]) if ranking else {}),
        }
        for name, value in values.items():
            samples.setdefault(name, []).append(value)
    return {k: [float(x) for x in np.percentile(v, [2.5, 97.5])] for k, v in samples.items()}


def full_report(
    labels: np.ndarray, scores: np.ndarray, threshold: float, band: tuple[float, float],
    groups: np.ndarray,
) -> dict[str, Any]:
    """Everything the evaluation report, plots and dashboard need for one split.

    `groups` holds one patient key per image, used only for the confidence intervals.
    """
    fpr, tpr, _ = roc_curve(labels, scores)
    precision, recall, _ = precision_recall_curve(labels, scores)
    keep = np.unique(np.linspace(0, len(recall) - 1, min(len(recall), 200)).astype(int))
    edges = np.linspace(0, 1, 11)

    def points(x: np.ndarray, y: np.ndarray) -> list[list[float]]:
        return [[round(float(a), 4), round(float(b), 4)] for a, b in zip(x, y)]

    return {
        "threshold": threshold,
        "uncertain_band": list(band),
        "counts": {"normal": int((labels == 0).sum()), "pneumonia": int((labels == 1).sum())},
        "metrics": {
            **threshold_metrics(labels, scores, threshold),
            **ranking_metrics(labels, scores),
            "brier": float(np.mean((scores - labels) ** 2)),
            "ece": expected_calibration_error(labels, scores),
        },
        "intervals_95": bootstrap_intervals(labels, scores, threshold, groups),
        "patients": len(np.unique(groups)),
        "selective": selective_metrics(labels, scores, threshold, band),
        "confusion_matrix": confusion(labels, scores, threshold),
        "per_class": classification_report(
            labels, scores >= threshold, target_names=["normal", "pneumonia"],
            output_dict=True, zero_division=0,
        ),
        "roc_curve": points(fpr, tpr),
        "pr_curve": points(recall[keep], precision[keep]),
        "score_histogram": {
            "bin_edges": [round(float(e), 1) for e in edges],
            "normal": np.histogram(scores[labels == 0], edges)[0].tolist(),
            "pneumonia": np.histogram(scores[labels == 1], edges)[0].tolist(),
        },
    }
