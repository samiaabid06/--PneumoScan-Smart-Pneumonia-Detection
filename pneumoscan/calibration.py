"""Turns logits into scores and decisions. Everything is fitted on validation data only."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import roc_curve


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


@dataclass(frozen=True)
class DecisionRule:
    """Temperature scaling, a decision threshold and an uncertain band around it."""

    temperature: float
    threshold: float
    uncertain_band: tuple[float, float]

    def scores(self, logits: np.ndarray) -> np.ndarray:
        return sigmoid(np.asarray(logits) / self.temperature)

    def as_dict(self) -> dict:
        return {**asdict(self), "uncertain_band": list(self.uncertain_band)}


def log_loss(labels: np.ndarray, scores: np.ndarray) -> float:
    s = np.clip(scores, 1e-7, 1 - 1e-7)
    return float(-np.mean(labels * np.log(s) + (1 - labels) * np.log(1 - s)))


def fit_decision_rule(labels: np.ndarray, logits: np.ndarray, target: float = 0.99) -> DecisionRule:
    """Fit all three parts.

    Temperature minimises log loss. The threshold maximises sensitivity +
    specificity. The band runs between the scores that reach `target`
    sensitivity and `target` specificity: inside it, no single cut-off gives both.
    It always covers 0.5, so a confident result never contradicts its probability.
    """
    fit = minimize_scalar(
        lambda t: log_loss(labels, sigmoid(logits / np.exp(t))), bounds=(-3, 3), method="bounded"
    )
    temperature = float(np.exp(fit.x))
    scores = sigmoid(logits / temperature)
    fpr, tpr, cuts = roc_curve(labels, scores, drop_intermediate=False)
    cuts = np.clip(cuts, 0, 1)
    threshold = float(cuts[np.argmax(tpr - fpr)])
    sensitive = float(cuts[np.argmax(tpr >= target)])
    specific = float(cuts[len(fpr) - 1 - np.argmax((1 - fpr)[::-1] >= target)])
    edges = (sensitive, specific, threshold, 0.5)
    low, high = min(edges), max(edges)
    return DecisionRule(temperature, threshold, (low, high))
