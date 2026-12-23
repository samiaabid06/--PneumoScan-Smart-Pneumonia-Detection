import json

import numpy as np
import pytest

from pneumoscan.calibration import fit_decision_rule, sigmoid
from pneumoscan.metrics import bootstrap_intervals, full_report, threshold_metrics


def test_threshold_metrics_by_hand():
    labels = np.array([1, 1, 1, 1, 0, 0])
    scores = np.array([0.9, 0.8, 0.7, 0.2, 0.6, 0.1])
    m = threshold_metrics(labels, scores, 0.5)
    assert m["recall"] == m["precision"] == m["f1"] == 0.75
    assert m["specificity"] == 0.5 and m["accuracy"] == pytest.approx(4 / 6)


def test_decision_rule_fixes_overconfidence_and_covers_one_half():
    rng = np.random.default_rng(0)
    true = rng.normal(0, 2, 4000)
    labels = (rng.random(4000) < sigmoid(true)).astype(int)
    rule = fit_decision_rule(labels, true * 3)  # three times too confident
    assert rule.temperature == pytest.approx(3, rel=0.15)
    low, high = rule.uncertain_band
    assert low <= rule.threshold <= high and low <= 0.5 <= high


def test_full_report_can_be_saved_as_json():
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, 200)
    scores = np.clip(labels * 0.4 + rng.random(200) * 0.6, 0, 1)
    report = json.loads(json.dumps(full_report(labels, scores, 0.5, (0.4, 0.6), np.arange(200))))
    c = report["confusion_matrix"]
    assert sum(c.values()) == 200
    low, high = report["intervals_95"]["roc_auc"]
    assert low <= report["metrics"]["roc_auc"] <= high


def test_intervals_treat_copies_of_one_patient_as_one_sample():
    rng = np.random.default_rng(0)
    labels = np.tile([0, 1], 50)
    scores = np.clip(labels * 0.3 + rng.random(100) * 0.7, 0, 1)
    patients = np.arange(100)

    def width(*arrays):
        low, high = bootstrap_intervals(arrays[0], arrays[1], 0.5, arrays[2], rounds=400)["accuracy"]
        return high - low

    single = width(labels, scores, patients)
    copied = np.tile(labels, 8), np.tile(scores, 8)
    assert width(*copied, np.tile(patients, 8)) == pytest.approx(single, abs=1e-9)
    assert width(*copied, np.arange(800)) < single / 2  # what ignoring patients would claim
