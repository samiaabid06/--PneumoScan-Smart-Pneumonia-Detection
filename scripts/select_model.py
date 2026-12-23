"""Choose the model to deploy, using validation images only.

    python scripts/select_model.py

Validation scores are close to perfect for every fine-tuned network, partly because the
classes also differ in exposure, framing and resolution (scripts/check_shortcuts.py).
Candidates are therefore compared on the validation images plus altered copies of them
(pneumoscan/stress.py).

Rule: among configurations trained with at least three seeds, take the lowest mean log
loss on that stressed set, then the seed closest to the configuration's median. Taking
the median seed instead of the best one avoids rewarding a lucky run. Temperature,
threshold and uncertain band are fitted on the same stressed set.
"""

import _bootstrap  # noqa: F401
import argparse
import json
import sys
import tomllib

import numpy as np
import torch

from pneumoscan.calibration import DecisionRule, fit_decision_rule, log_loss, sigmoid
from pneumoscan.data import development_sets
from pneumoscan.metrics import ranking_metrics, threshold_metrics
from pneumoscan.model import INPUT_SIZE, load_checkpoint, save_checkpoint
from pneumoscan.paths import (
    CACHE_DIR, DATA_DIR, DEFAULT_CHECKPOINT, EXPERIMENTS_CONFIG, EXPERIMENTS_DIR, REPORTS_DIR,
)
from pneumoscan.stress import stress_variants
from pneumoscan.training import predict_logits

MIN_SEEDS = 3


def stress_scores(labels: np.ndarray, logits: dict[str, np.ndarray]) -> tuple[DecisionRule, dict]:
    """Fit one decision rule over all variants and score each variant with it."""
    rule = fit_decision_rule(np.tile(labels, len(logits)), np.concatenate(list(logits.values())))
    variants = {}
    for name, values in logits.items():
        scores = rule.scores(values)
        variants[name] = {**ranking_metrics(labels, values), "log_loss": log_loss(labels, sigmoid(values)),
                          **threshold_metrics(labels, scores, rule.threshold)}
    return rule, variants


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    runs: dict[str, list[dict]] = {}
    for path in sorted(EXPERIMENTS_DIR.glob("*/seed*/run.json")):
        record = json.loads(path.read_text())
        runs.setdefault(record["run"], []).append(record)
    candidates = {k: v for k, v in runs.items() if len(v) >= MIN_SEEDS}
    if not candidates:
        sys.exit(f"No configuration has {MIN_SEEDS} seeds yet. Run scripts/train.py first.")

    settings = tomllib.loads(EXPERIMENTS_CONFIG.read_text())["split"]
    inputs: dict[int, tuple[np.ndarray, dict]] = {}
    results: dict[str, dict[int, dict]] = {}
    for name, records in candidates.items():
        size = INPUT_SIZE[records[0]["config"]["architecture"]]
        if size not in inputs:
            validation = development_sets(DATA_DIR, CACHE_DIR, size, settings)[1]
            inputs[size] = validation.labels, stress_variants(validation.images)
        labels, images = inputs[size]
        results[name] = {}
        for record in records:
            seed = record["config"]["seed"]
            model = load_checkpoint(EXPERIMENTS_DIR / name / f"seed{seed}" / "checkpoint.pt", args.device).model
            logits = {variant: predict_logits(model, x) for variant, x in images.items()}
            rule, variants = stress_scores(labels, logits)
            # Uncalibrated log loss: the same yardstick for every candidate, nothing fitted.
            loss = float(np.mean([v["log_loss"] for v in variants.values()]))
            results[name][seed] = {"stress_log_loss": loss, "rule": rule, "variants": variants}

    means = {n: float(np.mean([r["stress_log_loss"] for r in rs.values()])) for n, rs in results.items()}
    name = min(means, key=means.get)
    chosen = results[name]
    middle = float(np.median([r["stress_log_loss"] for r in chosen.values()]))
    seed = min(chosen, key=lambda s: abs(chosen[s]["stress_log_loss"] - middle))

    source = EXPERIMENTS_DIR / name / f"seed{seed}"
    trained = load_checkpoint(source / "checkpoint.pt")
    save_checkpoint(DEFAULT_CHECKPOINT, trained.model, {**trained.metadata, **chosen[seed]["rule"].as_dict()})
    checkpoint = load_checkpoint(DEFAULT_CHECKPOINT)
    summary = {
        n: {"stress_log_loss": means[n],
            "stress_log_loss_std": float(np.std([r["stress_log_loss"] for r in rs.values()], ddof=1)),
            "variants": {v: {m: float(np.mean([r["variants"][v][m] for r in rs.values()]))
                             for m in ("roc_auc", "log_loss", "recall", "specificity")}
                         for v in next(iter(rs.values()))["variants"]}}
        for n, rs in results.items()
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "selection.json").write_text(json.dumps({
        "rule": "lowest mean log loss on stressed validation images over at least 3 seeds, then the median seed",
        "candidates": summary, "selected_run": name, "selected_seed": seed,
        "checkpoint_sha256": checkpoint.sha256,
        "record": next(r for r in candidates[name] if r["config"]["seed"] == seed),
        "history": json.loads((source / "history.json").read_text()),
    }, indent=2))
    for candidate, value in sorted(means.items(), key=lambda kv: kv[1]):
        worst = min(summary[candidate]["variants"].items(), key=lambda kv: kv[1]["roc_auc"])
        print(f"{candidate:24s} stress log loss {value:.4f} ± {summary[candidate]['stress_log_loss_std']:.4f}"
              f"  worst AUC {worst[1]['roc_auc']:.4f} ({worst[0]})")
    print(f"selected {name}, seed {seed} -> {DEFAULT_CHECKPOINT}\n{chosen[seed]['rule']}")


if __name__ == "__main__":
    main()
