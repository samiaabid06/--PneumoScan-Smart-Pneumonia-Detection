"""Run experiments from configs/experiments.toml and record them under experiments/.

    python scripts/train.py --run resnet18 --seeds 1 2 3
    python scripts/train.py --run resnet18_baseline resnet18_sgd
    python scripts/train.py --summarise

The test set is never read here.
"""

import _bootstrap  # noqa: F401
import argparse
import hashlib
import json
import platform
import sys
import time
import tomllib
from dataclasses import asdict
from datetime import datetime, timezone

import numpy as np
import torch
import torchvision

from pneumoscan.calibration import fit_decision_rule, log_loss
from pneumoscan.data import Split, development_sets
from pneumoscan.metrics import ranking_metrics, threshold_metrics
from pneumoscan.model import INPUT_SIZE, build_model, count_parameters, save_checkpoint
from pneumoscan.paths import CACHE_DIR, DATA_DIR, EXPERIMENTS_CONFIG, EXPERIMENTS_DIR
from pneumoscan.training import TrainConfig, predict_logits, seed_everything, train, weight_change


def fingerprint(names: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()[:16]


def run_one(name: str, config: TrainConfig, sets: tuple[Split, Split], split: dict, device: str):
    train_set, val_set = sets
    out = EXPERIMENTS_DIR / name / f"seed{config.seed}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"=== {name}, seed {config.seed}, {device}", flush=True)
    started = time.perf_counter()
    model, history = train(train_set, val_set, config, device, log=lambda m: print(m, flush=True))
    seconds = time.perf_counter() - started

    # Rebuilding with the same seed gives the exact starting weights to compare against.
    seed_everything(config.seed)
    start = build_model(config.architecture, config.pretrained, config.dropout).state_dict()
    change = weight_change(model, start)

    logits = predict_logits(model, val_set.images)
    rule = fit_decision_rule(val_set.labels, logits)
    scores = rule.scores(logits)
    best = min(history, key=lambda row: row["val_loss"])
    validation = {
        **ranking_metrics(val_set.labels, logits),
        **threshold_metrics(val_set.labels, scores, rule.threshold),
        "loss": best["val_loss"],
        "log_loss": log_loss(val_set.labels, scores),
    }
    record = {
        "run": name,
        "config": asdict(config),
        "best_epoch": best["epoch"],
        "best_stage": best["stage"],
        "relative_weight_change": change,
        "epochs_run": len(history),
        "training_seconds": round(seconds),
        "parameters": count_parameters(model),
        "decision_rule": rule.as_dict(),
        "validation": validation,
        "data": {
            "split": split,
            "train_images": len(train_set), "validation_images": len(val_set),
            "train_normal": int((train_set.labels == 0).sum()),
            "train_fingerprint": fingerprint(train_set.names),
            "validation_fingerprint": fingerprint(val_set.names),
        },
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        },
        "finished": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (out / "run.json").write_text(json.dumps(record, indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))
    save_checkpoint(out / "checkpoint.pt", model, {
        "architecture": config.architecture, "run": name, "seed": config.seed,
        "best_epoch": best["epoch"], "best_stage": best["stage"], **rule.as_dict(),
    })
    print(f"val AUC {validation['roc_auc']:.4f}  saved to {out}", flush=True)


def summarise() -> None:
    grouped: dict[str, list[dict]] = {}
    for path in sorted(EXPERIMENTS_DIR.glob("*/seed*/run.json")):
        record = json.loads(path.read_text())
        grouped.setdefault(record["run"], []).append(record)
    if not grouped:
        sys.exit("No runs found. Train something first.")
    rows = []
    for name, runs in grouped.items():
        row = {
            "run": name, "architecture": runs[0]["config"]["architecture"],
            "parameters": runs[0]["parameters"], "seeds": [r["config"]["seed"] for r in runs],
            "mean_training_seconds": float(np.mean([r["training_seconds"] for r in runs])),
        }
        for metric in (
            "roc_auc", "pr_auc", "log_loss", "accuracy", "balanced_accuracy",
            "precision", "recall", "specificity", "f1",
        ):
            values = [r["validation"][metric] for r in runs]
            row[metric] = float(np.mean(values))
            row[f"{metric}_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        rows.append(row)
    rows.sort(key=lambda r: r["log_loss"])
    (EXPERIMENTS_DIR / "summary.json").write_text(json.dumps(rows, indent=2))
    for r in rows:
        spread = f"±{r['roc_auc_std']:.4f}" if r["roc_auc_std"] is not None else "       "
        print(f"{r['run']:26s} n={len(r['seeds'])}  val AUC {r['roc_auc']:.4f} {spread}  "
              f"log loss {r['log_loss']:.4f}  balanced acc {r['balanced_accuracy']:.4f}")


def main() -> None:
    settings = tomllib.loads(EXPERIMENTS_CONFIG.read_text())
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--run", nargs="+", choices=settings["runs"], default=[])
    parser.add_argument("--seeds", type=int, nargs="+", default=[1])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--summarise", action="store_true")
    args = parser.parse_args()
    if not args.run and not args.summarise:
        parser.error("give --run and/or --summarise")

    pools: dict[int, tuple[Split, Split]] = {}
    for name in args.run:
        values = {**settings["defaults"], **settings["runs"][name]}
        size = INPUT_SIZE[values["architecture"]]
        if size not in pools:
            pools.clear()
            pools[size] = development_sets(DATA_DIR, CACHE_DIR, size, settings["split"])
        for seed in args.seeds:
            if args.skip_existing and (EXPERIMENTS_DIR / name / f"seed{seed}" / "run.json").exists():
                continue
            run_one(name, TrainConfig(seed=seed, **values), pools[size], settings["split"], args.device)
    if args.summarise:
        summarise()


if __name__ == "__main__":
    main()
