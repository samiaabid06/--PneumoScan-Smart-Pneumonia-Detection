"""Evaluate the selected model and write reports/evaluation/.

    python scripts/evaluate.py

Run this once, after scripts/select_model.py. It is the only script that scores a
network on the test set, and nothing it reports is used to choose a model or a
threshold. It stops if an evaluation already exists: see --repeat.
"""

import _bootstrap  # noqa: F401
import argparse
import json
import statistics
import tomllib
import time

import numpy as np
import torch

from pneumoscan.calibration import DecisionRule, sigmoid
from pneumoscan.data import Split, development_sets, load_cached, patient_group
from pneumoscan.explain import describe_regions, grad_cam, overlay
from pneumoscan.metrics import (
    bootstrap_intervals, full_report, is_uncertain, ranking_metrics, threshold_metrics,
)
from pneumoscan.model import DISPLAY_NAME, INPUT_SIZE, build_model, count_parameters, load_checkpoint
from pneumoscan.paths import (
    CACHE_DIR, DATA_DIR, DEFAULT_CHECKPOINT, EXPERIMENTS_CONFIG, EXPERIMENTS_DIR,
    ORIGINAL_CHECKPOINT, REPORTS_DIR,
)
from pneumoscan.plotting import BLUES, MUTED, NORMAL, PNEUMONIA, plt, save
from pneumoscan.preprocessing import to_batch
from pneumoscan.stress import stress_variants
from pneumoscan.training import predict_logits

OUT = REPORTS_DIR / "evaluation"
ARCHITECTURE_COLOURS = {
    "resnet18": "#257de0", "efficientnet_b0": "#00a383", "resnet50": "#8a5cd6", "simple_cnn": "#8c8c8c",
}


def validation_set(size: int) -> Split:
    settings = tomllib.loads(EXPERIMENTS_CONFIG.read_text())["split"]
    return development_sets(DATA_DIR, CACHE_DIR, size, settings)[1]


def cpu_latency(architecture: str, rounds: int = 15) -> float:
    """Median milliseconds for one image on the CPU."""
    model = build_model(architecture).eval()
    batch = to_batch(np.zeros((1, INPUT_SIZE[architecture], INPUT_SIZE[architecture]), np.uint8))
    times = []
    with torch.inference_mode():
        for i in range(rounds + 3):
            started = time.perf_counter()
            model(batch)
            if i >= 3:  # warm-up
                times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times)


def comparison(candidates: dict) -> list[dict]:
    """One row per candidate: validation and stress means over seeds, size and CPU speed."""
    summary = json.loads((EXPERIMENTS_DIR / "summary.json").read_text())
    rows = []
    for row in summary:
        if row["run"] not in candidates:
            continue
        architecture = row["architecture"]
        rows.append({
            **row, "name": DISPLAY_NAME[architecture],
            "stress_log_loss": candidates[row["run"]]["stress_log_loss"],
            "stress_log_loss_std": candidates[row["run"]]["stress_log_loss_std"],
            "stress_worst_roc_auc": min(v["roc_auc"] for v in candidates[row["run"]]["variants"].values()),
            "size_mb": row["parameters"] * 4 / 1e6,  # 32-bit weights
            "cpu_ms": cpu_latency(architecture),
        })
    return sorted(rows, key=lambda r: r["stress_log_loss"])


def patients(data: Split) -> np.ndarray:
    return np.array([patient_group(name) for name in data.names])


def stress_report(model, validation: Split, rule: DecisionRule) -> dict:
    """Results on each altered copy of the validation set, never pooled into one sample.

    All copies show the same patients, so each row has the sample size of the original set.
    """
    result = {}
    for name, images in stress_variants(validation.images).items():
        scores = rule.scores(predict_logits(model, images))
        result[name] = {
            "metrics": {**threshold_metrics(validation.labels, scores, rule.threshold),
                        **ranking_metrics(validation.labels, scores)},
            "intervals_95": bootstrap_intervals(
                validation.labels, scores, rule.threshold, patients(validation), ranking=False),
            "uncertain": int(is_uncertain(scores, rule.uncertain_band).sum()),
        }
    return result


def heatmap_location(model, validation: Split, rule: DecisionRule) -> dict:
    """How much of each Grad-CAM heatmap lies in the outer 10% frame of the picture.

    The lungs rarely reach that frame, which covers 36% of the area. A share near or above
    36% therefore means that the evidence is not concentrated on the lungs.
    """
    device = next(model.parameters()).device
    predicted = rule.scores(predict_logits(model, validation.images)) >= rule.threshold
    regions = [describe_regions(grad_cam(model, to_batch(validation.images[i:i + 1], device), bool(positive))[0])
               for i, positive in enumerate(predicted)]
    share = np.array([region["edge_share"] for region in regions])
    return {
        name: {"images": int(mask.sum()), "median_edge_share": float(np.median(share[mask])),
               "above_uniform": float((share[mask] > 0.36).mean()),
               "edge_warnings": float(np.mean([regions[i]["edge_warning"] for i in np.flatnonzero(mask)]))}
        for name, mask in (("normal", ~predicted), ("pneumonia", predicted))
    }


def error_analysis(test: Split, scores: np.ndarray, rule: DecisionRule) -> dict:
    predicted = scores >= rule.threshold
    uncertain = is_uncertain(scores, rule.uncertain_band)
    subtype = np.array(["virus" if "_virus_" in n else "bacteria" if "_bacteria_" in n else "normal"
                        for n in test.names])
    wrong = np.flatnonzero(predicted != (test.labels == 1))
    order = wrong[np.argsort(-np.abs(scores[wrong] - rule.threshold))]
    return {
        "false_positives": int((test.labels[wrong] == 0).sum()),
        "false_negatives": int((test.labels[wrong] == 1).sum()),
        "errors_flagged_uncertain": int(uncertain[wrong].sum()),
        "missed_by_subtype": {
            kind: {"missed": int((subtype[wrong] == kind).sum()), "total": int((subtype == kind).sum())}
            for kind in ("bacteria", "virus")
        },
        "errors": [{"image": test.names[i], "truth": "PNEUMONIA" if test.labels[i] else "NORMAL",
                    "pneumonia_probability": round(float(scores[i]), 4),
                    "uncertain": bool(uncertain[i])} for i in order],
    }


def plot_history(history: list[dict], title: str) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    epochs = [r["epoch"] for r in history]
    best = min(history, key=lambda r: r["val_loss"])
    switch = next((r["epoch"] - 0.5 for r in history if r["stage"] == 2), None)
    for axis, key in zip(axes, ("loss", "accuracy")):
        axis.plot(epochs, [r[f"train_{key}"] for r in history], color=NORMAL, label="Training")
        axis.plot(epochs, [r[f"val_{key}"] for r in history], color=PNEUMONIA, label="Validation")
        axis.plot(best["epoch"], best[f"val_{key}"], "o", color=PNEUMONIA, markeredgecolor="white",
                  markersize=9, label="Selected epoch")
        if switch:
            axis.axvline(switch, color=MUTED, linewidth=1.2, linestyle=(0, (5, 4)))
            axis.text(switch, axis.get_ylim()[1], " stage 2: fine-tuning", color=MUTED, fontsize=8, va="top")
        axis.set(title=f"{key.title()} ({title})", xlabel="Epoch")
        axis.xaxis.get_major_locator().set_params(integer=True)
    axes[0].legend(loc="upper right")
    save(figure, OUT / "training_curves.png")


def plot_evaluation(report: dict) -> None:
    c = report["confusion_matrix"]
    matrix = np.array([[c["tn"], c["fp"]], [c["fn"], c["tp"]]])
    share = matrix / matrix.sum(axis=1, keepdims=True)
    figure, axis = plt.subplots(figsize=(4.6, 4))
    axis.imshow(share, cmap=BLUES, vmin=0, vmax=1)
    for (i, j), n in np.ndenumerate(matrix):
        axis.text(j, i, f"{n}\n{share[i, j]:.1%}", ha="center", va="center", fontsize=12,
                  color="white" if share[i, j] > 0.5 else "#191919")
    axis.set_xticks([0, 1], ["Normal", "Pneumonia"])
    axis.set_yticks([0, 1], ["Normal", "Pneumonia"])
    axis.set(title="Confusion matrix, test set", xlabel="Predicted", ylabel="Actual")
    axis.grid(False)
    save(figure, OUT / "confusion_matrix.png")

    m, ci = report["metrics"], report["intervals_95"]
    positive = report["counts"]["pneumonia"] / sum(report["counts"].values())
    for key, x, y, auc, chance in (
        ("roc_curve", "False-positive rate (1 − specificity)", "Sensitivity", "roc_auc", ([0, 1], [0, 1])),
        ("pr_curve", "Recall (sensitivity)", "Precision", "pr_auc", ([0, 1], [positive, positive])),
    ):
        figure, axis = plt.subplots(figsize=(4.8, 4.2))
        points = np.array(report[key])
        axis.plot(points[:, 0], points[:, 1], color=NORMAL)
        axis.plot(*chance, color=MUTED, linewidth=1.2, linestyle=(0, (5, 4)))
        at = (1 - m["specificity"], m["recall"]) if key == "roc_curve" else (m["recall"], m["precision"])
        axis.plot(*at, "o", color=PNEUMONIA, markeredgecolor="white", markersize=9, label="Operating threshold")
        name = "ROC curve" if key == "roc_curve" else "Precision-recall curve"
        axis.set(title=f"{name}, test set\nAUC {m[auc]:.3f} (95% CI {ci[auc][0]:.3f}–{ci[auc][1]:.3f})",
                 xlabel=x, ylabel=y, xlim=(-0.01, 1.01), ylim=(0, 1.02))
        axis.legend(loc="lower right" if key == "roc_curve" else "lower left")
        save(figure, OUT / f"{key}.png")

    figure, axis = plt.subplots(figsize=(7, 3.4))
    h = report["score_histogram"]
    centres = np.array(h["bin_edges"][:-1]) + 0.05
    axis.bar(centres - 0.021, h["normal"], 0.04, color=NORMAL, label="Normal")
    axis.bar(centres + 0.021, h["pneumonia"], 0.04, color=PNEUMONIA, label="Pneumonia")
    axis.axvspan(*report["uncertain_band"], color="#999999", alpha=0.18, linewidth=0, label="Uncertain band")
    axis.axvline(report["threshold"], color=MUTED, linewidth=1.4, linestyle=(0, (5, 4)), label="Threshold")
    axis.set(title="Predicted pneumonia probability, test set", xlabel="Probability", ylabel="Images", xlim=(0, 1))
    axis.legend()
    save(figure, OUT / "score_distribution.png")


def plot_comparison(rows: list[dict], experiments: list[dict]) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(12, 3.2))
    rows = rows[::-1]
    names = [r["name"] + (" (frozen)" if r["run"].endswith("_baseline") else "") for r in rows]
    for axis, key, title, form in (
        (axes[0], "stress_log_loss", "Stressed log loss (lower is better)", "%.3f"),
        (axes[1], "roc_auc", "Plain validation ROC-AUC", "%.4f"),
        (axes[2], "cpu_ms", "CPU time per image (ms)", "%.0f"),
    ):
        values = [r[key] for r in rows]
        spread = [r.get(f"{key}_std") or 0 for r in rows]
        if key == "roc_auc":  # a dot plot, because the axis does not start at zero
            for i, r in enumerate(rows):
                axis.errorbar(values[i], i, xerr=spread[i], fmt="o", markersize=8,
                              color=ARCHITECTURE_COLOURS[r["architecture"]])
                axis.annotate(form % values[i], (values[i], i), xytext=(0, 9), textcoords="offset points",
                              ha="center", fontsize=8)
            axis.set_ylim(-0.6, len(rows) - 0.4)
        else:
            bars = axis.barh(range(len(rows)), values, 0.55, xerr=spread if any(spread) else None,
                             color=[ARCHITECTURE_COLOURS[r["architecture"]] for r in rows],
                             error_kw={"ecolor": "#444444", "elinewidth": 1.2})
            axis.bar_label(bars, fmt=form, padding=4, fontsize=9)
            axis.margins(x=0.2)
        axis.set_yticks(range(len(rows)), names if axis is axes[0] else [""] * len(rows))
        axis.set_title(title)
        axis.grid(axis="y", visible=False)
    figure.tight_layout()
    save(figure, OUT / "model_comparison.png")

    sweep = [r for r in experiments if r["architecture"] == "resnet18"][::-1]
    figure, axis = plt.subplots(figsize=(8, 0.34 * len(sweep) + 1.2))
    reference = next(r for r in sweep if r["run"] == "resnet18")
    if reference["log_loss_std"]:
        axis.axvspan(reference["log_loss"] - reference["log_loss_std"],
                     reference["log_loss"] + reference["log_loss_std"], color="#999999", alpha=0.2,
                     linewidth=0, label="Reference ± 1 std over seeds")
        axis.legend(loc="lower right")
    bars = axis.barh(range(len(sweep)), [r["log_loss"] for r in sweep], 0.6,
                     color=[NORMAL if r is reference else "#9cc3f0" for r in sweep])
    axis.bar_label(bars, fmt="%.4f", padding=4, fontsize=8)
    axis.set_yticks(range(len(sweep)), [f"{r['run']} (n={len(r['seeds'])})" for r in sweep], fontsize=8)
    axis.set_title("ResNet18 experiments: validation log loss (lower is better)")
    axis.margins(x=0.15)
    axis.grid(axis="y", visible=False)
    save(figure, OUT / "hyperparameters.png")


def plot_grad_cam(model, test: Split, scores: np.ndarray, rule: DecisionRule) -> None:
    """The most typical correct case per class (median score) and the worst error per class."""
    predicted = scores >= rule.threshold
    cases = []
    for label, name in ((1, "pneumonia"), (0, "normal")):
        right = np.flatnonzero((test.labels == label) & (predicted == bool(label)))
        cases.append((right[np.argsort(scores[right])[len(right) // 2]], f"Correct {name}"))
    for label, name in ((0, "False positive"), (1, "False negative")):
        wrong = np.flatnonzero((test.labels == label) & (predicted != bool(label)))
        if len(wrong):
            cases.append((wrong[np.argmax(np.abs(scores[wrong] - rule.threshold))], name))
    from PIL import Image
    figure, axes = plt.subplots(2, len(cases), figsize=(2.7 * len(cases), 5.8), squeeze=False)
    for column, (index, title) in enumerate(cases):
        heat, _ = grad_cam(model, to_batch(test.images[index:index + 1]), bool(predicted[index]))
        with Image.open(DATA_DIR / test.names[index]) as source:
            image = source.convert("L").resize((448, 360))
        axes[0, column].imshow(image, cmap="gray")
        axes[1, column].imshow(overlay(image, heat))
        axes[0, column].set_title(f"{title}\nP(pneumonia) = {scores[index]:.3f}", fontsize=9)
        axes[0, column].axis("off")
        axes[1, column].axis("off")
    figure.tight_layout()
    save(figure, OUT / "grad_cam_examples.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--repeat", action="store_true",
                        help="score the test set again, for example to reproduce the published numbers")
    args = parser.parse_args()
    if (REPORTS_DIR / "evaluation.json").is_file() and not args.repeat:
        raise SystemExit("reports/evaluation.json exists, so the test set has already been used. Choosing "
                         "between models by repeating this would bias the result. Use --repeat to reproduce it.")

    checkpoint = load_checkpoint(DEFAULT_CHECKPOINT, args.device)
    selection = json.loads((REPORTS_DIR / "selection.json").read_text())
    if checkpoint.sha256 != selection["checkpoint_sha256"]:
        raise SystemExit("models/pneumoscan.pt is not the model recorded in reports/selection.json. "
                         "Run scripts/select_model.py again.")
    rule = DecisionRule(checkpoint.temperature, checkpoint.threshold, checkpoint.uncertain_band)
    reports, test_scores = {}, None
    test = load_cached(DATA_DIR, CACHE_DIR, "test", size=checkpoint.input_size)
    for name, data in (("validation", validation_set(checkpoint.input_size)), ("test", test)):
        test_scores = rule.scores(predict_logits(checkpoint.model, data.images))
        reports[name] = full_report(
            data.labels, test_scores, rule.threshold, rule.uncertain_band, patients(data)
        )
    validation = validation_set(checkpoint.input_size)
    stress = stress_report(checkpoint.model, validation, rule)
    heatmaps = heatmap_location(checkpoint.model, validation, rule)

    original = None
    if ORIGINAL_CHECKPOINT.is_file():
        old = load_checkpoint(ORIGINAL_CHECKPOINT, args.device)
        old_test = load_cached(DATA_DIR, CACHE_DIR, "test", size=old.input_size)
        scores = sigmoid(predict_logits(old.model, old_test.images))
        original = {**threshold_metrics(old_test.labels, scores, 0.5), **ranking_metrics(old_test.labels, scores)}

    experiments = json.loads((EXPERIMENTS_DIR / "summary.json").read_text())
    rows = comparison(selection["candidates"])
    result = {
        "model": {"architecture": checkpoint.architecture, "name": DISPLAY_NAME[checkpoint.architecture],
                  "run": selection["selected_run"], "seed": selection["selected_seed"],
                  "parameters": count_parameters(checkpoint.model), "sha256": checkpoint.sha256,
                  "decision_rule": rule.as_dict()},
        "validation": reports["validation"], "test": reports["test"],
        "validation_stress": stress, "heatmap_location_validation": heatmaps,
        "errors": error_analysis(test, test_scores, rule),
        "original_model_test": original, "comparison": rows, "experiments": experiments,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "evaluation.json").write_text(json.dumps(result, indent=2))
    plot_history(selection["history"], DISPLAY_NAME[checkpoint.architecture])
    plot_evaluation(reports["test"])
    plot_comparison(rows, experiments)
    plot_grad_cam(checkpoint.model.cpu(), test, test_scores, rule)
    for name in ("validation", "test"):
        print(name, {k: round(v, 4) for k, v in reports[name]["metrics"].items()}, reports[name]["confusion_matrix"])
    for name, row in stress.items():
        print(f"validation, {name}", {k: round(v, 4) for k, v in row["metrics"].items()})
    print("heatmaps", heatmaps)
    print("test, uncertain withheld", reports["test"]["selective"])
    print("original model, test", original)
    print("errors", {k: v for k, v in result["errors"].items() if k != "errors"})


if __name__ == "__main__":
    main()
