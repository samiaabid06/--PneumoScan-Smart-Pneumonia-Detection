"""Check whether high validation scores come from the lungs or from dataset artefacts.

    python scripts/check_shortcuts.py

Writes reports/shortcuts.json and reports/shortcuts.png. Trained networks are run on
validation images only. Test images are used for file statistics, similarity checks and
simple non-network probes, so the test set stays unseen by every candidate model.
"""

import _bootstrap  # noqa: F401
import argparse
import io
import json
import tomllib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pneumoscan.data import CLASSES, Split, development_sets, load_cached, patient_group
from pneumoscan.metrics import threshold_metrics
from pneumoscan.model import load_checkpoint
from pneumoscan.paths import CACHE_DIR, DATA_DIR, EXPERIMENTS_CONFIG, EXPERIMENTS_DIR, REPORTS_DIR
from pneumoscan.plotting import MUTED, NORMAL, PNEUMONIA, plt, save
from pneumoscan.preprocessing import to_array, to_rgb
from pneumoscan.training import predict_logits

NETWORKS = ("resnet18_baseline", "resnet18", "efficientnet_b0", "resnet50")


def file_facts(name: str) -> dict:
    path = DATA_DIR / name
    with Image.open(path) as image:
        table = image.quantization[0]
        width, height = image.size
    return {"first_coefficient": table[0], "bytes_per_pixel": path.stat().st_size / (width * height),
            "aspect": width / height}


def file_statistics(sets: dict[str, Split]) -> dict:
    """JPEG settings by split and class. A first coefficient of 1 means near-lossless."""
    result = {}
    for split, data in sets.items():
        with ThreadPoolExecutor(6) as pool:
            facts = list(pool.map(file_facts, data.names))
        density = np.array([f["bytes_per_pixel"] for f in facts])
        result[split] = {
            "bytes_per_pixel_roc_auc": float(roc_auc_score(data.labels, -density)),
            **{CLASSES[c].lower(): {
                "jpeg_first_coefficient": dict(Counter(
                    str(f["first_coefficient"]) for f, y in zip(facts, data.labels) if y == c)),
                "median_bytes_per_pixel": float(np.median(density[data.labels == c])),
                "median_aspect": float(np.median([f["aspect"] for f, y in zip(facts, data.labels) if y == c])),
            } for c in (0, 1)},
        }
    return result


def patient_key(name: str) -> tuple[str, str]:
    kind = next((k for k in ("virus", "bacteria") if f"_{k}_" in name), "normal")
    return patient_group(name), kind


def overlap(sets: dict[str, Split]) -> dict:
    """Shared patients and the most similar pair of images between every two sets."""
    def unit(data: Split) -> np.ndarray:
        x = np.asarray(data.images[:, ::2, ::2], np.float32).reshape(len(data), -1)
        x -= x.mean(axis=1, keepdims=True)
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    vectors = {k: unit(v) for k, v in sets.items()}
    result = {}
    for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
        nearest = (vectors[b] @ vectors[a].T).max(axis=1)
        numbers = {patient_group(n) for n in sets[a].names} & {patient_group(n) for n in sets[b].names}
        keys = {patient_key(n) for n in sets[a].names} & {patient_key(n) for n in sets[b].names}
        result[f"{a} and {b}"] = {
            "shared_file_numbers": len(numbers), "shared_number_and_type": len(keys),
            "highest_image_correlation": float(nearest.max()),
        }
    return result


def thumbnail(data: Split, side: int) -> np.ndarray:
    k = data.images.shape[1] // side
    blocks = np.asarray(data.images, np.float32).reshape(len(data), side, k, side, k)
    return blocks.mean(axis=(2, 4)).reshape(len(data), -1)


def simple_probes(sets: dict[str, Split]) -> dict:
    """Linear models that cannot see lung findings. A good score means the class leaks elsewhere."""
    y, x = np.mgrid[0:16, 0:16]
    frame = ((y < 2) | (y > 13) | (x < 2) | (x > 13)).ravel()
    probes = {
        "8 x 8 pixel thumbnail": lambda s: thumbnail(s, 8),
        "4 x 4 pixel thumbnail": lambda s: thumbnail(s, 4),
        "Outer frame of the picture": lambda s: thumbnail(s, 16)[:, frame],
    }
    result = {}
    for name, features in probes.items():
        model = linear().fit(features(sets["train"]), sets["train"].labels)
        result[name] = {}
        for split in ("validation", "test"):
            scores = model.decision_function(features(sets[split]))
            labels = sets[split].labels
            result[name][split] = {"roc_auc": float(roc_auc_score(labels, scores)),
                                   "specificity": float((scores[labels == 0] <= 0).mean())}
    return result


def linear():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1))


def distribution_shift(sets: dict[str, Split]) -> dict:
    """How well a linear model tells validation from test images of the same class (0.5 = same)."""
    result, rng = {}, np.random.default_rng(0)
    for c, name in enumerate(CLASSES):
        groups = [thumbnail(sets[k], 8)[sets[k].labels == c] for k in ("validation", "test")]
        n = min(map(len, groups))
        x = np.concatenate([g[rng.permutation(len(g))[:n]] for g in groups])
        y = np.repeat([0, 1], n)
        result[name.lower()] = float(cross_val_score(linear(), x, y, cv=5, scoring="roc_auc").mean())
    return result


def compression_effect(device: str) -> dict:
    """Re-encode validation images in memory with the test set's JPEG table and predict again."""
    settings = tomllib.loads(EXPERIMENTS_CONFIG.read_text())["split"]
    validation = development_sets(DATA_DIR, CACHE_DIR, 224, settings)[1]
    with Image.open(next((DATA_DIR / "test" / "NORMAL").glob("*.jpeg"))) as sample:
        table = sample.quantization

    def recompress(name: str) -> np.ndarray:
        buffer = io.BytesIO()
        with Image.open(DATA_DIR / name) as image:
            image.convert("L").save(buffer, "JPEG", qtables=table)
        with Image.open(buffer) as image:
            return to_array(to_rgb(image), 224)

    with ThreadPoolExecutor(6) as pool:
        changed = np.stack(list(pool.map(recompress, validation.names)))
    result = {}
    for run in NETWORKS:
        path = EXPERIMENTS_DIR / run / "seed1" / "checkpoint.pt"
        if not path.is_file():
            continue
        model = load_checkpoint(path, device).model
        result[run] = {}
        for name, images in (("original", validation.images), ("recompressed", changed)):
            logits = predict_logits(model, images)
            metrics = threshold_metrics(validation.labels, logits, 0.0)
            result[run][name] = {"roc_auc": float(roc_auc_score(validation.labels, logits)),
                                 "sensitivity": metrics["recall"], "specificity": metrics["specificity"]}
    return result


def plot(report: dict) -> None:
    probes = report["simple_probes"]
    names = list(probes)[::-1]
    figure, axes = plt.subplots(1, 2, figsize=(11, 3), sharey=True)
    for axis, key, title in zip(axes, ("roc_auc", "specificity"), ("ROC-AUC (dashed: chance)", "Specificity")):
        for offset, split, colour in ((0.18, "validation", NORMAL), (-0.18, "test", PNEUMONIA)):
            bars = axis.barh(np.arange(len(names)) + offset, [probes[n][split][key] for n in names], 0.32,
                             color=colour, label=split.title())
            axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
        axis.set(title=title, xlim=(0, 1.12))
        axis.grid(axis="y", visible=False)
    axes[0].axvline(0.5, color=MUTED, linewidth=1.4, linestyle=(0, (5, 4)))
    axes[0].set_yticks(range(len(names)), names)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1, 1))
    figure.suptitle("Linear models that cannot see lung findings", x=0.01, ha="left", fontsize=11)
    figure.tight_layout()
    save(figure, REPORTS_DIR / "shortcuts.png")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    settings = tomllib.loads(EXPERIMENTS_CONFIG.read_text())["split"]
    train, validation = development_sets(DATA_DIR, CACHE_DIR, 64, settings)
    sets = {"train": train, "validation": validation,
            "test": load_cached(DATA_DIR, CACHE_DIR, "test", size=64)}
    report = {
        "file_statistics": file_statistics(sets), "overlap": overlap(sets),
        "simple_probes": simple_probes(sets), "validation_vs_test_roc_auc": distribution_shift(sets),
        "compression_effect_on_validation": compression_effect(args.device),
    }
    (REPORTS_DIR / "shortcuts.json").write_text(json.dumps(report, indent=2))
    plot(report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
