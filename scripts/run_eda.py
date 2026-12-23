"""Analyse the dataset. Writes figures and summary.json to reports/eda/.

    python scripts/run_eda.py
"""

import _bootstrap  # noqa: F401
import hashlib
import json
import tomllib
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from pneumoscan.data import CLASSES, grouped_split, list_images, patient_group, Split
from pneumoscan.paths import DATA_DIR, EXPERIMENTS_CONFIG, REPORTS_DIR
from pneumoscan.plotting import CLASS_COLOURS, MUTED, plt, save
from pneumoscan.preprocessing import to_rgb

OUT = REPORTS_DIR / "eda"
SPLITS = ("train", "val", "test")
NEAR_DUPLICATE_BITS = 10  # of 256


def describe(item) -> dict:
    split, path, label = item
    row = {"split": split, "label": label, "path": path.relative_to(DATA_DIR).as_posix()}
    try:
        data = path.read_bytes()
        with Image.open(path) as image:
            row["mode"] = image.mode
            grey = to_rgb(image).convert("L")
    except Exception as exc:
        return {**row, "error": f"{type(exc).__name__}: {exc}"}
    counts = np.array(grey.histogram(), dtype=np.float64)  # computed in C, so it is fast
    counts /= counts.sum()
    levels = np.arange(256)
    mean = float(counts @ levels)
    small = np.asarray(grey.resize((17, 16), Image.Resampling.BILINEAR), dtype=np.int16)
    return {
        **row,
        "md5": hashlib.md5(data).hexdigest(), "bytes": len(data),
        "width": grey.width, "height": grey.height,
        "mean": mean, "std": float(np.sqrt(counts @ (levels - mean) ** 2)),
        "dark": float(counts[:6].sum()), "bright": float(counts[250:].sum()),
        "histogram": counts.reshape(64, 4).sum(axis=1),
        "thumb": np.asarray(grey.resize((224, 224), Image.Resampling.BILINEAR)),
        "dhash": (small[:, 1:] > small[:, :-1]).ravel(),
    }


def duplicates(rows: list[dict]) -> dict:
    by_hash = defaultdict(list)
    for r in rows:
        by_hash[r["md5"]].append(r)
    exact = [g for g in by_hash.values() if len(g) > 1]

    bits = np.stack([r["dhash"] for r in rows]).astype(np.float32) * 2 - 1
    distance = (bits.shape[1] - bits @ bits.T) / 2
    first, second = np.nonzero(np.triu(distance <= NEAR_DUPLICATE_BITS, k=1))
    near = [(rows[a], rows[b]) for a, b in zip(first, second) if rows[a]["md5"] != rows[b]["md5"]]
    return {
        "exact_groups": len(exact),
        "exact_across_splits": sum(len({r["split"] for r in g}) > 1 for g in exact),
        "exact_across_classes": sum(len({r["label"] for r in g}) > 1 for g in exact),
        "near_pairs": len(near),
        "near_pairs_across_splits": sum(a["split"] != b["split"] for a, b in near),
        "near_pairs_train_test": [
            [a["path"], b["path"]] for a, b in near if {a["split"], b["split"]} == {"train", "test"}
        ],
        "near_duplicate_rule": f"at most {NEAR_DUPLICATE_BITS} of 256 difference-hash bits differ",
    }


def leakage(rows: list[dict]) -> dict:
    people, typed = defaultdict(set), defaultdict(set)
    for r in rows:
        name = r["path"].rsplit("/", 1)[-1]
        people[r["split"]].add(patient_group(name))
        if name.startswith("person"):
            typed[r["split"]].add("_".join(name.split("_")[:2]))
    return {
        "groups_per_split": {s: len(people[s]) for s in SPLITS},
        "person_number_shared_train_test": len(people["train"] & people["test"]),
        "person_number_and_type_shared_train_test": len(typed["train"] & typed["test"]),
    }


def shortcuts(rows: list[dict], settings: dict) -> dict:
    """How well can the class be guessed without looking at the lungs?"""
    sets = {
        "image size": lambda r: [r["width"], r["height"], r["width"] / r["height"]],
        "file size": lambda r: [r["bytes"], r["bytes"] / (r["width"] * r["height"])],
        "exposure": lambda r: [r["mean"], r["std"], r["dark"], r["bright"]],
    }
    sets["all three"] = lambda r, parts=tuple(sets.values()): sum((f(r) for f in parts), [])
    pool = [r for r in rows if r["split"] != "test"]
    test = [r for r in rows if r["split"] == "test"]
    y = np.array([r["label"] for r in pool])
    names = [r["path"] for r in pool]
    train_idx, val_idx = grouped_split(
        Split(np.empty(len(y)), y, names), settings["validation_fraction"], settings["seed"]
    )
    result = {}
    for name, features in sets.items():
        x = np.array([features(r) for r in pool])
        model = HistGradientBoostingClassifier(random_state=0).fit(x[train_idx], y[train_idx])
        x_test = np.array([features(r) for r in test])
        result[name] = {
            "validation_roc_auc": float(roc_auc_score(y[val_idx], model.predict_proba(x[val_idx])[:, 1])),
            "test_roc_auc": float(roc_auc_score([r["label"] for r in test], model.predict_proba(x_test)[:, 1])),
        }
    return result


def plot_all(rows: list[dict], shortcut: dict) -> None:
    def pick(label, *splits):
        return [r for r in rows if r["label"] == label and r["split"] in (splits or SPLITS)]

    # Class distribution
    figure, axis = plt.subplots(figsize=(7, 3.4))
    for i, name in enumerate(CLASSES):
        counts = [len(pick(i, s)) for s in SPLITS]
        bars = axis.bar(np.arange(3) + (i - 0.5) * 0.34, counts, 0.32, label=name.title(), color=CLASS_COLOURS[name])
        axis.bar_label(bars, [f"{c:,}" for c in counts], padding=2, fontsize=9)
    axis.set_xticks(range(3), ["Train", "Validation (published)", "Test"])
    axis.set(title="Images per split and class", ylabel="Images")
    axis.grid(axis="x", visible=False)
    axis.legend()
    save(figure, OUT / "class_distribution.png")

    # Dimensions
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for i, name in reversed(list(enumerate(CLASSES))):
        group = pick(i)
        axes[0].scatter([r["width"] for r in group], [r["height"] for r in group], s=6, alpha=0.35,
                        color=CLASS_COLOURS[name], label=name.title(), linewidths=0)
        axes[1].hist([r["width"] / r["height"] for r in group], bins=np.linspace(0.8, 2.6, 46),
                     histtype="step", density=True, linewidth=2, color=CLASS_COLOURS[name], label=name.title())
    axes[0].set(title="Image dimensions", xlabel="Width (px)", ylabel="Height (px)")
    axes[1].set(title="Aspect ratio", xlabel="Width / height", ylabel="Density")
    for axis in axes:
        axis.legend(markerscale=2.5)
    save(figure, OUT / "image_dimensions.png")

    # Pixel intensities
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for axis, split in zip(axes, ("train", "test")):
        for i, name in enumerate(CLASSES):
            mean = np.mean([r["histogram"] for r in pick(i, split)], axis=0)
            axis.plot(np.arange(64) * 4 + 2, mean * 100, color=CLASS_COLOURS[name], label=name.title())
        axis.set(title=f"Pixel intensity, {split}", xlabel="Grey level (0–255)", ylim=(0, None))
        axis.legend()
    axes[0].set_ylabel("Share of pixels (%)")
    save(figure, OUT / "pixel_intensity.png")

    # Exposure per image
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for axis, key, title in zip(axes, ("mean", "std"), ("Mean grey level per image", "Contrast (std) per image")):
        data = [[r[key] for r in pick(i, s)] for s in ("train", "test") for i in (0, 1)]
        boxes = axis.boxplot(data, patch_artist=True, widths=0.5, showfliers=False,
                             medianprops={"color": "white", "linewidth": 2})
        for patch, colour in zip(boxes["boxes"], list(CLASS_COLOURS.values()) * 2):
            patch.set(facecolor=colour, edgecolor=colour)
        axis.set_xticks(range(1, 5), ["Normal\ntrain", "Pneumonia\ntrain", "Normal\ntest", "Pneumonia\ntest"])
        axis.set_title(title)
        axis.grid(axis="x", visible=False)
    save(figure, OUT / "exposure_by_split.png")

    # Average images
    figure, axes = plt.subplots(1, 3, figsize=(9, 3.3))
    means = [np.mean([r["thumb"] for r in pick(i)], axis=0) for i in (0, 1)]
    for axis, image, title in zip(axes, means, ("Mean normal", "Mean pneumonia")):
        axis.imshow(image, cmap="gray", vmin=0, vmax=255)
        axis.set_title(title)
    difference = axes[2].imshow(means[1] - means[0], cmap="RdBu_r", vmin=-60, vmax=60)
    axes[2].set_title("Pneumonia − normal")
    figure.colorbar(difference, ax=axes[2], fraction=0.046, label="Grey levels")
    for axis in axes:
        axis.axis("off")
    save(figure, OUT / "mean_images.png")

    # Samples
    rng = np.random.default_rng(7)
    kinds = [("Normal", pick(0, "train")),
             ("Bacterial pneumonia", [r for r in pick(1, "train") if "_bacteria_" in r["path"]]),
             ("Viral pneumonia", [r for r in pick(1, "train") if "_virus_" in r["path"]])]
    figure, axes = plt.subplots(3, 5, figsize=(10, 6.4))
    for line, (title, group) in zip(axes, kinds):
        for axis, index in zip(line, rng.choice(len(group), 5, replace=False)):
            axis.imshow(group[index]["thumb"], cmap="gray", vmin=0, vmax=255)
            axis.axis("off")
        line[0].set_title(title)
    save(figure, OUT / "sample_images.png")

    # Shortcut features
    figure, axis = plt.subplots(figsize=(7, 3.2))
    names = list(shortcut)[::-1]
    for offset, key, colour in ((0.17, "validation_roc_auc", "#257de0"), (-0.17, "test_roc_auc", "#00b894")):
        bars = axis.barh(np.arange(len(names)) + offset, [shortcut[n][key] for n in names], 0.3,
                         color=colour, label=key.split("_")[0].title())
        axis.bar_label(bars, fmt="%.2f", padding=3, fontsize=9)
    axis.axvline(0.5, color=MUTED, linewidth=1.5, linestyle=(0, (6, 4)))
    axis.set_yticks(range(len(names)), [n.capitalize() for n in names])
    axis.set(title="Guessing the class without looking at the lungs", xlabel="ROC-AUC (dashed: chance)", xlim=(0, 1.12))
    axis.grid(axis="y", visible=False)
    axis.legend(loc="upper left", bbox_to_anchor=(1, 1))
    save(figure, OUT / "shortcut_features.png")




def main() -> None:
    items = [(s, path, label) for s in SPLITS for path, label in list_images(DATA_DIR, s)]
    with ThreadPoolExecutor(6) as pool:
        everything = list(pool.map(describe, items))
    corrupted = [r for r in everything if "error" in r]
    rows = [r for r in everything if "error" not in r]
    settings = tomllib.loads(EXPERIMENTS_CONFIG.read_text())["split"]

    counts = {s: {CLASSES[i].lower(): sum(r["split"] == s and r["label"] == i for r in rows) for i in (0, 1)}
              for s in SPLITS}
    subtype = {s: dict(Counter("virus" if "_virus_" in r["path"] else "bacteria"
                               for r in rows if r["split"] == s and r["label"] == 1)) for s in SPLITS}

    def spread(key, group):
        return [round(float(v), 1) for v in np.percentile([r[key] for r in group], [5, 50, 95])]

    summary = {
        "total_images": len(rows),
        "counts": counts,
        "pneumonia_subtypes": subtype,
        "pneumonia_share": {s: counts[s]["pneumonia"] / sum(counts[s].values()) for s in SPLITS},
        "colour_modes": dict(Counter(r["mode"] for r in rows)),
        "colour_modes_by_class": {n: dict(Counter(r["mode"] for r in rows if r["label"] == i)) for i, n in enumerate(CLASSES)},
        "dimensions_p5_p50_p95": {
            n.lower(): {k: spread(k, [r for r in rows if r["label"] == i]) for k in ("width", "height")}
            for i, n in enumerate(CLASSES)
        },
        "pixel_statistics": {
            s: {n.lower(): {"mean": round(float(np.mean([r["mean"] for r in rows if r["split"] == s and r["label"] == i])), 1),
                            "contrast": round(float(np.mean([r["std"] for r in rows if r["split"] == s and r["label"] == i])), 1)}
                for i, n in enumerate(CLASSES)} for s in SPLITS
        },
        "quality": {
            "corrupted": [{"path": r["path"], "error": r["error"]} for r in corrupted],
            "smaller_than_224": sum(min(r["width"], r["height"]) < 224 for r in rows),
            "very_low_contrast": [r["path"] for r in rows if r["std"] < 20],
            "over_30_percent_black": sum(r["dark"] > 0.30 for r in rows),
        },
        "duplicates": duplicates(rows),
        "leakage": leakage(rows),
        "shortcut_features": shortcuts(rows, settings),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    plot_all(rows, summary["shortcut_features"])
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
