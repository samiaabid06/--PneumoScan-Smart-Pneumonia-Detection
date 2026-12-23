"""Check what the deployed model depends on by hiding parts of validation images.

    python scripts/check_heatmaps.py

Writes reports/heatmap_check.json. Two questions are answered on validation images only:
does the model depend more on the centre or on the edge of the picture, and do Grad-CAM
heatmaps point at the regions that really change its output?
"""

import _bootstrap  # noqa: F401
import argparse
import json
import tomllib

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from pneumoscan.data import development_sets
from pneumoscan.explain import grad_cam
from pneumoscan.metrics import threshold_metrics
from pneumoscan.model import load_checkpoint
from pneumoscan.paths import CACHE_DIR, DATA_DIR, DEFAULT_CHECKPOINT, EXPERIMENTS_CONFIG, REPORTS_DIR
from pneumoscan.preprocessing import to_batch
from pneumoscan.training import predict_logits

SHARE = 0.20  # part of the image hidden in the heatmap test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    checkpoint = load_checkpoint(DEFAULT_CHECKPOINT, args.device)
    model, size = checkpoint.model, checkpoint.input_size
    settings = tomllib.loads(EXPERIMENTS_CONFIG.read_text())["split"]
    validation = development_sets(DATA_DIR, CACHE_DIR, size, settings)[1]
    images, labels = np.array(validation.images), validation.labels
    cut = checkpoint.temperature * np.log(checkpoint.threshold / (1 - checkpoint.threshold))

    y, x = np.mgrid[0:size, 0:size]
    edge_distance = np.minimum.reduce([y, x, size - 1 - y, size - 1 - x])
    frame = edge_distance < size // 10
    centre = edge_distance >= np.sort(edge_distance.ravel())[::-1][frame.sum()]  # same area as the frame
    grey = images.mean(axis=(1, 2), keepdims=True).astype(np.uint8)

    baseline = predict_logits(model, images)
    regions = {}
    for name, hidden in (("nothing", np.zeros_like(frame)), ("outer frame", frame), ("centre", centre),
                         ("everything except the outer frame", ~frame)):
        logits = predict_logits(model, np.where(hidden, grey, images))
        metrics = threshold_metrics(labels, logits, cut)
        regions[name] = {
            "area_hidden": float(hidden.mean()), "roc_auc": float(roc_auc_score(labels, logits)),
            "sensitivity": metrics["recall"], "specificity": metrics["specificity"],
            "mean_logit_change_normal": float((logits - baseline)[labels == 0].mean()),
            "mean_logit_change_pneumonia": float((logits - baseline)[labels == 1].mean()),
        }

    found = np.flatnonzero((labels == 1) & (baseline >= cut))
    hottest, coolest = images[found].copy(), images[found].copy()
    count = int(SHARE * size * size)
    for k, i in enumerate(found):
        order = grad_cam(model, to_batch(images[i:i + 1], args.device), True)[0].ravel().argsort()
        hottest[k].ravel()[order[-count:]] = grey[i, 0, 0]
        coolest[k].ravel()[order[:count]] = grey[i, 0, 0]
    report = {
        "regions_hidden": regions,
        "heatmap_test": {
            "images": len(found), "share_hidden": SHARE, "mean_logit": float(baseline[found].mean()),
            "hottest_hidden": float(predict_logits(model, hottest).mean()),
            "coolest_hidden": float(predict_logits(model, coolest).mean()),
        },
        "checkpoint_sha256": checkpoint.sha256,
    }
    (REPORTS_DIR / "heatmap_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
