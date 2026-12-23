"""Classify images from the command line with the selected model.

    python scripts/predict.py xray.jpeg
    python scripts/predict.py xray.jpeg --overlay overlay.jpg

Prints one JSON object per image. This is a research output, not a diagnosis.
"""

import _bootstrap  # noqa: F401
import argparse
import json
import sys
from pathlib import Path

from pneumoscan.inference import Predictor
from pneumoscan.model import CheckpointError
from pneumoscan.paths import DEFAULT_CHECKPOINT
from pneumoscan.preprocessing import InvalidImageError, load_image


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--overlay", type=Path, help="save the Grad-CAM overlay (one image only)")
    args = parser.parse_args()
    if args.overlay and len(args.images) > 1:
        parser.error("--overlay works with one image")
    try:
        predictor = Predictor.load(args.checkpoint)
    except CheckpointError as exc:
        print(exc, file=sys.stderr)
        return 1

    failed = False
    for path in args.images:
        try:
            image = load_image(path.read_bytes())
        except (InvalidImageError, OSError) as exc:
            print(f"{path}: {exc}", file=sys.stderr)
            failed = True
            continue
        prediction = predictor.predict(image)
        print(json.dumps({"image": str(path), **prediction.as_dict()}))
        if args.overlay:
            predictor.overlay(image, prediction).save(args.overlay)
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
