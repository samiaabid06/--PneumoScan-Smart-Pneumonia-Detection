"""Altered copies of validation images, for choosing a model that does not rely on shortcuts.

Exposure, framing and resolution differ between the classes in this dataset, and those
differences do not carry over to other data (see reports/shortcuts.json). Each variant
changes one of them while leaving the lungs readable. Test images are never used here.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from PIL import Image


def _gamma(power: float) -> Callable[[np.ndarray], np.ndarray]:
    table = (255 * (np.arange(256) / 255) ** power).round().astype(np.uint8)
    return lambda image: table[image]


def _low_contrast(image: np.ndarray) -> np.ndarray:
    mean = image.mean()
    return ((image - mean) * 0.6 + mean).round().astype(np.uint8)


def _crop(left: float, top: float) -> Callable[[np.ndarray], np.ndarray]:
    def apply(image: np.ndarray) -> np.ndarray:
        h, w = image.shape
        box = (round(w * left), round(h * top), round(w * (1 - left)), round(h * (1 - top)))
        return np.asarray(Image.fromarray(image).resize((w, h), Image.Resampling.BICUBIC, box=box))
    return apply


def _soft(image: np.ndarray) -> np.ndarray:
    h, w = image.shape
    small = Image.fromarray(image).resize((w * 3 // 7, h * 3 // 7), Image.Resampling.LANCZOS)
    return np.asarray(small.resize((w, h), Image.Resampling.BICUBIC))


VARIANTS: dict[str, Callable[[np.ndarray], np.ndarray]] = {
    "original": lambda image: image,
    "darker": _gamma(1.5),
    "brighter": _gamma(0.67),
    "low contrast": _low_contrast,
    "tighter framing": _crop(0.10, 0.10),
    "wider shape": _crop(0.0, 0.10),
    "narrower shape": _crop(0.10, 0.0),
    "lower resolution": _soft,
}


def stress_variants(images: np.ndarray) -> dict[str, np.ndarray]:
    """Every variant of an (n, h, w) uint8 array, including the unchanged images."""
    return {name: np.stack([change(image) for image in images]) for name, change in VARIANTS.items()}
