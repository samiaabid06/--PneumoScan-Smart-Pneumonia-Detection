"""Prediction service used by the application and the command line."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from .data import CLASSES
from .explain import describe_regions, grad_cam, overlay
from .metrics import is_uncertain
from .model import DISPLAY_NAME, Checkpoint, CheckpointError, load_checkpoint
from .preprocessing import looks_like_colour_photo, to_array, to_batch

REQUIRED_METADATA = ("temperature", "threshold", "uncertain_band")


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float  # probability of the predicted class
    probabilities: dict[str, float]
    uncertain: bool
    warnings: list[str]
    explanation: dict[str, Any]
    heatmap: np.ndarray
    seconds: float

    def as_dict(self) -> dict[str, Any]:
        """JSON-ready form, without the heatmap array."""
        return {
            "label": self.label, "confidence": self.confidence,
            "probabilities": self.probabilities, "uncertain": self.uncertain,
            "warnings": self.warnings, "explanation": self.explanation, "seconds": self.seconds,
        }


class Predictor:
    """Wraps one trained checkpoint. Refuses weights that carry no fitted decision rule."""

    def __init__(self, checkpoint: Checkpoint) -> None:
        missing = [key for key in REQUIRED_METADATA if key not in checkpoint.metadata]
        if missing:
            raise CheckpointError(
                f"{checkpoint.path.name} has no {', '.join(missing)}. "
                "Use a checkpoint written by scripts/select_model.py."
            )
        self.checkpoint = checkpoint
        self.device = next(checkpoint.model.parameters()).device
        self._lock = threading.Lock()  # Grad-CAM hooks are not safe to run concurrently

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "Predictor":
        return cls(load_checkpoint(path, device))

    @property
    def name(self) -> str:
        return DISPLAY_NAME[self.checkpoint.architecture]

    def predict(self, image: Image.Image) -> Prediction:
        started = time.perf_counter()
        c = self.checkpoint
        batch = to_batch(to_array(image, c.input_size)[None], self.device)
        with self._lock:
            with torch.inference_mode():
                logit = float(c.model(batch).squeeze())
            score = float(1 / (1 + np.exp(-np.clip(logit / c.temperature, -50, 50))))
            positive = score >= c.threshold
            heat, _ = grad_cam(c.model, batch, positive)
        uncertain = bool(is_uncertain(score, c.uncertain_band))

        warnings = []
        if looks_like_colour_photo(image):
            warnings.append("This looks like a colour photo, not a radiograph. "
                            "The model only gives meaningful results for frontal chest X-rays.")
        ratio = image.width / image.height
        if not 0.6 <= ratio <= 3.0:
            warnings.append("The image has unusual proportions for a chest X-ray.")
        return Prediction(
            label=CLASSES[int(positive)],
            confidence=score if positive else 1 - score,
            probabilities={"NORMAL": 1 - score, "PNEUMONIA": score},
            uncertain=uncertain,
            warnings=warnings,
            explanation=describe_regions(heat),
            heatmap=heat,
            seconds=time.perf_counter() - started,
        )

    def overlay(self, image: Image.Image, prediction: Prediction) -> Image.Image:
        return overlay(image, prediction.heatmap)
