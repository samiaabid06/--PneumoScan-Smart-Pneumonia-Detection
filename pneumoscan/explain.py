"""Grad-CAM: which image regions pushed the model towards its prediction.

Grad-CAM is an aid for inspecting the model. It does not show that the model
reasons about anatomy, and a plausible heatmap does not make a prediction right.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

from .model import cam_layer

# Dark blue -> teal -> yellow -> red. Colour stops for weak to strong influence.
_STOPS = np.array([0.0, 0.35, 0.65, 1.0])
_COLOURS = np.array([[20, 40, 120], [0, 170, 170], [250, 210, 50], [220, 40, 30]], dtype=np.float32)
_ROWS = ("upper", "middle", "lower")
_EDGE = 0.10  # width of the outer frame, as a fraction of each side


def grad_cam(model: nn.Module, batch: torch.Tensor, positive: bool = True) -> tuple[np.ndarray, float]:
    """Heatmap in [0, 1] at network resolution for one image, and its logit.

    `positive` explains pneumonia; otherwise the evidence for normal is shown.
    """
    if batch.shape[0] != 1:
        raise ValueError("grad_cam explains one image at a time")
    captured: list[torch.Tensor] = []
    handle = cam_layer(model).register_forward_hook(lambda _m, _i, output: captured.append(output))
    try:
        with torch.enable_grad():
            logit = model(batch.detach().clone().requires_grad_(True)).squeeze()
            target = logit if positive else -logit
            (gradient,) = torch.autograd.grad(target, captured[0])
    finally:
        handle.remove()
    weights = gradient.mean(dim=(2, 3), keepdim=True)
    heat = F.relu((weights * captured[0]).sum(dim=1, keepdim=True)).detach()
    heat = F.interpolate(heat, size=batch.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    peak = heat.max()
    if peak > 0:
        heat = heat / peak
    return heat.cpu().numpy().astype(np.float32), float(logit.detach())


def overlay(image: Image.Image, heat: np.ndarray, strength: float = 0.55) -> Image.Image:
    """Blend the heatmap over the greyscale image. Weak regions stay nearly transparent."""
    base = np.asarray(image.convert("L").convert("RGB"), dtype=np.float32)
    resized = Image.fromarray(heat).resize(image.size, Image.Resampling.BILINEAR)
    value = np.clip(np.asarray(resized), 0, 1)
    colour = np.stack([np.interp(value, _STOPS, _COLOURS[:, c]) for c in range(3)], axis=2)
    alpha = (strength * np.clip(value / 0.5, 0, 1))[..., None]
    return Image.fromarray((base * (1 - alpha) + colour * alpha).round().astype(np.uint8))


def describe_regions(heat: np.ndarray) -> dict[str, Any]:
    """Share of the heatmap in each image zone, and in the outer frame of the picture."""
    total = float(heat.sum())
    if total <= 0:
        return {"zones": [], "edge_share": 0.0, "edge_warning": False,
                "summary": "No region of the image supported this prediction."}
    height, width = heat.shape
    zones = []
    for r, row in enumerate(np.array_split(np.arange(height), 3)):
        for side, cols in (("left", slice(0, width // 2)), ("right", slice(width // 2, width))):
            share = float(heat[row[0]:row[-1] + 1, cols].sum()) / total
            zones.append({"zone": f"{_ROWS[r]} {side}", "share": round(share, 4)})
    zones.sort(key=lambda z: -z["share"])
    dy, dx = round(height * _EDGE), round(width * _EDGE)
    edge = 1 - float(heat[dy:height - dy, dx:width - dx].sum()) / total
    warning = edge > 0.5  # a uniform map would put 36% there
    first, second = zones[:2]
    summary = (
        f"The strongest influence came from the {first['zone']} of the image "
        f"({first['share']:.0%} of the heatmap), then the {second['zone']} ({second['share']:.0%})."
    )
    if warning:
        summary += (" Most of the heatmap lies at the edge of the picture, outside the usual lung"
                    " area, so treat this prediction with extra caution.")
    return {"zones": zones, "edge_share": round(edge, 4), "edge_warning": warning, "summary": summary}
