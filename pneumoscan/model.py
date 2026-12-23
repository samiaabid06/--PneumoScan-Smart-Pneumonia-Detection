"""Architectures and checkpoint handling. Every model returns one logit per image."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torchvision import models as tv

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

INPUT_SIZE = {"simple_cnn": 64, "resnet18": 224, "resnet50": 224, "efficientnet_b0": 224}
DISPLAY_NAME = {
    "simple_cnn": "Simple CNN",
    "resnet18": "ResNet18",
    "resnet50": "ResNet50",
    "efficientnet_b0": "EfficientNet-B0",
}


class CheckpointError(RuntimeError):
    """The checkpoint is missing, damaged or does not match the code."""


class Normalise(nn.Module):
    """ImageNet normalisation, kept inside the network so callers cannot forget it."""

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class TransferNet(nn.Module):
    """A torchvision backbone with a single-logit head."""

    def __init__(self, architecture: str, pretrained: bool, dropout: float) -> None:
        super().__init__()
        weights = "DEFAULT" if pretrained else None
        self.normalise = Normalise()
        if architecture.startswith("resnet"):
            self.backbone = getattr(tv, architecture)(weights=weights)
            features = self.backbone.fc.in_features
            self.backbone.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, 1))
            self.head, self.cam_layer = self.backbone.fc, self.backbone.layer4[-1]
        else:
            self.backbone = tv.efficientnet_b0(weights=weights)
            features = self.backbone.classifier[1].in_features
            self.backbone.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(features, 1))
            self.head, self.cam_layer = self.backbone.classifier, self.backbone.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.normalise(x))

    def blocks(self) -> list[tuple[str, nn.Module]]:
        """Backbone stages that can be unfrozen, deepest first."""
        net = self.backbone
        if hasattr(net, "layer4"):
            return [(name, getattr(net, name)) for name in ("layer4", "layer3", "layer2", "layer1")]
        return [(f"features.{i}", net.features[i]) for i in range(len(net.features) - 1, -1, -1)]


def build_simple_cnn(dropout: float = 0.0) -> nn.Sequential:
    """The project's original network: two convolutional blocks, two dense layers.

    Layer positions match the original, so its checkpoint loads unchanged. The
    original ended in a sigmoid; here the sigmoid is applied in the loss and at
    inference, which is numerically more stable.
    """
    return nn.Sequential(
        nn.Conv2d(3, 32, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(64 * 14 * 14, 128),
        nn.Sequential(nn.ReLU(), nn.Dropout(dropout)),
        nn.Linear(128, 1),
    )


def build_model(architecture: str, pretrained: bool = False, dropout: float = 0.0) -> nn.Module:
    if architecture == "simple_cnn":
        return build_simple_cnn(dropout)
    if architecture in INPUT_SIZE:
        return TransferNet(architecture, pretrained, dropout)
    raise ValueError(f"Unknown architecture {architecture!r}; expected one of {list(INPUT_SIZE)}")


def cam_layer(model: nn.Module) -> nn.Module:
    """The last layer that still has a spatial layout, used for Grad-CAM."""
    return model[4] if isinstance(model, nn.Sequential) else model.cam_layer


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@dataclass
class Checkpoint:
    model: nn.Module
    architecture: str
    sha256: str
    path: Path
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def input_size(self) -> int:
        return INPUT_SIZE[self.architecture]

    @property
    def temperature(self) -> float:
        return float(self.metadata.get("temperature", 1.0))

    @property
    def threshold(self) -> float:
        return float(self.metadata.get("threshold", 0.5))

    @property
    def uncertain_band(self) -> tuple[float, float]:
        low, high = self.metadata.get("uncertain_band", (self.threshold, self.threshold))
        return float(low), float(high)


def save_checkpoint(path: Path, model: nn.Module, metadata: dict[str, Any]) -> None:
    """Save weights with their metadata, which must include `architecture`."""
    if metadata.get("architecture") not in INPUT_SIZE:
        raise ValueError("metadata must name a known architecture")
    path.parent.mkdir(parents=True, exist_ok=True)
    # The head and Grad-CAM layer are registered under two names. Copying each tensor
    # once keeps them shared, so the file does not store those weights twice.
    copies: dict[int, torch.Tensor] = {}
    state = {
        name: copies.setdefault(tensor.data_ptr(), tensor.detach().cpu())
        for name, tensor in model.state_dict().items()
    }
    torch.save({"state_dict": state, "metadata": metadata}, path)


def load_checkpoint(path: Path, device: str | torch.device = "cpu") -> Checkpoint:
    """Load a checkpoint from `save_checkpoint`, or the original bare weights."""
    path = Path(path)
    if not path.is_file():
        raise CheckpointError(f"Model checkpoint not found: {path.name}")  # no local path: shown to users
    # weights_only prevents a tampered file from running code when unpickled.
    try:
        payload = torch.load(path, map_location=device, weights_only=True)
        if "state_dict" in payload:
            state, metadata = payload["state_dict"], payload["metadata"]
        else:
            state, metadata = payload, {"architecture": "simple_cnn", "run": "original"}
        model = build_model(metadata["architecture"])
        model.load_state_dict(state)
    except Exception as exc:  # torch raises many types for damaged or mismatched files
        raise CheckpointError(f"{path.name} is damaged or incompatible: {exc}") from exc
    model.to(device).eval()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return Checkpoint(model, metadata["architecture"], digest, path, metadata)
