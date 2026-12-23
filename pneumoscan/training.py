"""Two-stage transfer learning.

Stage 1 freezes the pretrained backbone and trains the new classification head.
Stage 2 starts from the best stage 1 weights, unfreezes the deepest backbone
blocks and trains them at a smaller learning rate than the head. Each stage
stops early on validation loss.
"""

from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

from .data import Split
from .model import TransferNet, build_model
from .preprocessing import to_batch


@dataclass(frozen=True)
class TrainConfig:
    architecture: str = "resnet18"
    pretrained: bool = True
    seed: int = 1
    head_epochs: int = 4  # stage 1
    epochs: int = 12  # stage 2; 0 leaves the backbone frozen
    patience: int = 4
    unfreeze_blocks: int = 2  # backbone blocks trained in stage 2, deepest first
    batch_size: int = 32
    optimiser: str = "adamw"
    head_learning_rate: float = 1e-3  # stage 1; stage 2 uses a tenth of it
    backbone_learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    cosine_schedule: bool = True
    dropout: float = 0.2
    augment: bool = True
    class_weighting: bool = True


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment(batch: torch.Tensor) -> torch.Tensor:
    """Small geometric and exposure changes, similar to normal acquisition variation.

    There is no horizontal flip: it would put the heart on the wrong side.
    """
    n, device = len(batch), batch.device

    def uniform(limit: float) -> torch.Tensor:
        return (torch.rand(n, device=device) * 2 - 1) * limit

    angle, scale = uniform(math.radians(10)), 1 + uniform(0.10)
    cos, sin = torch.cos(angle) * scale, torch.sin(angle) * scale
    theta = torch.stack(
        [torch.stack([cos, -sin, uniform(0.10)], 1), torch.stack([sin, cos, uniform(0.10)], 1)], 1
    )
    grid = F.affine_grid(theta, list(batch.shape), align_corners=False)
    moved = F.grid_sample(batch, grid, padding_mode="border", align_corners=False)

    contrast = (1 + uniform(0.25)).view(-1, 1, 1, 1)
    brightness = uniform(0.15).view(-1, 1, 1, 1)
    mean = moved.mean(dim=(1, 2, 3), keepdim=True)
    return ((moved - mean) * contrast + mean + brightness).clamp(0, 1)


@torch.inference_mode()
def predict_logits(model: nn.Module, images: np.ndarray, batch_size: int = 64) -> np.ndarray:
    """Raw logits for an (n, h, w) uint8 image array."""
    model.eval()
    device = next(model.parameters()).device
    parts = [
        model(to_batch(images[i:i + batch_size], device)).float().squeeze(1).cpu()
        for i in range(0, len(images), batch_size)
    ]
    return torch.cat(parts).numpy().astype(np.float64)


def make_optimiser(config: TrainConfig, groups: list[dict[str, Any]]) -> torch.optim.Optimizer:
    if config.optimiser == "sgd":
        return torch.optim.SGD(groups, momentum=0.9, nesterov=True, weight_decay=config.weight_decay)
    if config.optimiser == "adamw":
        return torch.optim.AdamW(groups, weight_decay=config.weight_decay)
    raise ValueError(f"Unknown optimiser {config.optimiser!r}")


def prepare_stage(
    model: nn.Module, config: TrainConfig, stage: int
) -> tuple[list[nn.Module], list[dict[str, Any]]]:
    """Freeze and unfreeze layers. Returns the trainable modules and the parameter groups."""
    if not isinstance(model, TransferNet):  # trained from scratch: no pretrained layers to freeze
        return [model], [
            {"name": "all", "params": list(model.parameters()), "lr": config.head_learning_rate}
        ]
    model.requires_grad_(False)
    model.head.requires_grad_(True)
    head = {"name": "head", "params": list(model.head.parameters()), "lr": config.head_learning_rate}
    if stage == 1:
        return [model.head], [head]
    blocks = [block for _, block in model.blocks()[:config.unfreeze_blocks]]
    for block in blocks:
        block.requires_grad_(True)
    head["lr"] = config.head_learning_rate / 10
    return [model.head, *blocks], [
        {"name": "backbone", "params": [p for b in blocks for p in b.parameters()],
         "lr": config.backbone_learning_rate},
        head,
    ]


def weight_change(model: nn.Module, before: dict[str, torch.Tensor]) -> dict[str, float]:
    """Relative L2 change of each block's parameters: direct evidence of what was trained."""
    if not isinstance(model, TransferNet):
        return {}
    result = {}
    for name, module in [("head", model.head), *model.blocks()]:
        prefix = next(n for n, m in model.named_modules() if m is module)
        moved = total = 0.0
        for key, value in module.named_parameters():
            old = before[f"{prefix}.{key}"]
            moved += float((value.detach().cpu() - old).square().sum())
            total += float(old.square().sum())
        result[name] = math.sqrt(moved / total)
    return result


def train(
    train_set: Split,
    val_set: Split,
    config: TrainConfig,
    device: str = "cpu",
    log: Callable[[str], None] = print,
) -> tuple[nn.Module, list[dict[str, Any]]]:
    """Run both stages. Returns the epoch with the lowest validation loss, plus the history."""
    seed_everything(config.seed)
    model = build_model(config.architecture, config.pretrained, config.dropout).to(device)

    images = torch.from_numpy(train_set.images)
    labels = torch.from_numpy(train_set.labels).float()
    if device == "cuda":  # uint8 images fit easily, and this avoids per-batch copies
        images, labels = images.to(device), labels.to(device)
    steps = math.ceil(len(labels) / config.batch_size)
    negatives, positives = np.bincount(train_set.labels, minlength=2)
    weight = torch.tensor(negatives / positives, dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=weight if config.class_weighting else None)
    amp = device == "cuda"
    history: list[dict[str, Any]] = []
    best_loss, best_state = math.inf, copy.deepcopy(model.state_dict())
    val_labels = torch.from_numpy(val_set.labels).float()

    stages = [(1, config.head_epochs), (2, config.epochs)]
    if not isinstance(model, TransferNet):
        stages = [(1, config.epochs)]
    for stage, epochs in stages:
        if not epochs:
            continue
        model.load_state_dict(best_state)
        trainable, groups = prepare_stage(model, config, stage)
        optimiser = make_optimiser(config, groups)
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, epochs * steps)
            if config.cosine_schedule else None
        )
        scaler = torch.amp.GradScaler("cuda", enabled=amp)
        count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        log(f"stage {stage}: {count:,} trainable parameters, "
            + ", ".join(f"{g['name']} lr {g['lr']:g}" for g in optimiser.param_groups))

        since_best = 0
        for _ in range(epochs):
            started = time.perf_counter()
            # Frozen layers stay in eval mode so batch norm keeps its ImageNet statistics.
            model.eval()
            for module in trainable:
                module.train()
            rates = {g["name"]: g["lr"] for g in optimiser.param_groups}
            total, correct = 0.0, 0
            order = torch.randperm(len(labels), device=labels.device)
            for index in order.split(config.batch_size):
                batch, target = to_batch(images[index], device), labels[index].to(device)
                if config.augment:
                    batch = augment(batch)
                with torch.autocast("cuda", enabled=amp):
                    logits = model(batch).squeeze(1)
                    loss = criterion(logits, target)
                optimiser.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimiser)
                scaler.update()
                if scheduler:
                    scheduler.step()
                total += loss.item() * len(index)
                correct += int(((logits > 0) == (target > 0.5)).sum())

            # The same weighted loss as training, so the two curves are comparable.
            val_logits = predict_logits(model, val_set.images)
            val_loss = float(F.binary_cross_entropy_with_logits(
                torch.from_numpy(val_logits).float(), val_labels,
                pos_weight=weight.cpu() if config.class_weighting else None,
            ))
            row = {
                "epoch": len(history) + 1,
                "stage": stage,
                "train_loss": total / len(labels),
                "val_loss": val_loss,
                "train_accuracy": correct / len(labels),
                "val_accuracy": float(((val_logits > 0) == (val_set.labels == 1)).mean()),
                "val_roc_auc": float(roc_auc_score(val_set.labels, val_logits)),
                "val_pr_auc": float(average_precision_score(val_set.labels, val_logits)),
                "learning_rates": rates,
                "trainable_parameters": count,
                "seconds": round(time.perf_counter() - started, 1),
            }
            history.append(row)
            log(
                f"epoch {row['epoch']:2d}  train {row['train_loss']:.4f}/{row['train_accuracy']:.4f}  "
                f"val {val_loss:.4f}/{row['val_accuracy']:.4f}  AUC {row['val_roc_auc']:.4f}  "
                f"({row['seconds']}s)"
            )
            if val_loss < best_loss:
                best_loss, since_best = val_loss, 0
                best_state = copy.deepcopy(model.state_dict())
            else:
                since_best += 1
                if since_best >= config.patience:
                    log("stopping early")
                    break

    model.load_state_dict(best_state)
    model.eval()
    return model, history
