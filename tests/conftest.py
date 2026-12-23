import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pytest
import torch
from PIL import Image

from pneumoscan.model import build_model, save_checkpoint

METADATA = {"architecture": "resnet18", "run": "test", "temperature": 1.0, "threshold": 0.5,
            "uncertain_band": [0.5, 0.5]}


@pytest.fixture
def xray() -> Image.Image:
    """A synthetic greyscale picture, 320 x 240."""
    y, x = np.mgrid[0:240, 0:320]
    return Image.fromarray(((np.sin(x / 40) * np.cos(y / 30) + 1) * 127).astype(np.uint8)).convert("RGB")


@pytest.fixture(scope="session")
def checkpoint_path(tmp_path_factory) -> Path:
    """Untrained weights in a valid file: enough to test the plumbing, not the accuracy."""
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("model") / "model.pt"
    save_checkpoint(path, build_model("resnet18"), METADATA)
    return path


@pytest.fixture
def dataset(tmp_path) -> Path:
    rng = np.random.default_rng(0)
    for split in ("train", "val", "test"):
        for label in ("NORMAL", "PNEUMONIA"):
            folder = tmp_path / split / label
            folder.mkdir(parents=True)
            for person in range(10):
                for image in range(2):
                    name = (f"IM-{person:04d}-{image:04d}.jpeg" if label == "NORMAL"
                            else f"person{person}_virus_{image}.jpeg")
                    Image.fromarray(rng.integers(0, 255, (80, 100), dtype=np.uint8)).save(folder / name)
            (folder / ".DS_Store").write_text("not an image")
    return tmp_path
