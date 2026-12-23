"""Dataset loading and patient-grouped splitting."""

from __future__ import annotations

import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .preprocessing import to_array, to_rgb

CLASSES = ("NORMAL", "PNEUMONIA")  # index = label
EXTENSIONS = {".jpeg", ".jpg", ".png"}


@dataclass
class Split:
    images: np.ndarray  # (n, size, size) uint8 greyscale
    labels: np.ndarray  # (n,) 0 = normal, 1 = pneumonia
    names: list[str]  # paths relative to the dataset folder

    def __len__(self) -> int:
        return len(self.labels)

    def subset(self, index: np.ndarray) -> "Split":
        return Split(self.images[index], self.labels[index], [self.names[i] for i in index])


def list_images(data_dir: Path, split: str) -> list[tuple[Path, int]]:
    items = []
    for label, name in enumerate(CLASSES):
        folder = data_dir / split / name
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Dataset folder not found: {folder}. See README.md for setup."
            )
        items += [(p, label) for p in sorted(folder.iterdir()) if p.suffix.lower() in EXTENSIONS]
    if not items:
        raise FileNotFoundError(f"No images found under {data_dir / split}")
    return items


def _read(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as image:
        return to_array(to_rgb(image), size)


def load_split(data_dir: Path, *splits: str, size: int, workers: int = 8) -> Split:
    """Load one or more folders into memory at network resolution."""
    data_dir = Path(data_dir)
    items = [item for split in splits for item in list_images(data_dir, split)]
    with ThreadPoolExecutor(workers) as pool:
        images = list(pool.map(lambda item: _read(item[0], size), items))
    return Split(
        np.stack(images),
        np.array([label for _, label in items], dtype=np.int64),
        [path.relative_to(data_dir).as_posix() for path, _ in items],
    )


def load_cached(data_dir: Path, cache_dir: Path, *splits: str, size: int) -> Split:
    """`load_split`, kept on disk because decoding the full-size JPEGs dominates start-up.

    Images are memory-mapped, so only the rows that are used take up memory.
    """
    data_dir, cache_dir = Path(data_dir), Path(cache_dir)
    listing = "".join(
        f"{path.relative_to(data_dir).as_posix()}:{path.stat().st_size};"
        for split in splits for path, _ in list_images(data_dir, split)
    )
    key = hashlib.sha256(listing.encode()).hexdigest()[:12]
    path = cache_dir / f"{'-'.join(splits)}_{size}_{key}.npy"
    if not path.is_file():
        cache_dir.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".partial.npy")
        np.save(partial, load_split(data_dir, *splits, size=size).images)
        partial.replace(path)  # an interrupted run never leaves a half-written cache
    items = [item for split in splits for item in list_images(data_dir, split)]
    return Split(
        np.load(path, mmap_mode="r"),
        np.array([label for _, label in items], dtype=np.int64),
        [p.relative_to(data_dir).as_posix() for p, _ in items],
    )


def patient_group(filename: str) -> str:
    """Patient key derived from a file name.

    `person12_virus_40.jpeg` -> `person12`; `NORMAL2-IM-0221-0001.jpeg` -> `NORMAL2-IM-0221`.
    Viral and bacterial images sharing a number are kept together. That is
    conservative: the numbering appears to be separate for each type.
    """
    name = filename.rsplit("/", 1)[-1]
    match = re.match(r"(person\d+|(?:NORMAL2-)?IM-\d+)", name)
    return match.group(1) if match else name


def development_sets(
    data_dir: Path, cache_dir: Path, size: int, settings: dict
) -> tuple[Split, Split]:
    """Patient-grouped training and validation sets, as configured in experiments.toml.

    The published validation folder has 16 images, too few to select on, so it is
    merged with the training folder and a larger validation set is drawn.
    """
    pool = load_cached(data_dir, cache_dir, "train", "val", size=size)
    kept = np.flatnonzero(~np.isin(pool.names, settings["exclude"]))
    listing = Split(np.empty(len(kept)), pool.labels[kept], [pool.names[i] for i in kept])
    train_idx, val_idx = grouped_split(listing, settings["validation_fraction"], settings["seed"])
    return pool.subset(kept[train_idx]), pool.subset(kept[val_idx])


def grouped_split(split: Split, fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (train, validation) indices, stratified by class with no shared patient."""
    rng = np.random.default_rng(seed)
    groups = np.array([patient_group(name) for name in split.names])
    held_out: set[str] = set()
    for label in range(len(CLASSES)):
        members = groups[split.labels == label]
        names, counts = np.unique(members, return_counts=True)
        order = rng.permutation(len(names))
        cumulative = np.cumsum(counts[order])
        cut = int(np.searchsorted(cumulative, fraction * len(members))) + 1
        held_out.update(names[order[:cut]])
    mask = np.isin(groups, list(held_out))
    return np.flatnonzero(~mask), np.flatnonzero(mask)
