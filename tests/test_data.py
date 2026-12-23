import tomllib

import numpy as np
import pytest

from pneumoscan.data import (
    CLASSES, development_sets, grouped_split, load_cached, load_split, patient_group,
)
from pneumoscan.paths import EXPERIMENTS_CONFIG
from pneumoscan.training import TrainConfig

SETTINGS = {"validation_fraction": 0.2, "seed": 42, "exclude": []}


def test_loads_images_with_labels_and_skips_other_files(dataset):
    split = load_split(dataset, "train", size=32)
    assert split.images.shape == (40, 32, 32) and split.images.dtype == np.uint8
    for name, label in zip(split.names, split.labels):
        assert f"/{CLASSES[label]}/" in name


def test_missing_folder_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset folder not found"):
        load_split(tmp_path, "train", size=32)


def test_cache_matches_a_fresh_load(dataset, tmp_path):
    fresh = load_split(dataset, "test", size=32)
    for _ in range(2):  # first call writes the cache, second reads it
        cached = load_cached(dataset, tmp_path / "cache", "test", size=32)
        assert (cached.images == fresh.images).all() and cached.names == fresh.names


@pytest.mark.parametrize("name, group", [
    ("person12_virus_40.jpeg", "person12"), ("train/PNEUMONIA/person12_bacteria_4.jpeg", "person12"),
    ("NORMAL2-IM-0221-0001.jpeg", "NORMAL2-IM-0221"), ("IM-0011-0001-0002.jpeg", "IM-0011"),
    ("other.png", "other.png"),
])
def test_patient_group(name, group):
    assert patient_group(name) == group


def test_split_is_reproducible_and_shares_no_patient(dataset):
    data = load_split(dataset, "train", size=16)
    train, val = grouped_split(data, 0.2, seed=1)
    again = grouped_split(data, 0.2, seed=1)
    assert (train == again[0]).all() and (val == again[1]).all()
    assert sorted([*train, *val]) == list(range(len(data)))
    groups = [patient_group(n) for n in data.names]
    assert not {groups[i] for i in train} & {groups[i] for i in val}
    assert set(data.labels[val]) == {0, 1}


def test_development_sets_never_contain_test_or_excluded_images(dataset, tmp_path):
    excluded = "train/NORMAL/IM-0000-0000.jpeg"
    sets = development_sets(dataset, tmp_path / "c", 16, {**SETTINGS, "exclude": [excluded]})
    names = sets[0].names + sets[1].names
    assert len(names) == 79 and excluded not in names
    assert not any(n.startswith("test/") for n in names)


def test_every_configured_experiment_is_valid():
    settings = tomllib.loads(EXPERIMENTS_CONFIG.read_text())
    for values in settings["runs"].values():
        TrainConfig(**{**settings["defaults"], **values})
