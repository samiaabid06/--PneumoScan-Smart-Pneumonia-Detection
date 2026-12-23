import numpy as np
import pytest
import torch
from PIL import Image

from conftest import METADATA
from pneumoscan.data import Split
from pneumoscan.explain import describe_regions, grad_cam, overlay
from pneumoscan.model import CheckpointError, build_model, load_checkpoint, save_checkpoint
from pneumoscan.training import TrainConfig, prepare_stage, seed_everything, train, weight_change


@pytest.mark.parametrize("name, size", [
    ("simple_cnn", 64), ("resnet18", 224), ("resnet50", 224), ("efficientnet_b0", 224),
])
def test_each_architecture_gives_one_logit_and_a_heatmap(name, size):
    model = build_model(name).eval()
    batch = torch.rand(1, 3, size, size)
    with torch.inference_mode():
        assert model(batch).shape == (1, 1)
    for positive in (True, False):
        heat, logit = grad_cam(model, batch, positive)
        assert heat.shape == (size, size) and heat.min() >= 0 and heat.max() <= 1
        assert np.isfinite(logit)


def test_unknown_architecture():
    with pytest.raises(ValueError, match="Unknown architecture"):
        build_model("vgg")


def test_stages_unfreeze_only_the_requested_layers():
    model = build_model("resnet18")
    config = TrainConfig(pretrained=False, unfreeze_blocks=2, backbone_learning_rate=1e-4, head_learning_rate=1e-3)

    def trainable():
        return {n.split(".")[1] for n, p in model.named_parameters() if p.requires_grad}

    prepare_stage(model, config, stage=1)
    assert trainable() == {"fc"}
    _, groups = prepare_stage(model, config, stage=2)
    assert trainable() == {"fc", "layer4", "layer3"}
    assert {g["name"]: g["lr"] for g in groups} == {"backbone": 1e-4, "head": pytest.approx(1e-4)}


def test_fine_tuning_changes_unfrozen_blocks_and_nothing_else():
    images = np.random.default_rng(0).integers(0, 90, (8, 224, 224), dtype=np.uint8)
    labels = np.array([0, 1] * 4)
    images[labels == 1] += 120  # separable, so stage 2 improves on stage 1
    data = Split(images, labels, [str(i) for i in range(8)])
    config = TrainConfig(pretrained=False, head_epochs=1, epochs=2, batch_size=4, unfreeze_blocks=1,
                         backbone_learning_rate=1e-3, augment=False)
    model, history = train(data, data, config, log=lambda _: None)
    assert [row["stage"] for row in history] == [1, 2, 2]

    seed_everything(config.seed)
    start = build_model("resnet18", False, config.dropout).state_dict()
    best_stage = min(history, key=lambda r: r["val_loss"])["stage"]
    change = weight_change(model, start)
    assert change["head"] > 0 and change["layer3"] == change["layer2"] == change["layer1"] == 0
    assert (change["layer4"] > 0) == (best_stage == 2)
    # Batch-norm statistics of frozen layers must not drift either.
    assert torch.equal(model.state_dict()["backbone.bn1.running_mean"], start["backbone.bn1.running_mean"])


def test_checkpoint_round_trip(tmp_path):
    model = build_model("simple_cnn").eval()
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, {**METADATA, "architecture": "simple_cnn", "threshold": 0.7})
    loaded = load_checkpoint(path)
    batch = torch.rand(2, 3, 64, 64)
    assert torch.equal(model(batch), loaded.model(batch))
    assert loaded.threshold == 0.7 and len(loaded.sha256) == 64


def test_checkpoint_stores_shared_layers_once(tmp_path):
    model = build_model("resnet18").eval()
    path = tmp_path / "m.pt"
    save_checkpoint(path, model, METADATA)
    assert path.stat().st_size < sum(p.numel() for p in model.parameters()) * 4 * 1.02
    batch = torch.rand(1, 3, 224, 224)
    with torch.inference_mode():
        assert torch.equal(model(batch), load_checkpoint(path).model(batch))


def test_bad_checkpoints_raise_a_clear_error(tmp_path):
    with pytest.raises(CheckpointError, match="not found"):
        load_checkpoint(tmp_path / "none.pt")
    (tmp_path / "junk.pt").write_bytes(b"junk")
    with pytest.raises(CheckpointError, match="damaged or incompatible"):
        load_checkpoint(tmp_path / "junk.pt")
    torch.save({"state_dict": build_model("simple_cnn").state_dict(), "metadata": METADATA}, tmp_path / "wrong.pt")
    with pytest.raises(CheckpointError, match="damaged or incompatible"):
        load_checkpoint(tmp_path / "wrong.pt")


def test_region_description_and_overlay(xray):
    heat = np.zeros((90, 90), dtype=np.float32)
    heat[65:80, 10:40] = 1
    result = describe_regions(heat)
    assert result["zones"][0] == {"zone": "lower left", "share": 1.0}
    assert not result["edge_warning"]
    edge = np.zeros((90, 90), dtype=np.float32)
    edge[:5] = 1
    assert describe_regions(edge)["edge_warning"]
    assert describe_regions(np.zeros((9, 9)))["zones"] == []
    assert overlay(xray, heat).size == xray.size


def test_overlay_lines_up_with_a_non_square_image():
    grey = Image.new("RGB", (400, 200), (128, 128, 128))
    heat = np.zeros((224, 224), dtype=np.float32)
    heat[112:, 112:] = 1  # lower right quarter
    changed = np.abs(np.asarray(overlay(grey, heat)).astype(int) - 128).sum(axis=2)
    assert changed[150, 350] > 100
    assert changed[150, 350] > 3 * max(changed[50, 50], changed[50, 350], changed[150, 50])
