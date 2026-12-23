import json
import subprocess
import sys

from PIL import Image

from pneumoscan.paths import ROOT


def predict(*arguments):
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "predict.py"), *map(str, arguments)],
        capture_output=True, text=True, timeout=120,
    )


def test_predict_script_reports_good_and_bad_files(checkpoint_path, xray, tmp_path):
    good, bad = tmp_path / "good.png", tmp_path / "bad.png"
    xray.save(good)
    bad.write_bytes(b"not an image")
    result = predict(good, bad, "--checkpoint", checkpoint_path)
    assert result.returncode == 1 and "not a readable" in result.stderr
    assert json.loads(result.stdout)["label"] in ("NORMAL", "PNEUMONIA")


def test_predict_script_saves_an_overlay(checkpoint_path, xray, tmp_path):
    xray.save(tmp_path / "x.png")
    out = tmp_path / "overlay.jpg"
    assert predict(tmp_path / "x.png", "--checkpoint", checkpoint_path, "--overlay", out).returncode == 0
    with Image.open(out) as overlay:
        assert overlay.size == xray.size


def test_predict_script_without_a_model(tmp_path):
    result = predict("x.png", "--checkpoint", tmp_path / "none.pt")
    assert result.returncode == 1 and "not found" in result.stderr and not result.stdout
