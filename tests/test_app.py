import io
import json

import pytest
from PIL import Image

import app.app as web
from app.app import create_app
from app.settings import Settings
from pneumoscan.inference import Predictor
from pneumoscan.model import CheckpointError, build_model, save_checkpoint
from pneumoscan.paths import DEFAULT_CHECKPOINT, REPORTS_DIR


@pytest.fixture(scope="module")
def client(checkpoint_path):
    return create_app(Settings(checkpoint=checkpoint_path, max_upload_mb=1)).test_client()


def upload(client, data, name="x.png"):
    return client.post("/api/predict", data={"file": (io.BytesIO(data), name)})


def png(image):
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def test_prediction_format(checkpoint_path, xray):
    result = Predictor.load(checkpoint_path).predict(xray)
    assert result.label in ("NORMAL", "PNEUMONIA")
    assert sum(result.probabilities.values()) == pytest.approx(1)
    assert result.confidence == result.probabilities[result.label]
    assert result.heatmap.shape == (224, 224)
    json.dumps(result.as_dict())


def test_uncertain_band_and_repeatability(checkpoint_path, xray):
    predictor = Predictor.load(checkpoint_path)
    first = predictor.predict(xray)
    assert first.probabilities == predictor.predict(xray).probabilities
    assert not first.uncertain
    predictor.checkpoint.metadata["uncertain_band"] = [0.0, 1.0]
    assert predictor.predict(xray).uncertain


def test_predictor_refuses_weights_without_a_decision_rule(tmp_path):
    save_checkpoint(tmp_path / "m.pt", build_model("simple_cnn"), {"architecture": "simple_cnn"})
    with pytest.raises(CheckpointError, match="temperature"):
        Predictor.load(tmp_path / "m.pt")


@pytest.mark.parametrize("path", ["/", "/analyze", "/performance", "/model", "/about"])
def test_pages_load(client, path):
    response = client.get(path)
    assert response.status_code == 200 and b"PneumoScan" in response.data


def test_upload_to_prediction_to_pdf(client, xray):
    response = upload(client, png(xray))
    body = response.get_json()
    assert response.status_code == 200
    assert body["original"].startswith("data:image/jpeg") and body["overlay"] != body["original"]
    pdf = client.post(f"/api/report/{body['id']}", json={"reference": "<b>sample & co"})
    assert pdf.status_code == 200 and pdf.data.startswith(b"%PDF")


def test_pdf_from_a_process_that_does_not_hold_the_result(checkpoint_path, xray):
    client = create_app(Settings(checkpoint=checkpoint_path)).test_client()
    pdf = client.post("/api/report", data={"file": (io.BytesIO(png(xray)), "x.png"), "reference": "sample"})
    assert pdf.status_code == 200 and pdf.data.startswith(b"%PDF")
    assert client.post("/api/report", data={"reference": "sample"}).status_code == 400


def test_large_uploads_are_not_written_to_disk(checkpoint_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a temporary file was opened")

    monkeypatch.setattr("tempfile.TemporaryFile", refuse)
    monkeypatch.setattr("tempfile.SpooledTemporaryFile", refuse)
    monkeypatch.setattr("werkzeug.formparser.SpooledTemporaryFile", refuse, raising=False)
    noise = png(Image.effect_noise((900, 900), 80))
    assert len(noise) > 500 * 1024
    client = create_app(Settings(checkpoint=checkpoint_path)).test_client()
    assert upload(client, noise).status_code == 200


def test_invalid_uploads(client, xray):
    assert client.post("/api/predict").status_code == 400
    assert "not a readable" in upload(client, b"hello", "x.png").get_json()["error"]
    assert upload(client, b"0" * 2_000_000).status_code == 413
    colour = upload(client, png(Image.new("RGB", (300, 300), (200, 60, 20)))).get_json()
    assert "colour photo" in colour["warnings"][0]


def test_unknown_report_and_page(client):
    assert client.post("/api/report/none", json={}).status_code == 404
    assert client.get("/missing").status_code == 404
    assert client.get("/reports/evaluation.json").status_code == 404
    assert client.get("/reports/../app/settings.py").status_code == 404


def test_missing_model_gives_an_error_and_never_a_prediction(tmp_path, xray):
    client = create_app(Settings(checkpoint=tmp_path / "none.pt")).test_client()
    response = upload(client, png(xray))
    assert response.status_code == 503 and "label" not in response.get_json()
    assert str(tmp_path) not in response.get_json()["error"]  # no local path in the browser
    assert client.get("/api/health").status_code == 503
    assert b"The model is not available" in client.get("/analyze").data


def test_metrics_of_another_checkpoint_are_not_shown(checkpoint_path, tmp_path, monkeypatch):
    (tmp_path / "evaluation.json").write_text(json.dumps({"model": {"sha256": "0" * 64}}))
    monkeypatch.setattr(web, "REPORTS_DIR", tmp_path)
    client = create_app(Settings(checkpoint=checkpoint_path)).test_client()
    assert client.get("/api/metrics").status_code == 404
    assert b"No evaluation for this model" in client.get("/performance").data


def test_app_serves_the_selected_and_evaluated_model():
    if not (DEFAULT_CHECKPOINT.is_file() and (REPORTS_DIR / "evaluation.json").is_file()):
        pytest.skip("needs a selected and evaluated model")
    served = create_app(Settings()).test_client().get("/api/health").get_json()["checkpoint_sha256"]
    for name, keys in (("selection.json", ["checkpoint_sha256"]), ("evaluation.json", ["model", "sha256"])):
        value = json.loads((REPORTS_DIR / name).read_text(encoding="utf-8"))
        for key in keys:
            value = value[key]
        assert value == served, name
