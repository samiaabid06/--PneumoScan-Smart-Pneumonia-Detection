"""PneumoScan web application.

    python app/app.py

Uploaded images are processed in memory and never written to disk.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import sys
import threading
import uuid
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flask import Flask, Request, abort, jsonify, render_template, request, send_file, send_from_directory
from PIL import Image
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from app.pdf_generator import build_report
from app.settings import Settings
from pneumoscan.inference import Predictor
from pneumoscan.model import CheckpointError
from pneumoscan.paths import REPORTS_DIR
from pneumoscan.preprocessing import InvalidImageError, load_image

log = logging.getLogger("pneumoscan.app")
DISPLAY_SIDE = 900  # longest side of images sent back to the browser
KEPT_RESULTS = 20  # recent analyses held in memory so a PDF can be made from them


class AnalysisError(Exception):
    """No analysis was made. Carries the HTTP status to return."""

    def __init__(self, message: str, status: int) -> None:
        super().__init__(message)
        self.status = status


class MemoryRequest(Request):
    """Keeps uploads in memory. By default, Werkzeug moves files above 500 KB to a temporary file."""

    def _get_file_stream(self, total_content_length, content_type, filename=None, content_length=None):
        return io.BytesIO()  # the total size is bounded by MAX_CONTENT_LENGTH


class RecentResults:
    """Small in-memory store. Reports use the server's own result, not values sent by the browser."""

    def __init__(self, size: int) -> None:
        self._items: OrderedDict[str, dict] = OrderedDict()
        self._size, self._lock = size, threading.Lock()

    def add(self, item: dict) -> str:
        key = uuid.uuid4().hex
        with self._lock:
            self._items[key] = item
            while len(self._items) > self._size:
                self._items.popitem(last=False)
        return key

    def get(self, key: str) -> dict | None:
        with self._lock:
            return self._items.get(key)


def read_report(name: str) -> dict | None:
    """A generated report, or None if that script has not been run yet."""
    path = REPORTS_DIR / name
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def as_jpeg(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, "JPEG", quality=88)
    return buffer.getvalue()


def data_url(jpeg: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg).decode()


def create_app(settings: Settings | None = None) -> Flask:
    settings = settings or Settings.from_environment()
    app = Flask(__name__)
    app.request_class = MemoryRequest
    app.config["MAX_CONTENT_LENGTH"] = settings.max_upload_mb * 1024 * 1024
    results = RecentResults(KEPT_RESULTS)

    predictor: Predictor | None = None
    model_error: str | None = None
    try:
        predictor = Predictor.load(settings.checkpoint, settings.device)
        log.info("Loaded %s from %s on %s", predictor.name, settings.checkpoint, predictor.device)
    except (CheckpointError, RuntimeError) as exc:
        model_error = str(exc)
        log.error("No model is available at %s: %s", settings.checkpoint, exc)

    @app.context_processor
    def shared() -> dict:
        return {
            "model_ready": predictor is not None, "model_error": model_error,
            "model_name": predictor.name if predictor else None,
            "max_upload_mb": settings.max_upload_mb,
        }

    def current_evaluation() -> dict | None:
        """The evaluation, unless it was made with a different checkpoint from the one being served."""
        evaluation = read_report("evaluation.json")
        if evaluation and predictor and evaluation["model"]["sha256"] != predictor.checkpoint.sha256:
            log.warning("reports/evaluation.json belongs to another checkpoint and is not shown.")
            return None
        return evaluation

    def page(template: str, active: str, **context):
        return render_template(template, active=active, evaluation=current_evaluation(), **context)

    @app.get("/")
    def home():
        return page("home.html", "home")

    @app.get("/analyze")
    def analyze():
        return page("analyze.html", "analyze")

    @app.get("/performance")
    def performance():
        return page("performance.html", "performance", eda=read_report("eda/summary.json"),
                    selection=read_report("selection.json"), shortcuts=read_report("shortcuts.json"))

    @app.get("/model")
    def model():
        return page("model.html", "model", eda=read_report("eda/summary.json"),
                    selection=read_report("selection.json"))

    @app.get("/about")
    def about():
        return page("about.html", "about")

    @app.get("/reports/<path:name>")
    def report_file(name: str):
        if not name.endswith(".png"):
            abort(404)
        return send_from_directory(REPORTS_DIR, name)

    @app.get("/api/health")
    def health():
        if predictor is None:
            return jsonify(status="unavailable", error=model_error), 503
        return jsonify(status="ok", model=predictor.name, device=str(predictor.device),
                       checkpoint_sha256=predictor.checkpoint.sha256)

    @app.get("/api/metrics")
    def metrics():
        evaluation = current_evaluation()
        if evaluation is None:
            return jsonify(error="No evaluation exists for this model. Run scripts/evaluate.py."), 404
        return jsonify(evaluation)

    def analyse_upload() -> dict:
        """Analyse the uploaded file. The two pictures in the result are JPEG bytes."""
        if predictor is None:
            raise AnalysisError(f"No prediction was made because the model is unavailable. {model_error}", 503)
        upload = request.files.get("file")
        if upload is None or not upload.filename:
            raise AnalysisError("Choose an image to analyse.", 400)
        image = load_image(upload.stream)
        prediction = predictor.predict(image)

        shown = image.copy()
        shown.thumbnail((DISPLAY_SIDE, DISPLAY_SIDE), Image.Resampling.LANCZOS)
        original, heatmap = as_jpeg(shown), as_jpeg(predictor.overlay(shown, prediction))
        log.info("Analysed one image in %.0f ms", prediction.seconds * 1000)
        return {
            **prediction.as_dict(),
            "threshold": predictor.checkpoint.threshold,
            "uncertain_band": predictor.checkpoint.uncertain_band,
            "model": predictor.name,
            "original": original,
            "overlay": heatmap,
        }

    def send_report(result: dict, fields, key: str):
        details = {name: str(fields.get(name, "")).strip()[:80] for name in ("reference", "notes")}
        pdf = build_report(result, details)
        return send_file(pdf, mimetype="application/pdf", as_attachment=True,
                         download_name=f"pneumoscan-{key[:8]}.pdf")

    @app.post("/api/predict")
    def predict():
        result = analyse_upload()
        return jsonify({**result, "id": results.add(result), "original": data_url(result["original"]),
                        "overlay": data_url(result["overlay"])})

    @app.post("/api/report/<key>")
    def report(key: str):
        result = results.get(key)
        if result is None:
            return jsonify(error="This analysis is no longer in memory. Analyse the image again."), 404
        fields = request.get_json(silent=True)
        return send_report(result, fields if isinstance(fields, dict) else {}, key)

    @app.post("/api/report")
    def report_from_upload():
        """For hosts where the next request may reach another process that does not hold the result."""
        return send_report(analyse_upload(), request.form, uuid.uuid4().hex)

    @app.errorhandler(AnalysisError)
    def not_analysed(error: AnalysisError):
        return jsonify(error=str(error)), error.status

    @app.errorhandler(InvalidImageError)
    def invalid_image(error: InvalidImageError):
        return jsonify(error=str(error)), 400

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_error):
        return jsonify(error=f"The file is too large. The limit is {settings.max_upload_mb} MB."), 413

    @app.errorhandler(Exception)
    def unexpected(error: Exception):
        code = error.code if isinstance(error, HTTPException) else 500
        if code == 500:
            log.exception("Unhandled error")
        message = "Page not found." if code == 404 else "Something went wrong on the server."
        if request.path.startswith("/api/"):
            return jsonify(error=message), code
        return render_template("error.html", active="", message=message, code=code), code

    return app


def main() -> None:
    settings = Settings.from_environment()
    logging.basicConfig(level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    from waitress import serve

    print(f"PneumoScan is running at http://{settings.host}:{settings.port}", flush=True)
    # Waitress moves larger requests and responses to temporary files unless these limits are raised.
    in_memory = (settings.max_upload_mb + 1) * 1024 * 1024
    serve(create_app(settings), host=settings.host, port=settings.port, threads=4,
          inbuf_overflow=in_memory, outbuf_overflow=in_memory)


if __name__ == "__main__":
    main()
