"""The Vercel entry point. A real deployment is not tested here."""

import importlib
import json
import tomllib

import pytest
from flask import Flask

from pneumoscan.paths import ROOT


@pytest.fixture
def load(checkpoint_path, monkeypatch):
    def run(limit):
        monkeypatch.setenv("PNEUMOSCAN_CHECKPOINT", str(checkpoint_path))
        monkeypatch.setenv("PNEUMOSCAN_MAX_UPLOAD_MB", str(limit))
        import wsgi
        return importlib.reload(wsgi).app
    return run


def test_entry_point_exports_a_working_app(load):
    app = load(16)
    assert isinstance(app, Flask)
    client = app.test_client()
    assert client.get("/api/health").status_code == 200
    assert client.get("/static/style.css").status_code == 200


@pytest.mark.parametrize("configured, expected", [(16, 4), (2, 2)])
def test_upload_limit_stays_below_the_vercel_limit(load, configured, expected):
    app = load(configured)
    assert app.config["MAX_CONTENT_LENGTH"] == expected * 1024 * 1024 < 4_500_000
    assert f"up to {expected} MB".encode() in app.test_client().get("/analyze").data


def test_configuration_points_to_the_entry_point():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    module, variable = project["tool"]["vercel"]["entrypoint"].split(":")
    assert (ROOT / f"{module}.py").is_file() and variable == "app"
    functions = json.loads((ROOT / "vercel.json").read_text(encoding="utf-8"))["functions"]
    assert list(functions) == [f"{module}.py"]
