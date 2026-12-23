"""Vercel entry point. Run `python app/app.py` to use the application locally."""

from dataclasses import replace

from app.app import create_app
from app.settings import Settings

# Vercel rejects request bodies above 4.5 MB before they reach the application.
# A lower limit here lets the page explain the problem before anything is sent.
VERCEL_MAX_UPLOAD_MB = 4

settings = Settings.from_environment()
app = create_app(replace(settings, max_upload_mb=min(settings.max_upload_mb, VERCEL_MAX_UPLOAD_MB)))
