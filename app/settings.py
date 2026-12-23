"""Application settings, read from environment variables or `.env`.

Names start with PNEUMOSCAN_ on purpose: older `.env` files contain a MODEL_PATH
that points to the original small network, which must not be served by accident.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from pneumoscan.paths import DEFAULT_CHECKPOINT, ROOT


@dataclass(frozen=True)
class Settings:
    checkpoint: Path = DEFAULT_CHECKPOINT
    device: str = "cpu"
    host: str = "127.0.0.1"
    port: int = 5000
    max_upload_mb: int = 16
    log_level: str = "INFO"

    @classmethod
    def from_environment(cls) -> "Settings":
        load_dotenv(ROOT / ".env")

        def read(name: str, default):
            return type(default)(os.environ.get(f"PNEUMOSCAN_{name}") or default)

        checkpoint = Path(read("CHECKPOINT", str(cls.checkpoint)))
        return cls(
            checkpoint=checkpoint if checkpoint.is_absolute() else ROOT / checkpoint,
            device=read("DEVICE", cls.device), host=read("HOST", cls.host),
            port=read("PORT", cls.port), max_upload_mb=read("MAX_UPLOAD_MB", cls.max_upload_mb),
            log_level=read("LOG_LEVEL", cls.log_level),
        )
