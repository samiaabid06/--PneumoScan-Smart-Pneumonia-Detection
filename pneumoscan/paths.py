"""Project locations, resolved from this file so commands work from any directory."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "chest_xray"
CACHE_DIR = ROOT / ".cache"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EXPERIMENTS_DIR = ROOT / "experiments"
EXPERIMENTS_CONFIG = ROOT / "configs" / "experiments.toml"

# The checkpoint the application serves, and the project's first trained model.
DEFAULT_CHECKPOINT = MODELS_DIR / "pneumoscan.pt"
ORIGINAL_CHECKPOINT = MODELS_DIR / "pneumonia_model.pth"
