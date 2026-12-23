"""Lets `python scripts/<name>.py` import the project package without installing it."""

import os
import sys
from pathlib import Path

# OpenBLAS reserves memory per thread at import: about 700 MB on a 12-thread laptop.
# Nothing here needs threaded BLAS, and training on Windows needs that memory.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
