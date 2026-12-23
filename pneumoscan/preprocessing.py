"""Image validation and preprocessing.

Training, evaluation and inference all call `to_array`, so the network always
sees pixels prepared in exactly the same way.
"""

from __future__ import annotations

import io
import warnings
from typing import BinaryIO

import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError

ALLOWED_FORMATS = ("JPEG", "PNG", "WEBP")
MIN_SIDE = 64
MAX_PIXELS = 40_000_000

# Mean difference between colour channels (0-255) above which an image is
# unlikely to be a radiograph.
COLOUR_WARNING_LEVEL = 12.0


class InvalidImageError(ValueError):
    """The supplied file cannot be analysed. The message is safe to show to users."""


def load_image(source: bytes | BinaryIO) -> Image.Image:
    """Decode and validate untrusted image data, returning an RGB image."""
    data = source if isinstance(source, bytes) else source.read()
    if not data:
        raise InvalidImageError("The file is empty.")

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            # `formats` stops Pillow from trying decoders we do not support.
            image = Image.open(io.BytesIO(data), formats=ALLOWED_FORMATS)
        width, height = image.size
        if width * height > MAX_PIXELS:
            raise InvalidImageError("The image is too large. The limit is 40 megapixels.")
        if min(width, height) < MIN_SIDE:
            raise InvalidImageError(
                f"The image is too small. Each side must be at least {MIN_SIDE} pixels."
            )
        image.load()
    except InvalidImageError:
        raise
    except UnidentifiedImageError as exc:
        raise InvalidImageError(
            "This file is not a readable JPEG, PNG or WebP image."
        ) from exc
    except Exception as exc:  # Pillow raises many types for damaged files.
        raise InvalidImageError("The image file is damaged or incomplete.") from exc

    return to_rgb(image)


def to_rgb(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation and convert to 8-bit RGB."""
    image = ImageOps.exif_transpose(image)
    if image.mode.startswith("I") or image.mode == "F":
        # 16-bit greyscale: `convert` would clip almost everything to white.
        pixels = np.asarray(image, dtype=np.float32)
        low, high = float(pixels.min()), float(pixels.max())
        scaled = (pixels - low) / max(high - low, 1.0) * 255.0
        image = Image.fromarray(scaled.astype(np.uint8))
    return image.convert("RGB")


def looks_like_colour_photo(image: Image.Image) -> bool:
    """Cheap check for images that are clearly not greyscale radiographs."""
    small = np.asarray(image.resize((64, 64)), dtype=np.float32)
    return float((small.max(axis=2) - small.min(axis=2)).mean()) > COLOUR_WARNING_LEVEL


def to_array(image: Image.Image, size: int) -> np.ndarray:
    """Convert to greyscale and resize to a (size, size) uint8 array.

    The whole radiograph is kept, so the aspect ratio is not preserved.
    """
    resized = image.convert("L").resize((size, size), Image.Resampling.BILINEAR)
    return np.array(resized, dtype=np.uint8)


def to_batch(arrays: np.ndarray | torch.Tensor, device: str | torch.device = "cpu") -> torch.Tensor:
    """Turn (n, h, w) uint8 images into an (n, 3, h, w) float batch in [0, 1]."""
    batch = torch.as_tensor(arrays).to(device, non_blocking=True).float().div(255.0)
    return batch.unsqueeze(1).expand(-1, 3, -1, -1)
