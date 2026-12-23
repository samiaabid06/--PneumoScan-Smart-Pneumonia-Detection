import io

import numpy as np
import pytest
import torch
from PIL import Image

from pneumoscan.preprocessing import (
    InvalidImageError, load_image, looks_like_colour_photo, to_array, to_batch, to_rgb,
)
from pneumoscan.training import augment


def encode(image, form="PNG"):
    buffer = io.BytesIO()
    image.save(buffer, form)
    return buffer.getvalue()


@pytest.mark.parametrize("form", ["PNG", "JPEG", "WEBP"])
def test_supported_formats(xray, form):
    image = load_image(encode(xray, form))
    assert image.mode == "RGB" and image.size == xray.size


@pytest.mark.parametrize("data, message", [
    (b"", "empty"), (b"this is not an image", "not a readable"),
])
def test_rejects_non_images(data, message):
    with pytest.raises(InvalidImageError, match=message):
        load_image(data)


def test_rejects_unsupported_truncated_and_tiny_images(xray):
    with pytest.raises(InvalidImageError, match="not a readable"):
        load_image(encode(xray, "BMP"))
    with pytest.raises(InvalidImageError, match="damaged"):
        load_image(encode(xray)[:2000])
    with pytest.raises(InvalidImageError, match="too small"):
        load_image(encode(xray.resize((40, 40))))


def test_batch_shape_and_range(xray):
    array = to_array(xray, 224)
    batch = to_batch(array[None])
    assert array.shape == (224, 224) and array.dtype == np.uint8
    assert batch.shape == (1, 3, 224, 224) and 0 <= batch.min() and batch.max() <= 1
    assert torch.equal(batch[0, 0], batch[0, 2])


def test_sixteen_bit_images_keep_their_contrast():
    ramp = np.tile(np.linspace(0, 60000, 100, dtype=np.uint16), (100, 1))
    grey = np.asarray(to_rgb(Image.fromarray(ramp)))[..., 0]
    assert grey.min() == 0 and grey.max() == 255 and 120 < grey.mean() < 135


def test_colour_photo_detection(xray):
    assert not looks_like_colour_photo(xray)
    assert looks_like_colour_photo(Image.new("RGB", (100, 100), (200, 60, 20)))


def test_augmentation_changes_images_but_keeps_shape_and_range():
    batch = torch.rand(4, 3, 64, 64)
    result = augment(batch)
    assert result.shape == batch.shape and not torch.equal(result, batch)
    assert 0 <= result.min() and result.max() <= 1
