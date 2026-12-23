import numpy as np

from pneumoscan.stress import VARIANTS, stress_variants


def test_variants_keep_shape_and_change_the_image():
    images = np.random.default_rng(0).integers(40, 200, (3, 64, 64), dtype=np.uint8)
    images[:, 16:48, 16:48] //= 2
    result = stress_variants(images)
    assert list(result) == list(VARIANTS) and np.array_equal(result["original"], images)
    for name, changed in result.items():
        assert changed.shape == images.shape and changed.dtype == np.uint8
        assert name == "original" or not np.array_equal(changed, images)
    assert result["darker"].mean() < images.mean() < result["brighter"].mean()
    assert result["low contrast"].std() < images.std()
