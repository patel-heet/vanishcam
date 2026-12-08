import numpy as np

from vanishcam.main import _mask_overlay, _mask_preview


def test_mask_preview_does_not_mutate_source_mask() -> None:
    mask = np.array([[0.0, 0.5], [1.0, 0.25]], dtype=np.float32)
    original = mask.copy()

    preview = _mask_preview(mask, mask.shape, "RAW CONFIDENCE")

    np.testing.assert_array_equal(mask, original)
    assert preview.dtype == np.uint8
    assert preview.shape == mask.shape


def test_overlay_does_not_mutate_input_image_or_mask() -> None:
    image = np.full((4, 6, 3), 80, dtype=np.uint8)
    mask = np.zeros((4, 6), dtype=np.float32)
    mask[1:3, 2:4] = 1.0
    original_image = image.copy()
    original_mask = mask.copy()

    overlay = _mask_overlay(image, mask)

    np.testing.assert_array_equal(image, original_image)
    np.testing.assert_array_equal(mask, original_mask)
    assert overlay.shape == image.shape
    assert np.any(overlay != image)

