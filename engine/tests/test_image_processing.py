import numpy as np
import pytest

from vanishcam.effects.disappear import DisappearEffect
from vanishcam.vision.background import BackgroundNotCapturedError, BackgroundService
from vanishcam.vision.mask_refiner import MaskRefiner
from vanishcam.vision.segmenter import SegmentationError, SegmentationService


def test_background_capture_copies_and_preserves_input() -> None:
    image = np.full((4, 6, 3), 24, dtype=np.uint8)
    background = BackgroundService()

    background.capture(image)
    image[:] = 99

    assert background.is_captured
    assert np.all(background.image == 24)
    assert not background.image.flags.writeable


def test_background_reset_discards_image() -> None:
    background = BackgroundService()
    background.capture(np.zeros((2, 3, 3), dtype=np.uint8))

    background.reset()

    assert not background.is_captured
    with pytest.raises(BackgroundNotCapturedError):
        _ = background.image


def test_background_rejects_incompatible_frame_dimensions() -> None:
    background = BackgroundService()
    background.capture(np.zeros((4, 6, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="do not match captured background"):
        background.validate_dimensions(np.zeros((5, 6, 3), dtype=np.uint8))


def test_mask_normalization_preserves_probability_mask_alignment() -> None:
    raw_mask = np.array([[0, 128], [255, 64]], dtype=np.uint8)

    result = SegmentationService.normalize_probability_mask(
        raw_mask,
        width=2,
        height=2,
    )

    assert result.shape == (2, 2)
    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0
    assert result[0, 0] == 0.0
    assert result[1, 0] == 1.0


def test_mask_normalization_rejects_mismatched_dimensions() -> None:
    with pytest.raises(SegmentationError, match="refusing to distort"):
        SegmentationService.normalize_probability_mask(
            np.ones((3, 4), dtype=np.float32),
            width=8,
            height=6,
        )


def test_mask_normalization_preserves_integer_binary_masks() -> None:
    result = SegmentationService.normalize_probability_mask(
        np.array([[0, 1]], dtype=np.uint8),
        width=2,
        height=1,
    )

    np.testing.assert_array_equal(result, np.array([[0.0, 1.0]], dtype=np.float32))


def test_mask_normalization_rejects_invalid_probability_values() -> None:
    with pytest.raises(SegmentationError, match="non-finite values"):
        SegmentationService.normalize_probability_mask(
            np.array([[np.nan]], dtype=np.float32),
            width=1,
            height=1,
        )

    with pytest.raises(SegmentationError, match="must be in \\[0, 1\\]"):
        SegmentationService.normalize_probability_mask(
            np.array([[1.5]], dtype=np.float32),
            width=1,
            height=1,
        )


def test_mask_refinement_returns_soft_normalized_mask() -> None:
    mask = np.zeros((24, 24), dtype=np.float32)
    mask[6:18, 6:18] = 1.0

    result = MaskRefiner().refine(mask)

    assert result.shape == mask.shape
    assert result.dtype == np.float32
    assert result.min() >= 0.0
    assert result.max() <= 1.0
    assert result[12, 12] == pytest.approx(1.0)
    assert 0.0 < result[5, 12] < 1.0


def test_mask_refiner_threshold_can_be_adjusted_within_valid_range() -> None:
    refiner = MaskRefiner()

    assert refiner.adjust_threshold(0.1) == pytest.approx(0.22)
    assert refiner.adjust_threshold(-0.5) == 0.0
    assert refiner.adjust_threshold(2.0) == pytest.approx(0.84)
    assert refiner.low_threshold < refiner.high_threshold


def test_mask_refiner_rejects_non_finite_threshold_adjustment() -> None:
    with pytest.raises(ValueError, match="must be finite"):
        MaskRefiner().adjust_threshold(float("nan"))


@pytest.mark.parametrize(
    ("mask_value", "expected"),
    [(1.0, (255, 0, 0)), (0.0, (0, 0, 255)), (0.5, (128, 0, 128))],
)
def test_person_mask_is_replaced_by_captured_background(
    mask_value: float,
    expected: tuple[int, int, int],
) -> None:
    background = BackgroundService()
    background.capture(np.full((3, 5, 3), (255, 0, 0), dtype=np.uint8))
    effect = DisappearEffect(background)
    effect.enable()
    current = np.full((3, 5, 3), (0, 0, 255), dtype=np.uint8)
    mask = np.full((3, 5), mask_value, dtype=np.float32)

    result = effect.apply(current, mask)

    assert result.shape == current.shape
    assert result.dtype == np.uint8
    np.testing.assert_array_equal(result[1, 2], np.array(expected, dtype=np.uint8))


def test_effect_cannot_be_enabled_without_background() -> None:
    effect = DisappearEffect(BackgroundService())

    with pytest.raises(BackgroundNotCapturedError):
        effect.enable()
    assert not effect.enabled


def test_effect_reset_disables_but_keeps_background() -> None:
    background = BackgroundService()
    background.capture(np.zeros((2, 2, 3), dtype=np.uint8))
    effect = DisappearEffect(background)
    effect.enable()

    effect.reset()

    assert not effect.enabled
    assert background.is_captured


def test_effect_rejects_mask_with_wrong_dimensions() -> None:
    background = BackgroundService()
    background.capture(np.zeros((3, 4, 3), dtype=np.uint8))
    effect = DisappearEffect(background)
    effect.enable()

    with pytest.raises(ValueError, match="Mask dimensions"):
        effect.apply(
            np.zeros((3, 4, 3), dtype=np.uint8),
            np.zeros((2, 4), dtype=np.float32),
        )
