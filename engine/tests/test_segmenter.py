import sys
from types import SimpleNamespace

import numpy as np
import pytest

from vanishcam.vision.segmenter import SegmentationService


class FakeImage:
    def __init__(self, image_format: object, data: np.ndarray) -> None:
        self.image_format = image_format
        self.data = data


class FakeMask:
    def __init__(self, data: np.ndarray) -> None:
        self.data = data

    def numpy_view(self) -> np.ndarray:
        return self.data


class FakeVideoSegmenter:
    def __init__(self, masks: list[FakeMask]) -> None:
        self.masks = masks
        self.timestamps: list[int] = []
        self.images: list[FakeImage] = []

    def segment_for_video(self, image: FakeImage, timestamp_ms: int):
        self.images.append(image)
        self.timestamps.append(timestamp_ms)
        return SimpleNamespace(confidence_masks=self.masks, category_mask=None)


def build_service(masks: list[np.ndarray]) -> tuple[SegmentationService, FakeVideoSegmenter]:
    service = object.__new__(SegmentationService)
    runner = FakeVideoSegmenter([FakeMask(mask) for mask in masks])
    service._mp = SimpleNamespace(
        Image=FakeImage,
        ImageFormat=SimpleNamespace(SRGB="srgb"),
    )
    service._segmenter = runner
    service._last_timestamp_ms = None
    return service, runner


def test_video_timestamp_uses_capture_time_and_clamps_duplicates_and_decreases() -> None:
    service = object.__new__(SegmentationService)
    service._last_timestamp_ms = None

    assert service._next_timestamp_ms(10.123) == 10123
    assert service._next_timestamp_ms(10.123) == 10124
    assert service._next_timestamp_ms(10.1) == 10125
    assert service._next_timestamp_ms(10.2) == 10200


@pytest.mark.parametrize("timestamp", [-1.0, float("nan"), float("inf")])
def test_video_timestamp_rejects_invalid_values(timestamp: float) -> None:
    service = object.__new__(SegmentationService)
    service._last_timestamp_ms = None

    with pytest.raises(ValueError, match="finite, non-negative"):
        service._next_timestamp_ms(timestamp)


@pytest.mark.parametrize("mask_count", [1, 2])
def test_video_segmentation_uses_person_mask_and_complete_rgb_frame(mask_count: int) -> None:
    height, width = 8, 12
    bgr_frame = np.empty((height, width, 3), dtype=np.uint8)
    bgr_frame[:] = (10, 20, 30)
    background_confidence = np.zeros((height, width, 1), dtype=np.float32)
    person_confidence = np.ones((height, width, 1), dtype=np.float32)
    masks = (
        [person_confidence]
        if mask_count == 1
        else [background_confidence, person_confidence]
    )
    service, runner = build_service(masks)

    result = service.segment(bgr_frame, timestamp_seconds=4.567)

    assert result.shape == (height, width)
    np.testing.assert_array_equal(result, np.ones((height, width), dtype=np.float32))
    assert runner.timestamps == [4567]
    assert len(runner.images) == 1
    assert runner.images[0].data.shape == (height, width, 3)
    np.testing.assert_array_equal(runner.images[0].data[0, 0], (30, 20, 10))
    np.testing.assert_array_equal(runner.images[0].data[-1, -1], (30, 20, 10))


def test_segmenter_initializes_with_video_running_mode(tmp_path, monkeypatch) -> None:
    model_path = tmp_path / "model.tflite"
    model_path.write_bytes(b"test")
    video_mode = object()
    options_seen: list[object] = []

    class FakeOptions:
        def __init__(self, **kwargs) -> None:
            self.kwargs = kwargs
            options_seen.append(self)

    class FakeRunner:
        @staticmethod
        def create_from_options(options):
            assert options.kwargs["running_mode"] is video_mode
            return FakeRunner()

        def close(self) -> None:
            pass

    fake_mediapipe = SimpleNamespace(
        tasks=SimpleNamespace(
            BaseOptions=lambda **kwargs: kwargs,
            vision=SimpleNamespace(
                RunningMode=SimpleNamespace(VIDEO=video_mode),
                ImageSegmenterOptions=FakeOptions,
                ImageSegmenter=FakeRunner,
            ),
        )
    )
    monkeypatch.setitem(sys.modules, "mediapipe", fake_mediapipe)

    service = SegmentationService(model_path)
    try:
        assert options_seen[0].kwargs["running_mode"] is video_mode
        assert options_seen[0].kwargs["output_confidence_masks"] is True
    finally:
        service.close()
