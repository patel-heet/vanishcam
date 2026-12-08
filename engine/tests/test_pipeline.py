import numpy as np

from vanishcam.core.frame import VideoFrame
from vanishcam.core.pipeline import ProcessingPipeline
from vanishcam.effects.disappear import DisappearEffect
from vanishcam.vision.background import BackgroundService
from vanishcam.vision.mask_refiner import MaskRefiner


class StubSegmenter:
    def __init__(self) -> None:
        self.timestamps: list[float] = []

    def segment(self, image: np.ndarray, timestamp_seconds: float) -> np.ndarray:
        self.timestamps.append(timestamp_seconds)
        return np.ones(image.shape[:2], dtype=np.float32)


class FailingSegmenter:
    def segment(self, image: np.ndarray, timestamp_seconds: float) -> np.ndarray:
        _ = image, timestamp_seconds
        raise RuntimeError("synthetic segmentation error")


def test_pipeline_processes_synthetic_frame() -> None:
    frame = VideoFrame.create(
        np.full((12, 16, 3), 70, dtype=np.uint8),
        frame_id=1,
        timestamp=1.0,
    )
    segmenter = StubSegmenter()
    pipeline = ProcessingPipeline(
        segmenter,  # type: ignore[arg-type]
        MaskRefiner(blur_kernel_size=1),
        DisappearEffect(BackgroundService()),
    )

    result = pipeline.process(frame)

    assert result.output.shape == frame.image.shape
    assert result.raw_mask is not None
    assert result.mask is not None
    assert result.mask is not result.raw_mask
    assert segmenter.timestamps == [frame.timestamp]
    assert result.segmentation_time_ms >= 0
    assert result.processing_time_ms >= 0


def test_pipeline_recovers_from_segmentation_error(caplog) -> None:
    image = np.full((8, 10, 3), 80, dtype=np.uint8)
    frame = VideoFrame.create(image, frame_id=1, timestamp=1.0)
    pipeline = ProcessingPipeline(
        FailingSegmenter(),  # type: ignore[arg-type]
        MaskRefiner(),
        DisappearEffect(BackgroundService()),
    )

    result = pipeline.process(frame)

    np.testing.assert_array_equal(result.output, image)
    assert result.raw_mask is None
    assert result.error == "synthetic segmentation error"
    assert "Recoverable frame-processing failure" in caplog.text
