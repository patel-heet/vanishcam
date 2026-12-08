"""Composable frame-processing pipeline."""

from dataclasses import dataclass
import logging
import time

import numpy as np
from numpy.typing import NDArray

from vanishcam.core.frame import VideoFrame
from vanishcam.effects.base import FrameEffect
from vanishcam.utils.metrics import RateMeter
from vanishcam.vision.mask_refiner import MaskRefiner
from vanishcam.vision.segmenter import SegmentationService

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ProcessedFrame:
    """Processing output and per-frame performance measurements."""

    original: VideoFrame
    output: NDArray[np.uint8]
    raw_mask: NDArray[np.float32] | None
    mask: NDArray[np.float32] | None
    segmentation_time_ms: float
    processing_time_ms: float
    output_fps: float
    error: str | None = None


class ProcessingPipeline:
    """Segment, refine, and optionally composite each latest camera frame."""

    def __init__(
        self,
        segmenter: SegmentationService,
        mask_refiner: MaskRefiner,
        effect: FrameEffect,
    ) -> None:
        self.segmenter = segmenter
        self.mask_refiner = mask_refiner
        self.effect = effect
        self._output_rate = RateMeter()

    def process(self, frame: VideoFrame) -> ProcessedFrame:
        """Process one frame, falling back to the original on recoverable errors."""
        start = time.perf_counter()
        segmentation_start = start
        segmentation_time_ms = 0.0
        raw_mask: NDArray[np.float32] | None = None
        mask: NDArray[np.float32] | None = None
        error_message: str | None = None

        try:
            raw_mask = self.segmenter.segment(frame.image, frame.timestamp)
            segmentation_time_ms = (time.perf_counter() - segmentation_start) * 1000
            mask = self.mask_refiner.refine(raw_mask)
            output = (
                self.effect.apply(frame.image, mask)
                if self.effect.enabled
                else frame.image.copy()
            )
        except Exception as error:
            segmentation_time_ms = (
                (time.perf_counter() - segmentation_start) * 1000
                if segmentation_time_ms == 0.0
                else segmentation_time_ms
            )
            LOGGER.exception("Recoverable frame-processing failure")
            output = frame.image.copy()
            error_message = str(error)

        processing_time_ms = (time.perf_counter() - start) * 1000
        self._output_rate.update()
        return ProcessedFrame(
            original=frame,
            output=output,
            raw_mask=raw_mask,
            mask=mask,
            segmentation_time_ms=segmentation_time_ms,
            processing_time_ms=processing_time_ms,
            output_fps=self._output_rate.fps,
            error=error_message,
        )
