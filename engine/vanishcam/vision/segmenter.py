"""MediaPipe Tasks Image Segmenter integration."""

import logging
import math
from pathlib import Path

import cv2
import numpy as np
from numpy.typing import NDArray

LOGGER = logging.getLogger(__name__)


class SegmentationError(RuntimeError):
    """Raised when MediaPipe cannot initialize or return a valid person mask."""


class SegmentationService:
    """Run MediaPipe's local selfie segmentation model on BGR frames."""

    DEFAULT_MODEL_PATH = (
        Path(__file__).resolve().parents[2]
        / "models"
        / "selfie_segmenter_landscape.tflite"
    )

    def __init__(self, model_path: str | Path | None = None) -> None:
        self.model_path = Path(model_path or self.DEFAULT_MODEL_PATH).expanduser()
        self._last_timestamp_ms: int | None = None
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"MediaPipe model not found: {self.model_path}. See engine/README.md "
                "for the documented model download command."
            )

        try:
            import mediapipe as mp

            options = mp.tasks.vision.ImageSegmenterOptions(
                base_options=mp.tasks.BaseOptions(
                    model_asset_path=str(self.model_path)
                ),
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                output_category_mask=True,
                output_confidence_masks=True,
            )
            self._mp = mp
            self._segmenter = mp.tasks.vision.ImageSegmenter.create_from_options(options)
        except Exception as error:
            raise SegmentationError(
                f"Could not initialize MediaPipe Image Segmenter with "
                f"{self.model_path}: {error}"
            ) from error

    def segment(
        self,
        bgr_image: NDArray[np.uint8],
        timestamp_seconds: float,
    ) -> NDArray[np.float32]:
        """Return the model's person confidence mask aligned to the input frame."""
        if (
            not isinstance(bgr_image, np.ndarray)
            or bgr_image.ndim != 3
            or bgr_image.shape[2] != 3
            or bgr_image.dtype != np.uint8
        ):
            raise ValueError("Segmenter input must be a uint8 BGR image")

        try:
            timestamp_ms = self._next_timestamp_ms(timestamp_seconds)
            rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
            mp_image = self._mp.Image(
                image_format=self._mp.ImageFormat.SRGB,
                data=np.ascontiguousarray(rgb_image),
            )
            result = self._segmenter.segment_for_video(mp_image, timestamp_ms)
            masks = result.confidence_masks
            if masks:
                # The documented selfie model emits one person-confidence mask.
                # Some Image Segmenter models emit background and person channels.
                person_index = 1 if len(masks) == 2 else 0
                if len(masks) not in (1, 2):
                    raise SegmentationError(
                        f"Expected one person mask or background/person masks; "
                        f"received {len(masks)} confidence masks."
                    )
                raw_mask = masks[person_index].numpy_view()
                return self.normalize_probability_mask(
                    raw_mask,
                    width=bgr_image.shape[1],
                    height=bgr_image.shape[0],
                )

            category_mask = result.category_mask
            if category_mask is not None:
                categories = np.asarray(category_mask.numpy_view())
                if categories.ndim == 3 and categories.shape[2] == 1:
                    categories = categories[:, :, 0]
                if categories.ndim != 2:
                    raise SegmentationError(
                        f"Unexpected category mask shape: {categories.shape}"
                    )
                return self.normalize_probability_mask(
                    categories == 1,
                    width=bgr_image.shape[1],
                    height=bgr_image.shape[0],
                )
            raise SegmentationError("MediaPipe returned no confidence or category mask")
        except SegmentationError:
            raise
        except Exception as error:
            raise SegmentationError(f"MediaPipe segmentation failed: {error}") from error

    def _next_timestamp_ms(self, timestamp_seconds: float) -> int:
        """Convert capture time to strictly increasing MediaPipe milliseconds."""
        if not math.isfinite(timestamp_seconds) or timestamp_seconds < 0:
            raise ValueError("Frame timestamp must be a finite, non-negative value")

        timestamp_ms = int(timestamp_seconds * 1000)
        if self._last_timestamp_ms is not None:
            if timestamp_ms <= self._last_timestamp_ms:
                LOGGER.debug(
                    "Advancing non-increasing video timestamp %d after %d",
                    timestamp_ms,
                    self._last_timestamp_ms,
                )
                timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms
        return timestamp_ms

    @staticmethod
    def normalize_probability_mask(
        mask: NDArray[np.generic],
        width: int,
        height: int,
    ) -> NDArray[np.float32]:
        """Validate, normalize, and align a segmentation output to frame size."""
        if not isinstance(mask, np.ndarray) or mask.size == 0:
            raise SegmentationError("Segmentation output is empty or not a NumPy array")
        if mask.ndim == 3 and mask.shape[2] == 1:
            mask = mask[:, :, 0]
        if mask.ndim != 2:
            raise SegmentationError(f"Expected a single-channel mask; got {mask.shape}")

        if mask.dtype == np.bool_:
            normalized = mask.astype(np.float32)
        elif np.issubdtype(mask.dtype, np.integer):
            if mask.min() < 0 or mask.max() > 255:
                raise SegmentationError("Integer mask values must be in [0, 255]")
            scale = 1.0 if mask.max() <= 1 else 255.0
            normalized = mask.astype(np.float32) / scale
        elif np.issubdtype(mask.dtype, np.floating):
            normalized = mask.astype(np.float32, copy=False)
            if not np.isfinite(normalized).all():
                raise SegmentationError("Segmentation mask contains non-finite values")
            if normalized.min() < 0.0 or normalized.max() > 1.0:
                raise SegmentationError(
                    "Floating-point confidence mask values must be in [0, 1]"
                )
        else:
            raise SegmentationError(f"Unsupported segmentation dtype: {mask.dtype}")

        if normalized.shape != (height, width):
            raise SegmentationError(
                f"Mask dimensions {normalized.shape[1]}x{normalized.shape[0]} "
                f"do not match input frame {width}x{height}; refusing to distort "
                "the mask."
            )
        if not np.isfinite(normalized).all():
            raise SegmentationError("Segmentation mask contains non-finite values")
        return np.clip(normalized, 0.0, 1.0).astype(np.float32, copy=False)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._segmenter.close()

    def __enter__(self) -> "SegmentationService":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
