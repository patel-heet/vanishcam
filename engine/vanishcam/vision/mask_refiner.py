"""Confidence-mask thresholding and light edge feathering."""

import math

import cv2
import numpy as np
from numpy.typing import NDArray


class MaskRefiner:
    """Convert confidence values into a soft alpha suitable for compositing."""

    def __init__(
        self,
        low_threshold: float = 0.12,
        high_threshold: float = 0.85,
        blur_kernel_size: int = 5,
        morphology_kernel_size: int = 0,
    ) -> None:
        if not 0.0 <= low_threshold < high_threshold <= 1.0:
            raise ValueError("Mask thresholds must satisfy 0 <= low < high <= 1")
        if blur_kernel_size < 1 or blur_kernel_size % 2 == 0:
            raise ValueError("Blur kernel size must be a positive odd number")
        if morphology_kernel_size not in (0, 3, 5):
            raise ValueError("Morphology kernel size must be 0, 3, or 5")

        self.low_threshold = low_threshold
        self.high_threshold = high_threshold
        self.blur_kernel_size = blur_kernel_size
        self.morphology_kernel_size = morphology_kernel_size

    def adjust_threshold(self, delta: float) -> float:
        """Adjust the low confidence threshold without crossing the high threshold."""
        if not math.isfinite(delta):
            raise ValueError("Threshold adjustment must be finite")
        self.low_threshold = min(
            max(self.low_threshold + delta, 0.0),
            self.high_threshold - 0.01,
        )
        return self.low_threshold

    def refine(self, mask: NDArray[np.generic]) -> NDArray[np.float32]:
        """Return a finite, two-dimensional soft mask in the range [0, 1]."""
        if not isinstance(mask, np.ndarray) or mask.ndim != 2 or mask.size == 0:
            raise ValueError("Segmentation mask must be a non-empty 2D array")
        if not np.issubdtype(mask.dtype, np.number):
            raise ValueError("Segmentation mask must contain numeric values")

        confidence = mask.astype(np.float32, copy=False)
        if not np.isfinite(confidence).all():
            raise ValueError("Segmentation mask contains non-finite values")
        if confidence.min() < 0.0 or confidence.max() > 1.0:
            raise ValueError("Segmentation mask values must be normalized to [0, 1]")

        alpha = np.clip(
            (confidence - self.low_threshold)
            / (self.high_threshold - self.low_threshold),
            0.0,
            1.0,
        )
        if self.morphology_kernel_size:
            size = self.morphology_kernel_size
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            alpha = cv2.morphologyEx(alpha, cv2.MORPH_OPEN, kernel)
        if self.blur_kernel_size > 1:
            size = self.blur_kernel_size
            alpha = cv2.GaussianBlur(alpha, (size, size), 0)
        return np.clip(alpha, 0.0, 1.0).astype(np.float32, copy=False)
