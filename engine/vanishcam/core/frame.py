"""Video frame representation and normalization."""

from dataclasses import dataclass
import time

import cv2
import numpy as np
from numpy.typing import NDArray


def normalize_bgr_image(image: NDArray[np.generic]) -> NDArray[np.uint8]:
    """Return a contiguous, three-channel, 8-bit BGR image."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Frame image must be a non-empty NumPy array")

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    elif image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Expected a grayscale, BGR, or BGRA image; got {image.shape}")

    if image.dtype != np.uint8:
        if np.issubdtype(image.dtype, np.floating):
            image = np.nan_to_num(image, nan=0.0, posinf=255.0, neginf=0.0)
        image = np.clip(image, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(image)


@dataclass(frozen=True, slots=True)
class VideoFrame:
    """A normalized BGR image with capture time and sequence metadata."""

    image: NDArray[np.uint8]
    timestamp: float
    frame_id: int

    @classmethod
    def create(
        cls,
        image: NDArray[np.generic],
        frame_id: int,
        timestamp: float | None = None,
    ) -> "VideoFrame":
        """Normalize an image and attach capture metadata."""
        normalized = normalize_bgr_image(image)
        return cls(
            image=normalized,
            timestamp=time.monotonic() if timestamp is None else timestamp,
            frame_id=frame_id,
        )

    @property
    def width(self) -> int:
        return int(self.image.shape[1])

    @property
    def height(self) -> int:
        return int(self.image.shape[0])
