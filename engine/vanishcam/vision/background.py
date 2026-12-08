"""In-memory captured background management."""

import numpy as np
from numpy.typing import NDArray

from vanishcam.core.frame import normalize_bgr_image


class BackgroundNotCapturedError(RuntimeError):
    """Raised when an operation requires a captured background."""


class BackgroundService:
    """Store an immutable background image captured explicitly by the user."""

    def __init__(self) -> None:
        self._image: NDArray[np.uint8] | None = None

    @property
    def is_captured(self) -> bool:
        return self._image is not None

    @property
    def image(self) -> NDArray[np.uint8]:
        """Return the read-only captured image, or raise if none exists."""
        if self._image is None:
            raise BackgroundNotCapturedError("Capture a clean background first (press B).")
        return self._image

    def capture(self, image: NDArray[np.generic]) -> None:
        """Copy and preserve a background without retaining caller-owned memory."""
        background = normalize_bgr_image(image).copy()
        background.setflags(write=False)
        self._image = background

    def reset(self) -> None:
        """Discard the captured background."""
        self._image = None

    def validate_dimensions(self, image: NDArray[np.generic]) -> None:
        """Reject a frame whose dimensions do not match the stored background."""
        background = self.image
        if image.shape[:2] != background.shape[:2]:
            raise ValueError(
                "Frame dimensions "
                f"{image.shape[1]}x{image.shape[0]} do not match captured "
                f"background {background.shape[1]}x{background.shape[0]}."
            )
