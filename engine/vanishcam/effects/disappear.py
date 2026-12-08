"""Background replacement disappearance effect."""

import numpy as np
from numpy.typing import NDArray

from vanishcam.vision.background import BackgroundNotCapturedError, BackgroundService


class DisappearEffect:
    """Replace the segmented person with the captured clean background."""

    def __init__(self, background: BackgroundService) -> None:
        self.background = background
        self._enabled = False

    @property
    def enabled(self) -> bool:
        return self._enabled

    def enable(self) -> None:
        """Enable the effect only when a background has been captured."""
        if not self.background.is_captured:
            raise BackgroundNotCapturedError("Capture a clean background before enabling (B).")
        self._enabled = True

    def disable(self) -> None:
        """Disable compositing while retaining the captured background."""
        self._enabled = False

    def toggle(self) -> bool:
        """Toggle the effect and return its resulting enabled state."""
        if self._enabled:
            self.disable()
        else:
            self.enable()
        return self._enabled

    def reset(self) -> None:
        """Return the effect to its inactive state without discarding the background."""
        self.disable()

    def apply(
        self,
        frame: NDArray[np.uint8],
        mask: NDArray[np.float32],
    ) -> NDArray[np.uint8]:
        """Composite background pixels over the segmented person region."""
        background = self.background.image
        self.background.validate_dimensions(frame)
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError("Current frame must be a uint8 BGR image")
        if mask.ndim != 2 or mask.shape != frame.shape[:2]:
            raise ValueError("Mask dimensions must match the current frame")
        if not np.isfinite(mask).all() or mask.min() < 0.0 or mask.max() > 1.0:
            raise ValueError("Mask values must be finite and normalized to [0, 1]")

        alpha = mask.astype(np.float32, copy=False)[:, :, np.newaxis]
        composite = (
            (1.0 - alpha) * frame.astype(np.float32)
            + alpha * background.astype(np.float32)
        )
        return np.rint(np.clip(composite, 0.0, 255.0)).astype(np.uint8)
