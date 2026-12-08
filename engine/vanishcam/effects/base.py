"""Base protocol for frame effects."""

from typing import Protocol

import numpy as np
from numpy.typing import NDArray


class FrameEffect(Protocol):
    """An effect that transforms a frame using a normalized alpha mask."""

    @property
    def enabled(self) -> bool: ...

    def apply(
        self,
        frame: NDArray[np.uint8],
        mask: NDArray[np.float32],
    ) -> NDArray[np.uint8]: ...
