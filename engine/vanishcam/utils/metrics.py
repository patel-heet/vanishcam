"""Bounded rolling performance measurements."""

from collections import deque
import time


class RateMeter:
    """Calculate an FPS estimate from a bounded window of event timestamps."""

    def __init__(self, window_size: int = 60) -> None:
        if window_size < 2:
            raise ValueError("Rate meter window must contain at least two samples")
        self._timestamps: deque[float] = deque(maxlen=window_size)

    def update(self, timestamp: float | None = None) -> None:
        """Record one event timestamp."""
        self._timestamps.append(time.monotonic() if timestamp is None else timestamp)

    @property
    def fps(self) -> float:
        """Return the rolling events-per-second rate, or zero with too few events."""
        if len(self._timestamps) < 2:
            return 0.0
        elapsed = self._timestamps[-1] - self._timestamps[0]
        return (len(self._timestamps) - 1) / elapsed if elapsed > 0 else 0.0
