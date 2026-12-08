"""Platform-aware camera discovery and latest-frame capture."""

import json
import logging
import platform
import subprocess
import threading
import time
from typing import ClassVar

import cv2

from vanishcam.core.frame import VideoFrame
from vanishcam.utils.metrics import RateMeter

LOGGER = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when a camera cannot be opened or stops providing frames."""


class CameraService:
    """Capture camera frames on a thread while retaining only the latest one."""

    FAILURE_LIMIT: ClassVar[int] = 8

    def __init__(
        self,
        camera_index: int,
        width: int = 1280,
        height: int = 720,
        target_fps: int = 30,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.target_fps = target_fps
        self._capture: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._condition = threading.Condition()
        self._latest_frame: VideoFrame | None = None
        self._capture_error: CameraError | None = None
        self._next_frame_id = 0
        self._capture_rate = RateMeter()

    @staticmethod
    def backend() -> int:
        """Return the preferred OpenCV backend for the current platform."""
        system = platform.system()
        if system == "Darwin":
            return cv2.CAP_AVFOUNDATION
        if system == "Windows":
            return cv2.CAP_DSHOW
        if system == "Linux":
            return cv2.CAP_V4L2
        return cv2.CAP_ANY

    @classmethod
    def discover_devices(cls, max_index: int = 10) -> list[int]:
        """Probe camera indices and return devices that deliver a frame."""
        found: list[int] = []
        backend = cls.backend()
        if platform.system() == "Darwin":
            try:
                camera_info = subprocess.run(
                    ["system_profiler", "-json", "SPCameraDataType"],
                    check=True,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                camera_count = len(
                    json.loads(camera_info.stdout).get("SPCameraDataType", [])
                )
            except (
                OSError,
                subprocess.SubprocessError,
                json.JSONDecodeError,
            ) as error:
                LOGGER.error("Unable to enumerate macOS cameras: %s", error)
                return found
            indices = range(min(camera_count, max_index))
        else:
            indices = range(max_index)

        for index in indices:
            capture: cv2.VideoCapture | None = None
            try:
                capture = cv2.VideoCapture(index, backend)
                if not capture.isOpened():
                    continue
                for _ in range(5):
                    ok, image = capture.read()
                    if ok and image is not None and image.size:
                        found.append(index)
                        break
                    time.sleep(0.05)
            except cv2.error as error:
                LOGGER.debug("Camera probe %d failed: %s", index, error)
            finally:
                if capture is not None:
                    capture.release()
        return found

    def start(self, timeout: float = 5.0) -> None:
        """Open the configured device and wait for its first frame."""
        if self._thread is not None:
            raise RuntimeError("Camera service has already been started")
        try:
            capture = cv2.VideoCapture(self.camera_index, self.backend())
        except cv2.error as error:
            raise CameraError(f"Could not open camera {self.camera_index}: {error}") from error

        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Camera index {self.camera_index} is unavailable. Check camera "
                "permissions, close other camera apps, and run --list-cameras."
            )

        capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        capture.set(cv2.CAP_PROP_FPS, self.target_fps)
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._capture = capture
        self._thread = threading.Thread(
            target=self._capture_loop,
            name=f"vanishcam-camera-{self.camera_index}",
            daemon=True,
        )
        self._thread.start()

        try:
            first_frame = self.wait_for_frame(after_frame_id=-1, timeout=timeout)
        except CameraError:
            self.close()
            raise
        if first_frame is None:
            self.close()
            raise CameraError(
                f"Camera {self.camera_index} opened but delivered no frames. "
                "Check camera permission and connection."
            )

    def _capture_loop(self) -> None:
        capture = self._capture
        assert capture is not None
        failures = 0
        try:
            while not self._stop.is_set():
                try:
                    ok, image = capture.read()
                except cv2.error as error:
                    self._set_error(CameraError(f"Camera read failed: {error}"))
                    break

                if not ok or image is None:
                    failures += 1
                    if failures >= self.FAILURE_LIMIT:
                        self._set_error(
                            CameraError(
                                f"Camera {self.camera_index} stopped delivering frames; "
                                "it may have disconnected."
                            )
                        )
                        break
                    time.sleep(0.02)
                    continue

                failures = 0
                try:
                    self._next_frame_id += 1
                    frame = VideoFrame.create(image, frame_id=self._next_frame_id)
                except (TypeError, ValueError) as error:
                    self._set_error(CameraError(f"Camera returned an invalid frame: {error}"))
                    break

                self._capture_rate.update(frame.timestamp)
                with self._condition:
                    self._latest_frame = frame
                    self._condition.notify_all()
        finally:
            capture.release()

    def _set_error(self, error: CameraError) -> None:
        with self._condition:
            self._capture_error = error
            self._condition.notify_all()

    def wait_for_frame(
        self,
        after_frame_id: int,
        timeout: float = 1.0,
    ) -> VideoFrame | None:
        """Wait for a newer frame without queueing intervening frames."""
        deadline = time.monotonic() + timeout
        with self._condition:
            while (
                self._latest_frame is None
                or self._latest_frame.frame_id <= after_frame_id
            ):
                if self._capture_error is not None:
                    raise self._capture_error
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)
            return self._latest_frame

    @property
    def capture_fps(self) -> float:
        """Return the measured rolling camera capture rate."""
        return self._capture_rate.fps

    def close(self) -> None:
        """Stop capture and release camera resources."""
        self._stop.set()
        if self._thread is None and self._capture is not None:
            self._capture.release()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            if self._thread.is_alive():
                raise CameraError(
                    "Camera capture did not stop within 5 seconds; the capture "
                    "thread will release its device when the read returns."
                )
        self._capture = None
        self._thread = None

    def __enter__(self) -> "CameraService":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
