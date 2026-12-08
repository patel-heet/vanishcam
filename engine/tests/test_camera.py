import time

import cv2
import numpy as np
import pytest

from vanishcam.core.camera import CameraError, CameraService


class FakeCapture:
    def __init__(self, _index: int, _backend: int, is_open: bool = True) -> None:
        self.is_open = is_open
        self.released = False
        self.release_count = 0
        self.frame_number = 0
        self.settings: dict[int, float] = {}

    def isOpened(self) -> bool:
        return self.is_open

    def set(self, property_id: int, value: float) -> bool:
        self.settings[property_id] = value
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.released or not self.is_open:
            return False, None
        time.sleep(0.002)
        self.frame_number += 1
        image = np.full((24, 32, 3), self.frame_number % 255, dtype=np.uint8)
        return True, image

    def release(self) -> None:
        self.released = True
        self.release_count += 1


def test_camera_service_keeps_latest_frame_and_releases_device(monkeypatch) -> None:
    capture = FakeCapture(2, cv2.CAP_AVFOUNDATION)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_args: capture)
    service = CameraService(camera_index=2, width=640, height=480, target_fps=30)

    service.start()
    first = service.wait_for_frame(after_frame_id=-1, timeout=1.0)
    assert first is not None
    time.sleep(0.02)
    latest = service.wait_for_frame(after_frame_id=first.frame_id, timeout=1.0)
    service.close()

    assert latest is not None
    assert latest.frame_id > first.frame_id
    assert latest.width == 32
    assert latest.height == 24
    assert capture.settings[cv2.CAP_PROP_FRAME_WIDTH] == 640
    assert capture.settings[cv2.CAP_PROP_FRAME_HEIGHT] == 480
    assert capture.settings[cv2.CAP_PROP_FPS] == 30
    assert capture.released
    assert capture.release_count == 1
    service.close()
    assert capture.release_count == 1


def test_camera_service_reports_unavailable_device(monkeypatch) -> None:
    capture = FakeCapture(7, cv2.CAP_AVFOUNDATION, is_open=False)
    monkeypatch.setattr(cv2, "VideoCapture", lambda *_args: capture)

    with pytest.raises(CameraError, match="Camera index 7 is unavailable"):
        CameraService(camera_index=7).start()

    assert capture.released


def test_macos_discovery_does_not_probe_past_system_camera_count(monkeypatch) -> None:
    opened_indices: list[int] = []
    captures: list[FakeCapture] = []

    class ProcessResult:
        stdout = '{"SPCameraDataType": [{"_name": "Camera 0"}]}'

    def create_capture(index: int, backend: int) -> FakeCapture:
        opened_indices.append(index)
        capture = FakeCapture(index, backend)
        captures.append(capture)
        return capture

    monkeypatch.setattr(cv2, "VideoCapture", create_capture)
    monkeypatch.setattr("vanishcam.core.camera.platform.system", lambda: "Darwin")
    monkeypatch.setattr(
        "vanishcam.core.camera.subprocess.run",
        lambda *_args, **_kwargs: ProcessResult(),
    )

    devices = CameraService.discover_devices(max_index=10)

    assert devices == [0]
    assert opened_indices == [0]
    assert all(capture.released for capture in captures)
