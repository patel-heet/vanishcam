"""OpenCV preview application for the VanishCam disappearance effect."""

import argparse
import logging
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from vanishcam.core.camera import CameraError, CameraService
from vanishcam.core.pipeline import ProcessedFrame, ProcessingPipeline
from vanishcam.effects.disappear import DisappearEffect
from vanishcam.utils.logging import configure_logging
from vanishcam.vision.background import BackgroundNotCapturedError, BackgroundService
from vanishcam.vision.mask_refiner import MaskRefiner
from vanishcam.vision.segmenter import SegmentationError, SegmentationService

LOGGER = logging.getLogger(__name__)
ORIGINAL_WINDOW = "VanishCam - Camera"
OUTPUT_WINDOW = "VanishCam - Disappearance"
RAW_MASK_WINDOW = "VanishCam - Raw Confidence"
REFINED_MASK_WINDOW = "VanishCam - Refined Mask"
OVERLAY_WINDOW = "VanishCam - Mask Overlay"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options."""
    parser = argparse.ArgumentParser(description="Local webcam disappearance effect")
    parser.add_argument("--camera", type=int, help="Camera index from --list-cameras")
    parser.add_argument(
        "--list-cameras",
        action="store_true",
        help="Probe and print available camera indices, then exit",
    )
    parser.add_argument("--width", type=int, default=1280, help="Requested width")
    parser.add_argument("--height", type=int, default=720, help="Requested height")
    parser.add_argument("--fps", type=int, default=30, help="Requested camera FPS")
    parser.add_argument(
        "--model",
        type=Path,
        default=SegmentationService.DEFAULT_MODEL_PATH,
        help="Path to a MediaPipe Image Segmenter model",
    )
    parser.add_argument("--log-level", default="INFO", help="DEBUG, INFO, WARNING, ERROR")
    return parser.parse_args(argv)


def _draw_status(
    image: np.ndarray,
    lines: list[str],
    color: tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Draw readable status lines onto a copy of the preview image."""
    preview = image.copy()
    line_height = 24
    panel_height = 12 + line_height * len(lines)
    cv2.rectangle(preview, (8, 8), (470, panel_height), (0, 0, 0), thickness=-1)
    for index, line in enumerate(lines):
        cv2.putText(
            preview,
            line,
            (18, 30 + index * line_height),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            1,
            cv2.LINE_AA,
        )
    return preview


def _get_status_lines(
    pipeline: ProcessingPipeline,
    result: ProcessedFrame,
    camera: CameraService,
    background: BackgroundService,
    mask_refiner: MaskRefiner,
    message: str,
) -> list[str]:
    active_text = "ON" if pipeline.effect.enabled else "OFF"
    background_text = "captured" if background.is_captured else "not captured"
    lines = [
        f"Camera {camera.camera_index} | Capture {camera.capture_fps:.1f} FPS",
        f"Background: {background_text} | Effect: {active_text}",
        f"Segmentation: {result.segmentation_time_ms:.1f} ms",
        f"Processing: {result.processing_time_ms:.1f} ms | Output {result.output_fps:.1f} FPS",
        f"Confidence threshold: {mask_refiner.low_threshold:.2f} "
        f"(upper {mask_refiner.high_threshold:.2f})",
        message
        or "B bg | E effect | R recapture | M masks | O overlay | [/] threshold | Q quit",
    ]
    if result.error:
        lines.append(f"Frame fallback: {result.error[:56]}")
    return lines


def _mask_preview(
    mask: np.ndarray | None,
    shape: tuple[int, int],
    label: str,
) -> np.ndarray:
    """Create a labeled grayscale visualization without modifying the mask."""
    if mask is None:
        preview = np.zeros(shape, dtype=np.uint8)
    else:
        preview = np.rint(np.clip(mask, 0.0, 1.0) * 255).astype(np.uint8)
    cv2.putText(
        preview,
        label,
        (12, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        255,
        2,
        cv2.LINE_AA,
    )
    return preview


def _mask_overlay(image: np.ndarray, mask: np.ndarray | None) -> np.ndarray:
    """Blend the refined person mask in green over a copy of the input image."""
    if mask is None:
        return image.copy()
    alpha = np.clip(mask, 0.0, 1.0)[:, :, np.newaxis] * 0.45
    green = np.zeros_like(image, dtype=np.float32)
    green[:, :, 1] = 255.0
    overlay = image.astype(np.float32) * (1.0 - alpha) + green * alpha
    return np.rint(np.clip(overlay, 0.0, 255.0)).astype(np.uint8)


def _window_is_open(name: str) -> bool:
    try:
        return cv2.getWindowProperty(name, cv2.WND_PROP_VISIBLE) >= 1
    except cv2.error:
        return False


def run(args: argparse.Namespace) -> int:
    """Run the camera, segmentation pipeline, previews, and keyboard controls."""
    if args.list_cameras:
        devices = CameraService.discover_devices()
        if not devices:
            print("No cameras returned frames. Check OS camera permission and connection.")
            return 1
        print("Available camera indices: " + ", ".join(map(str, devices)))
        return 0

    camera_index = args.camera
    if camera_index is None:
        devices = CameraService.discover_devices()
        if not devices:
            LOGGER.error(
                "No cameras returned frames. Check camera permission or specify --camera."
            )
            return 1
        camera_index = devices[0]
        LOGGER.info("Automatically selected available camera index %d", camera_index)

    background = BackgroundService()
    effect = DisappearEffect(background)
    camera = CameraService(
        camera_index,
        width=args.width,
        height=args.height,
        target_fps=args.fps,
    )
    segmenter: SegmentationService | None = None
    windows_created = False

    try:
        segmenter = SegmentationService(args.model)
        mask_refiner = MaskRefiner()
        pipeline = ProcessingPipeline(segmenter, mask_refiner, effect)
        camera.start()

        cv2.namedWindow(ORIGINAL_WINDOW, cv2.WINDOW_NORMAL)
        cv2.namedWindow(OUTPUT_WINDOW, cv2.WINDOW_NORMAL)
        windows_created = True
        message = ""
        message_until = 0.0
        show_masks = False
        show_overlay = False
        last_frame_id = -1

        while True:
            frame = camera.wait_for_frame(last_frame_id, timeout=1.0)
            if frame is None:
                continue
            last_frame_id = frame.frame_id
            result = pipeline.process(frame)
            if time.monotonic() > message_until:
                message = ""

            status = _get_status_lines(
                pipeline,
                result,
                camera,
                background,
                mask_refiner,
                message,
            )
            original_preview = _draw_status(frame.image, status)
            output_preview = _draw_status(
                result.output,
                status,
                color=(0, 255, 0) if effect.enabled else (255, 255, 255),
            )
            cv2.imshow(ORIGINAL_WINDOW, original_preview)
            cv2.imshow(OUTPUT_WINDOW, output_preview)

            if show_masks:
                cv2.imshow(
                    RAW_MASK_WINDOW,
                    _mask_preview(
                        result.raw_mask,
                        frame.image.shape[:2],
                        "RAW CONFIDENCE",
                    ),
                )
                cv2.imshow(
                    REFINED_MASK_WINDOW,
                    _mask_preview(
                        result.mask,
                        frame.image.shape[:2],
                        "REFINED MASK",
                    ),
                )
            if show_overlay:
                cv2.imshow(
                    OVERLAY_WINDOW,
                    _draw_status(
                        _mask_overlay(frame.image, result.mask),
                        [
                            "Refined mask overlay",
                            f"Threshold {mask_refiner.low_threshold:.2f}",
                        ],
                    ),
                )

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("b"):
                background.capture(frame.image)
                effect.reset()
                message = "Background captured; effect is OFF."
                LOGGER.info("Captured background at %dx%d", frame.width, frame.height)
            elif key == ord("e"):
                try:
                    enabled = effect.toggle()
                    message = f"Disappearance effect {'enabled' if enabled else 'disabled'}."
                    LOGGER.info(message)
                except BackgroundNotCapturedError as error:
                    message = str(error)
                    LOGGER.warning(message)
            elif key == ord("r"):
                background.capture(frame.image)
                effect.reset()
                message = "Background recaptured; effect is OFF."
                LOGGER.info("Recaptured background at %dx%d", frame.width, frame.height)
            elif key == ord("m"):
                show_masks = not show_masks
                if not show_masks:
                    cv2.destroyWindow(RAW_MASK_WINDOW)
                    cv2.destroyWindow(REFINED_MASK_WINDOW)
                message = (
                    f"Raw and refined masks {'shown' if show_masks else 'hidden'}."
                )
            elif key == ord("o"):
                show_overlay = not show_overlay
                if not show_overlay:
                    cv2.destroyWindow(OVERLAY_WINDOW)
                message = f"Mask overlay {'shown' if show_overlay else 'hidden'}."
            elif key == ord("["):
                threshold = mask_refiner.adjust_threshold(-0.02)
                message = f"Confidence threshold lowered to {threshold:.2f}."
            elif key == ord("]"):
                threshold = mask_refiner.adjust_threshold(0.02)
                message = f"Confidence threshold raised to {threshold:.2f}."

            if key in (
                ord("b"),
                ord("e"),
                ord("r"),
                ord("m"),
                ord("o"),
                ord("["),
                ord("]"),
            ):
                message_until = time.monotonic() + 2.5

            if not _window_is_open(ORIGINAL_WINDOW) or not _window_is_open(OUTPUT_WINDOW):
                LOGGER.info("Preview window closed; stopping application")
                break

    except KeyboardInterrupt:
        LOGGER.info("Shutdown requested")
        return 0
    except (CameraError, SegmentationError, FileNotFoundError, cv2.error) as error:
        LOGGER.error("Unable to start VanishCam: %s", error)
        return 1
    finally:
        try:
            camera.close()
        finally:
            try:
                if segmenter is not None:
                    segmenter.close()
            finally:
                if windows_created:
                    cv2.destroyAllWindows()
                LOGGER.info("VanishCam resources released")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Configure logging and execute the application."""
    args = parse_args(argv)
    try:
        configure_logging(args.log_level)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    return run(args)


if __name__ == "__main__":
    raise SystemExit(main())
