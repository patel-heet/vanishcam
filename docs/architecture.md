# VanishCam engine architecture

## Frame flow

1. `CameraService` captures webcam frames on a dedicated thread and replaces a
   single latest-frame slot. Consumers never wait behind an unbounded queue.
2. `VideoFrame` records the BGR image, monotonic capture timestamp, dimensions,
   and increasing frame identifier.
3. `SegmentationService` converts BGR to RGB and passes the complete frame and
   capture timestamp to MediaPipe Tasks' Image Segmenter in `VIDEO` mode. It
   enforces strictly increasing millisecond timestamps, including when capture
   frames are skipped. The local selfie model returns a person-confidence mask,
   which is validated, normalized to `[0, 1]`, and required to align exactly
   with the input dimensions.
4. `MaskRefiner` remaps confidence values to a soft alpha and lightly feathers
   edges. Its lower confidence threshold can be adjusted for inspection.
5. `BackgroundService` retains an immutable copy of the explicitly captured
   empty-room image. It is not updated during processing.
6. When enabled, `DisappearEffect` computes
   `(1 - person_alpha) * current_frame + person_alpha * background`, replacing
   pixels classified as the person with pixels from the clean background.
7. OpenCV displays the original and processed frames, optional raw and refined
   mask windows, optional refined-mask overlay, controls, and measured
   capture/processing/output metrics.

The synchronous video segmenter is called only on the latest camera frame
available to the UI loop. If processing falls behind, intervening frames are
skipped rather than queued; the next frame retains its original monotonic
capture timestamp.

The application does not crop, letterbox, or resize the camera input. MediaPipe
returns masks pixel-aligned to the input image. If a returned mask has different
dimensions, the engine rejects it rather than stretching it and changing its
aspect ratio.

## Module responsibilities

- `core/camera.py`: platform-specific camera backend selection and latest-frame
  capture thread.
- `core/frame.py`: normalized frame data and metadata.
- `core/pipeline.py`: segmentation, refinement, compositing, and error isolation.
- `vision/segmenter.py`: MediaPipe initialization and output validation.
- `vision/mask_refiner.py`: configurable soft-mask cleanup.
- `vision/background.py`: in-memory background capture and dimension checks.
- `effects/disappear.py`: effect activation and alpha compositing.
- `utils/metrics.py`: bounded rolling FPS measurements.
- `main.py`: command-line options, OpenCV previews, status, and keyboard input.

## Model and dependency provenance

The segmenter uses MediaPipe Tasks' documented Image Segmenter Python API and
the **MediaPipe Selfie Segmenter (landscape)** model. Google’s Image Segmenter
model list links to its model card and binary; the model card identifies the
upstream Google artifact and Apache-2.0 license:

- [MediaPipe Image Segmenter documentation](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter)
- [Selfie landscape model card and download](https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape)
- [Python setup guide and supported versions](https://developers.google.com/edge/mediapipe/solutions/setup_python)

The `.tflite` model is kept under `engine/models/`, outside Python source, and
is ignored by Git. Setup instructions verify its published SHA-256 before use.
Inference runs locally; network access is needed only to install packages and
download the model.

## Performance and limitations

Capture FPS, segmentation latency, total processing latency, and output FPS
are measured at runtime; no target is assumed to have been met. Performance
depends on the selected camera, machine, and model. This prototype does not
include temporal mask stabilization, multiple-person guarantees, a virtual
camera output, or automatic empty-room detection. The user must ensure the
room is empty before pressing `B` or `R`.
