# VanishCam Python engine

This local prototype is tested with Python 3.14 and the MediaPipe Tasks
Image Segmenter API. MediaPipe's current setup guide supports Python 3.9–3.14.
The pinned binary wheels were checked for macOS Apple Silicon; on other
platforms, pip must have compatible wheels for the selected versions.

## Setup (macOS)

From the repository root:

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r engine/requirements.txt
```

Download the documented MediaPipe Selfie Segmenter (landscape) model:

```bash
mkdir -p engine/models
curl -L \
  https://huggingface.co/litert-community/MediaPipe-ImageSegmenter-Selfie-Landscape/resolve/main/selfie_segmenter_landscape.tflite \
  -o engine/models/selfie_segmenter_landscape.tflite
echo "490e9ea734313e0de10fa0cd9e3c6133e36ea4db2b7a49bde9ef019f72796b8e  engine/models/selfie_segmenter_landscape.tflite" | shasum -a 256 -c
```

The model card identifies the model as Apache-2.0 and byte-identical to the
upstream Google model. The model file is excluded from Git; download it
separately on each development machine.

## Find and run a camera

List camera indices visible to OpenCV:

```bash
cd engine
../.venv/bin/python -m vanishcam.main --list-cameras
```

Start the app (replace `N` with a listed index):

```bash
../.venv/bin/python -m vanishcam.main --camera N
```

If `--camera` is omitted, the app scans for cameras and selects the first
available one. You can override dimensions or model path:

```bash
../.venv/bin/python -m vanishcam.main --camera N --width 1280 --height 720 --fps 30
../.venv/bin/python -m vanishcam.main --camera N --model /path/to/model.tflite
```

macOS may ask the terminal or editor to grant camera access. If no devices are
listed, grant that permission in **System Settings → Privacy & Security →
Camera**, close/reopen the terminal, then try again. The camera may also be in
use by another application.

## Preview controls

- `B`: capture the current image as the clean background.
- `E`: enable or disable the disappearance effect. When enabled, the segmented
  person is replaced by the captured clean background. Enabling without a
  captured background is rejected with a visible warning.
- `R`: capture a replacement background.
- `M`: show or hide separate raw-confidence and refined-mask windows.
- `O`: show or hide the refined-mask overlay on the original camera image.
- `[` / `]`: lower / raise the confidence threshold by `0.02`. The active
  lower threshold is displayed in the preview; the upper threshold stays fixed.
- `Q`: quit and release the camera and MediaPipe resources.

Leave the camera view before pressing `B` or `R`. The app does not detect
whether a person is present when a background is captured.

The preview displays capture FPS, segmentation time, total processing time,
output FPS, and the active confidence threshold. Inference uses MediaPipe
`VIDEO` mode and the camera frame's monotonic capture timestamp. The latest-frame
capture strategy can skip frames when inference falls behind; timestamps retain
the capture-time gaps.

The raw confidence mask is the model output. The refined mask applies the
displayed lower threshold, fixed upper threshold, and edge feathering. Toggling
the overlay does not change either mask.

## Tests

From the repository root with the virtual environment active:

```bash
python -m pytest engine/tests -q
```

The tests use synthetic arrays and do not require a webcam or model download.

## Validation on this checkout

- Environment: macOS `arm64`, Python `3.14.2`, MediaPipe `1.3.0`, OpenCV
  `4.13.0`, NumPy `2.4.6`.
- Automated tests: `30 passed`.
- The OpenCV preview opened the built-in camera at `1280x720`; background
  capture, effect toggle, and recapture inputs were exercised. A follow-up
  preview was stopped with Ctrl+C and exited cleanly.
- Five-second live camera pipeline sample (effect disabled): capture `30.0 FPS`,
  output `30.0 FPS`, segmentation median `6.6 ms` / p95 `8.0 ms`, total frame
  processing median `9.0 ms` / p95 `11.3 ms` over 108 processed frames.

These are local measurements, not guaranteed performance on other machines.
For the controlled Day 2 mode comparison, see
[day2-video-experiment.md](../docs/day2-video-experiment.md). Corner,
fast-movement, and low-light testing require deliberate subject positioning and
lighting changes; those quality claims have not been verified by the automated
tests.
