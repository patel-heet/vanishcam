# VanishCam

VanishCam is an early, local-only virtual camera prototype. Its Python
computer-vision engine captures a clean background, segments a person locally,
and replaces the segmented person with the captured background. Segmentation
uses MediaPipe's video mode and monotonic camera timestamps.

See [engine/README.md](./engine/README.md) for setup and run instructions,
[docs/architecture.md](./docs/architecture.md) for the processing design, and
[docs/day2-video-experiment.md](./docs/day2-video-experiment.md) for the
IMAGE-mode baseline and VIDEO-mode comparison.

No cloud service, account, or network connection is used during camera
processing. A one-time model download is required.
