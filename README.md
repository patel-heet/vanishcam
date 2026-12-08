# VanishCam

VanishCam is an early, local-only virtual camera prototype. Day 1 focuses on
the Python computer-vision engine: capture a clean background, segment a person
locally, and replace the segmented person with the captured background.

See [engine/README.md](./engine/README.md) for setup and run instructions, and
[docs/architecture.md](./docs/architecture.md) for the processing design.

No cloud service, account, or network connection is used during camera
processing. A one-time model download is required.
