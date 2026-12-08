# Day 2: IMAGE-mode baseline

Baseline recorded before changing segmentation code. The worktree was clean at
commit `68a9520` (`Initial MVP`).

## Configuration and behavior

- macOS arm64; Python 3.14.2; MediaPipe 1.3.0; OpenCV 4.13.0; NumPy 2.4.6.
- Camera requested at 1280x720, 30 FPS.
- `ImageSegmenter` used `RunningMode.IMAGE` and `segment()`, with no frame
  timestamp or temporal tracking.
- Confidence masks were requested. The installed selfie-landscape model
  returned one confidence mask, selected at index 0.
- The mask was confidence-remapped and Gaussian-feathered by `MaskRefiner`
  (low threshold 0.12, high threshold 0.85, 5x5 blur).
- Disappearance compositing was disabled for the benchmark.

## Live-camera sample

One four-second sample on the built-in webcam processed 121 frames:

| Metric | IMAGE baseline |
| --- | ---: |
| Capture FPS | 29.74 |
| Output FPS | 29.99 |
| Segmentation latency, median / p95 | 7.80 / 8.77 ms |
| Total processing latency, median / p95 | 10.86 / 12.40 ms |
| Refined-mask coverage at alpha >= 0.5, mean | 10.19% |
| Consecutive refined-mask mean absolute difference | 0.00130 |

The camera scene, subject pose, and lighting were not controlled or labeled.
These measurements are a performance baseline, not evidence of corner,
fast-motion, or low-light segmentation quality. Day 1's separate five-second
sample is recorded in `engine/README.md`.

## VIDEO-mode results

After switching the application to `VIDEO`, a four-second live-camera sample
at the same requested resolution processed 121 frames:

| Metric | IMAGE live baseline | VIDEO live sample |
| --- | ---: | ---: |
| Capture FPS | 29.74 | 29.73 |
| Output FPS | 29.99 | 30.02 |
| Segmentation latency, median / p95 | 7.80 / 8.77 ms | 7.24 / 8.28 ms |
| Total processing latency, median / p95 | 10.86 / 12.40 ms | 10.30 / 11.59 ms |
| Refined-mask coverage at alpha >= 0.5 | 10.19% | 9.71% |
| Consecutive refined-mask mean absolute difference | 0.00130 | 0.00268 |

These are separate live samples, so small differences are not evidence that
VIDEO improves quality or speed.

For a same-input timing check, 64 frames at 1280x720 were captured once and
processed in both modes. IMAGE and VIDEO timings both include input color
conversion, MediaPipe inference, mask extraction/normalization, and refinement.
Model/refinement throughput was measured offline and is not the app's live
output FPS:

| Metric | IMAGE on same frames | VIDEO on same frames |
| --- | ---: | ---: |
| Capture rate of recorded frames | 29.99 FPS | 29.99 FPS |
| Segmentation latency, median / p95 | 5.706 / 7.673 ms | 5.283 / 6.262 ms |
| Total segmentation + refinement, median / p95 | 7.192 / 9.341 ms | 6.617 / 7.853 ms |
| Offline processing throughput | 127.81 FPS | 147.12 FPS |
| Refined-mask coverage at alpha >= 0.5 | 7.810% | 7.810% |
| Consecutive refined-mask mean absolute difference | 0.003869 | 0.003869 |

The paired IMAGE/VIDEO refined masks had mean absolute difference `0.000000`
on this clip. No temporal-consistency improvement was measurable. The clip did
not deliberately include fast movement or boundary positions, so it cannot
establish movement or corner accuracy. Offline throughput also does not
represent sustained webcam output FPS.

## Day 2 implementation and test status

- The application initializes MediaPipe in `RunningMode.VIDEO` and calls
  `segment_for_video` with the frame's monotonic capture time converted to
  milliseconds.
- Repeated or decreasing millisecond timestamps are advanced by one; skipped
  frames retain their capture-time gap.
- The raw confidence mask and refined mask are available in separate windows
  (`M`), with an optional refined-mask overlay (`O`). `[` and `]` adjust the
  lower confidence threshold by 0.02. These display controls do not mutate the
  raw/refined mask arrays.
- Output mask dimensions are checked against the complete camera input.
  Mismatched masks are rejected rather than resized with possible geometric
  distortion.
- Automated suite: 30 tests passed, including mocked VIDEO API calls,
  timestamp ordering, full-frame delivery, single/two-channel mask selection,
  dimension validation, visualization non-mutation, and threshold adjustment.
- Not tested: deliberate centre/corner/boundary poses; fast hand or body
  movement; moving toward/away or turning; controlled low/medium/good lighting;
  visual disappearance quality across those conditions. No brightness
  normalization or custom temporal smoothing was added without those
  observations.

Run the app and use `M`/`O` to compare raw and refined output while testing
those scenes. Save labeled clips and repeat both modes on the identical frames
before drawing spatial, motion, or lighting conclusions.
