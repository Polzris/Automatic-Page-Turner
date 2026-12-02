# Results

`evaluate.py` produces `metrics.json` and `metrics.csv` for hardware-independent smoke tests.

## What is measured

- Nine-point affine fitting completes and synthetic residuals are reported.
- Left and right dwell logic recognizes edge zones.
- Center gaze leaves both dwell fills empty.

## What is not measured

The files in this folder do not establish real-world gaze accuracy, false-turn rate, turn latency, or FPS. Those require a live webcam, calibrated display, held-out targets, repeated users, and failure clips/images.

## Failure evidence format

Before final submission, place failure images or clips in `failure_cases/` and add each file to a table with:

- description and environment;
- expected behavior;
- observed behavior;
- likely technical cause;
- mitigation tried or proposed.

No failure images are fabricated or claimed as tested in this repository state.
