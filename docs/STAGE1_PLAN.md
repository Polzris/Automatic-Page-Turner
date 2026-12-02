# Stage 1 — Project Plan

## Problem

Musicians need a hands-free way to advance sheet music while their hands are occupied. This system uses webcam gaze to turn a fullscreen PDF left or right.

## Planned approach

1. Track one face and 478 face mesh landmarks with MediaPipe.
2. Crop a face and tight left/right eye regions.
3. Run the iTracker Caffe network and smooth gaze estimates.
4. Calibrate gaze to the screen with nine points.
5. Accumulate 1.75 seconds of dwell in the 300-pixel edge zones.
6. Turn exactly one PDF page per confirmed turn command.

## Baseline

- Baseline: keyboard-arrow/manual page control and the published iTracker PyTorch reimplementation error of 2.46 cm (combined iPad/iPhone test display error).
- The repository does not contain original held-out gaze data, a complete proposed success threshold, or a recorded baseline run. Those values must be added after the live study.

## Metrics

- Mean Euclidean gaze error in cm or pixels on held-out calibration targets.
- 95th-percentile gaze error.
- Correct turn rate for left/right dwell commands.
- False-positive turn rate.
- Missed-turn rate.
- Turn latency.
- Median end-to-end frames per second.
- Calibration time and number of usable samples.

## Proposed success criteria

Success criteria are not verifiable in the current repository and remain to be finalized from the original proposal. A defensible final criterion should be set before collecting results, for example: mean held-out gaze error below 5 cm and no false turn during a 30-second center-gaze trial. This is a proposed placeholder, not a validated claim.

## Planned failure test set

- Low light and backlighting.
- Face partially outside frame.
- Glasses and eye/face occlusion.
- Head turned or translated after calibration.
- Long dwell near a zone boundary.
- Camera absent or frames dropped.
- Fastly changing gaze and no face detected.

## Risk mitigation

- Preserve raw/EMA gaze values for debugging.
- Keep calibration independent from PDF movement.
- Reset dwell when gaze leaves the zone.
- Use hysteresis and one-shot turn handling.
- Record frame timestamps and screen coordinates for evaluation.
