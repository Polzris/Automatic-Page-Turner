# Stage 2 — Written Response to AI Review

## Review assumptions

The implementation was reviewed against the repository's observable code and runtime environment. AI-generated explanations were treated as hypotheses until package versions, file behavior, and execution evidence were checked.

## Decisions changed or reconsidered

- **Reproducible dependencies:** exact package versions were pinned instead of accepting broad or obsolete requirements.
- **Evaluation reporting:** a live-camera metric was not invented. Synthetic calibration/dwell checks were separated from claims about real gaze accuracy.
- **Repository organization:** project history and results folders were added so evidence and limitations are visible to reviewers.
- **Failure reporting:** the repository now documents expected failure categories rather than presenting them as completed test outcomes.

## AI-assisted work

AI helped draft the project structure, identify missing reproducibility assets, and propose an evaluation script. It also suggested implementation details that had to be checked against the actual code.

## Where AI was misleading or uncertain

- AI cannot infer real gaze accuracy from source code or synthetic values.
- AI suggestions can confuse the iTracker PyTorch baseline with a result measured on this system.
- Package advice can be stale or platform-specific; resolved package versions were checked from the actual environment instead.
- Screen, camera, lighting, and user-dependent behavior require live experiment evidence.

## Validation performed

- Inspected the actual model and media assets tracked by the repository.
- Checked installed package versions and the Python environment.
- Ran the evaluation script and inspected generated JSON/CSV values.
- Marked webcam, PDF, and user-dependent metrics as not measured until live evidence is collected.

## Remaining work

Collect a preregistered live test set, add sample/failure images, benchmark frames per second, and replace the placeholder threshold and table status with observed results.
