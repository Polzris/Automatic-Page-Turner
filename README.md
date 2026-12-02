# Automatic Page Turner

A Windows PDF page-turner that uses MediaPipe face/eye landmarks and an iTracker Caffe gaze model to estimate gaze and hold a gaze in a left/right screen zone to change PDF pages.

## Pipeline

1. Capture a frame from the webcam.
2. Detect face and eye landmarks with MediaPipe Face Landmarker.
3. Crop and resize the face and two eye regions.
4. Predict normalized gaze coordinates with iTracker (`fc3`) and smooth the result.
5. Map gaze coordinates to screen coordinates with affine calibration.
6. Accumulate dwell time in left/right PDF zones and issue one page-turn action per turn.

## Setup

Use Python 3.11–3.14 on Windows. Python 3.14 worked in the current development environment.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Required project assets are already tracked: `face_landmarker.task`, `models/itracker_deploy.prototxt`, `models/snapshots/itracker25x_iter_92000.caffemodel`, and the three mean `.mat` files under `models/mean_images/`.

## Run the demo

```powershell
python main.py
```

A PDF can also be supplied as an argument:

```powershell
python main.py path\to\document.pdf
```

Controls: `C` starts the nine-point calibration, `Space` captures the current target, arrows nudge PDFs manually, `[`/`]` and `,`/`.` adjust crop margins, and `Escape` or `Q` exits.

A webcam and PDF are required for the live demo. Live webcam or PDF files are not committed because they are local and may contain sensitive information.

## Fast reproducible evaluation

Run a hardware-independent evaluation of calibration fitting and dwell-turn state logic:

```powershell
python evaluate.py --output-dir results
```

This writes `results/metrics.json` and `results/metrics.csv` in a few seconds. It verifies code behavior without requiring a camera. It is a smoke/evaluation baseline, not evidence of real-world gaze accuracy.

To evaluate live accuracy, collect a user-specific test set of `(gaze sample, target screen coordinate)`, keep the same calibration protocol and split, and report mean Euclidean error, 95th-percentile error, false page turns, missed turns, and turn latency. Add the resulting CSV and examples to `results/`.

## Main results

| Metric                              |                    Final result |                                              Baseline |                         Success threshold | Status                      |
| ----------------------------------- | ------------------------------: | ----------------------------------------------------: | ----------------------------------------: | --------------------------- |
| Gaze prediction error (cm)          | Not measured in this repository | 2.46 cm (published iTracker PyTorch reimplementation) |                 To be set by Stage 1 plan | Needs live user study       |
| Nine-point calibration residual     |            Synthetic smoke test |                            No prior baseline recorded | Low residual; no field threshold recorded | Runnable with `evaluate.py` |
| Left/right dwell page-turn accuracy |            Synthetic smoke test |                           Manual arrow-key page turns |       Zero false triggers at 1.75 s dwell | Needs live test set         |
| Processing rate                     |                    Not measured |                                          Not recorded |                 Real-time target: ≥20 FPS | Needs benchmark             |
| Live reproducibility                |       Camera/PDF UI implemented |                                                     — |      Viewer runs on a clean Windows setup | Not yet verified end-to-end |

See `results/metrics.json` for generated synthetic metrics and `results/README.md` for evidence limitations.

## Video

No public video URL is available yet. Replace this text before final submission with a Public or Unlisted YouTube/OneDrive link. Do not submit an access-restricted link.

## Project history

- `docs/STAGE1_PLAN.md` — planning document and proposed metrics/baselines.
- `docs/STAGE2_AI_RESPONSE.md` — written response to AI review and validation records.

## AI use

AI assistance was used to structure repository documentation and evaluation scaffolding, diagnose setup and project-organization issues, and review code paths. AI-generated suggestions were not accepted as proof: package behavior was checked in the selected environment, generated code was validated by execution, and real gaze accuracy remains explicitly unclaimed until a camera/user test set exists.

## Repository contents

- `main.py` — live gaze pipeline and Tkinter PDF viewer.
- `evaluate.py` — reproducible hardware-independent evaluation.
- `mediapipe_ex.py` — MediaPipe landmark smoke example.
- `pytorch/` — original iTracker PyTorch implementation and data preparation code.
- `code/` — Matlab reference implementation and device geometry data.
- `models/` — iTracker Caffe model assets.
- `results/` — metrics and failure-case evidence.
- `docs/` — Stage 1 and Stage 2 project history.
