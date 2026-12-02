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

Required project assets are already tracked: `models/snapshots/face_landmarker.task`, `models/itracker_deploy.prototxt`, `models/snapshots/itracker25x_iter_92000.caffemodel`, and the three mean `.mat` files under `models/mean_images/`.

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

## Live gaze-turn evaluation

Run the live gaze pipeline with a fullscreen test view showing the middle area
and left/right turning zones. The **Open PDF** button optionally loads a
document into the middle area; use **Previous** and **Next** to navigate
manually, or let detected gaze turns change pages. Without a PDF, the middle
test panel remains visible. The evaluator requires the webcam and model assets
listed above.

```powershell
python evaluate.py
```

Click **Calibrate** and follow the highlighted targets, pressing `Space` at
each one. Once calibrated, label each observed outcome using these keys:

- `;` — true positive (intended turn occurred)
- `'` — false positive (unintended turn occurred)
- `.` — true negative (a potential unwanted turn is successfully stopped)
- `/` — false negative (intended turn did not occur)

Accuracy is calculated cumulatively as `(TP + TN) / (TP + FP + TN + FN)`.
Each annotation is written to `results/gaze_evaluation.csv` with its timestamp,
confusion-matrix counts, and accuracy; a summary row is added on exit. Specify
`--output-csv path\to\file.csv` to choose another file. The default file is
overwritten at the start of each run. Press `Escape` or `Q` to exit.

These are manually labeled live outcomes; the evaluator does not independently
determine user intent. It does not measure gaze-coordinate error or turn
latency.

## Main results

| Metric | Final result | Baseline | Success threshold | Status |
|---|---:|---:|---:|---|
| Gaze prediction error (cm) | Not measured in this repository | 2.46 cm (published iTracker PyTorch reimplementation) | To be set by Stage 1 plan | Needs live user study |
| Nine-point calibration residual | Not measured by `evaluate.py` | No prior baseline recorded | Low residual; no field threshold recorded | Needs held-out gaze samples |
| Left/right dwell page-turn accuracy | Recorded from manually labeled live outcomes | No prior baseline recorded | To be set from a live test set | Collect with `evaluate.py` |
| Processing rate | Not measured | Not recorded | Real-time target: ≥20 FPS | Needs benchmark |
| Live reproducibility | Camera/PDF UI implemented | — | Viewer runs on a clean Windows setup | Not yet verified end-to-end |

See `results/gaze_evaluation.csv` for labeled evaluation events and `results/README.md` for evidence limitations.

## Video

No public video URL is available yet. Replace this text before final submission with a Public or Unlisted YouTube/OneDrive link. Do not submit an access-restricted link.

## Project history

- `docs/STAGE1_PLAN.md` — planning document and proposed metrics/baselines.
- `docs/STAGE2_AI_RESPONSE.md` — written response to AI review and validation records.

## AI use

AI assistance was used to structure repository documentation and evaluation scaffolding, diagnose setup and project-organization issues, and review code paths. AI-generated suggestions were not accepted as proof: package behavior was checked in the selected environment, generated code was validated by execution, and real gaze accuracy remains explicitly unclaimed until a camera/user test set exists.

## Repository contents

- `main.py` — live gaze pipeline and Tkinter PDF viewer.
- `evaluate.py` — live camera evaluator and CSV logger for manually labeled turn outcomes.
- `mediapipe_ex.py` — MediaPipe landmark smoke example.
- `pytorch/` — original iTracker PyTorch implementation and data preparation code.
- `code/` — Matlab reference implementation and device geometry data.
- `models/` — iTracker Caffe model assets.
- `results/` — metrics and failure-case evidence.
- `docs/` — Stage 1 and Stage 2 project history.
