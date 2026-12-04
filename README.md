# Automatic Page Turner

Automatic Page Turner is a Windows application that uses a webcam to estimate gaze and change PDF pages. Its iTracker pipeline combines MediaPipe Face Landmarker with an iTracker Caffe model and a required nine-point affine calibration. Looking into the left or right side of the screen for the configured dwell period triggers a previous-page or next-page action.

The repository provides:

- a fullscreen PDF viewer in `main.py`;
- a landmark-based baseline viewer with an integrated evaluator in `baseline.py`;
- a fullscreen iTracker gaze evaluation interface in `evaluate.py`;
- the MediaPipe and iTracker model assets and preprocessing means; and
- example failure-case images and saved evaluation CSVs under `results/`.

## How It Works

The main gaze pipeline in `main.py` and `evaluate.py`:

1. OpenCV captures frames from camera device `0`.
2. MediaPipe Face Landmarker detects one face and its landmarks.
3. The application extracts 224 × 224 face and eye crops and a 25 × 25 face-grid vector.
4. OpenCV DNN runs the iTracker Caffe network and reads gaze coordinates from `fc3`.
5. An EMA with a `0.85` smoothing factor reduces jitter in the camera-coordinate predictions.
6. A nine-point affine calibration maps camera coordinates to screen coordinates. Gaze-based page turning is inactive until calibration is complete.
7. The dwell detector fills a left or right screen zone over 1.75 seconds. It triggers once per dwell and rearms after the gaze leaves the zone.

`baseline.py` instead estimates horizontal and vertical viewing directions from MediaPipe eye and iris landmarks. A continuous left or right direction for 1.75 seconds triggers a page turn; up, down, center, and missing-face detections do not. Its integrated evaluator does not require gaze calibration.

## Repository Layout

```text
main.py                             Fullscreen PDF viewer and gaze-to-page-turn application
baseline.py                         Landmark-based viewer and integrated baseline evaluator
evaluate.py                         Fullscreen live evaluator and CSV outcome logger
requirements.txt                    Python package versions used by the project
RachmaninoffPianoConcerto#3.pdf     Sample PDF
models/
  itracker_deploy.prototxt          iTracker Caffe network definition
  snapshots/
    face_landmarker.task            MediaPipe Face Landmarker model
    itracker25x_iter...caffemodel   iTracker trained weights
  mean_images/
    mean_face_224.mat               Face preprocessing mean
    mean_left_224.mat               Left-eye preprocessing mean
    mean_right_224.mat              Right-eye preprocessing mean
results/
  baseline_metrics/
    baseline_evaluation.csv         Baseline evaluator outcomes and summary
  metrics/
    gaze_evaluation.csv             Latest structured live trial outcomes and summary
  ex_failure_cases/                 Example images showing challenging face/eye conditions
docs/
  STAGE1_PLAN.md                    Original project plan and proposed validation protocol
  STAGE2_AI_RESPONSE.md             AI critique and the team's written response
```

No training scripts or original training datasets are committed in this repository. The referenced Caffe and MediaPipe model assets are the executable model inputs.

## Requirements

- Windows (the application uses Windows screen-size APIs).
- Python and a virtual environment.
- A working webcam.
- A PDF only for the PDF-viewing workflow.
- The model files listed above. The main and iTracker evaluation apps need the iTracker weights and means; all three apps use the MediaPipe Face Landmarker model.

Install the pinned dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The package pins are NumPy 2.5.4, OpenCV 4.14.0.94, PyMuPDF 1.26.7, Pillow 13.0.0, MediaPipe 1.2.3, and SciPy 1.18.1.

## Run the PDF Viewer

Start without a PDF:

```powershell
python main.py
```

Start with a PDF:

```powershell
python main.py "C:\path\to\document.pdf"
```

The viewer opens fullscreen. Use the toolbar to open a PDF and switch pages, or use the keyboard controls:

- `C`: start nine-point calibration, but only after a PDF is loaded;
- `Space`: capture a gaze sample for the highlighted calibration target;
- `Left` / `Right`: previous / next page manually;
- `Q` / `Escape`: exit.

Select **Calibrate** in the toolbar and press `Space` while looking at each of the nine targets. Gaze-based page turning becomes active after calibration fits a least-squares affine mapping. Manual page navigation is available regardless of calibration.

## Run the Baseline Viewer and Evaluator

```powershell
python baseline.py
```

Open a PDF, then select **Evaluate** to start randomized five-second trials with a two-second interval between prompts. Unlike `evaluate.py`, this evaluator uses the baseline's detected left/right turn commands directly and starts without gaze calibration.

- **Look right:** a right turn command is a true positive; a left turn command is a false positive; no turn command is a false negative.
- **Look left:** a left turn command is a true positive; a right turn command is a false positive; no turn command is a false negative.
- **Look at the center:** no turn command is a true negative; either turn command is a false positive.

The evaluator records turn commands even when the PDF is already at its first or last page. It writes CSV results to `results/baseline_metrics/baseline_evaluation.csv`, adding a numeric suffix if that file already exists. Press `Q` or `Escape` to close the viewer and write the final `SUMMARY` row.

## Reproducibility and Data

The model weights and preprocessing means are included in `models/`; no model download is required. Users must provide their own webcam; the repository does not include recorded webcam input. A sample PDF is supplied, or the user may upload their own. The evaluator writes trial data to CSV; see [Run the Live Evaluator](#run-the-live-evaluator).

## Run the Live Evaluator

```powershell
python evaluate.py
```

`evaluate.py` opens a fullscreen test interface. Open a multi-page PDF and move to a page away from either end before calibrating; gaze turns are counted only when they successfully change the PDF page. Randomized trials begin after calibration completes.

### Calibration

Select **Calibrate** or press `C`, then follow the highlighted targets. Press `Space` at each target while looking at it. The evaluator uses the same nine-point affine calibration as `main.py`.

### Structured Trials

Each five-second trial randomly prompts the viewer to **Look right**, **Look left**, or **Look at the center**. A two-second command-free interval follows each trial before the next prompt; page changes during this interval do not count toward metrics. The evaluator records outcomes based on successful PDF page changes during the prompted interval:

- The active command appears in large red text at the center of the screen; the remaining time stays in the toolbar.
- During the two-second interval, the command disappears and the toolbar shows when the next command will appear.
- **Look right:** right page change = true positive; no page change = false negative; left page change = false positive.
- **Look left:** left page change = true positive; no page change = false negative; right page change = false positive.
- **Look at the center:** no page change = true negative; either-direction page change = false positive.

The displayed and logged accuracy is:

```text
(TP + TN) / (TP + FP + TN + FN)
```

The evaluator creates a new CSV at the requested destination, adding a numeric suffix if that file already exists. Use another destination with:

```powershell
python evaluate.py --output-csv "C:\path\to\gaze-evaluation.csv"
```

Each completed trial adds a row containing its command, outcome, cumulative counts, and accuracy. A final `SUMMARY` row is written when the application closes. If the requested CSV path already exists, the evaluator creates a suffixed filename rather than overwriting it.

## Current Evaluation Status

The saved gaze-evaluation CSV, [gaze_evaluation.csv](./results/metrics/gaze_evaluation.csv), contains 49 completed trials and reports 95.9% accuracy (47/49):

- true positives: 27
- false positives: 0
- true negatives: 20
- false negatives: 2

By prompt, the run recorded 15 TP and 1 FN for 16 **Look right** trials, 12 TP and 1 FN for 13 **Look left** trials, and 20 TN for 20 **Look at the center** trials. 

The saved baseline CSV, [baseline_evaluation.csv](./results/baseline_metrics/baseline_evaluation.csv), contains 54 completed trials and reports 87.0% accuracy (47/54): 26 true positives, 0 false positives, 21 true negatives, and 7 false negatives. 

A qualitative performance test, using a musician performing a piece, was conducted. No false positives were detected by the musician, and the page turn function worked smoothly.

## Main Results

| Evaluation run | Accuracy | TP | FP | TN | FN | Trials |
|---|---:|---:|---:|---:|---:|---:|
| iTracker gaze evaluator | 95.9% | 27 | 0 | 20 | 2 | 49 |
| Landmark baseline evaluator | 87.0% | 26 | 0 | 21 | 7 | 54 |

The iTracker pipeline passes our goal threshold of 90% accuracy, while the baseline does not.

## Video Demonstration

Follow this [link](https://drive.google.com/file/d/1tzSA3P9Fde5PsFUKHTPQ2cvhZl2pfQ2A/view?usp=sharing) for a demonstration video. 

## AI Use

AI assistance was used for generating documentation and code, as well as ensuring project requirements were met. The team reviewed AI-generated outputs and made necessary edits. Testing of code and scripts was done manually.

## Known Implementation Details and Limitations

- The camera is always device `0`.
- The applications require the webcam and the model assets used by that application to be available locally.
- MediaPipe is run with one detected/tracked face.
- iTracker outputs are smoothed with EMA and mapped through affine calibration.
- Turn zones are based on the primary screen's width and the fixed `ZONE_WIDTH`
- A turn is disarmed until the gaze leaves the corresponding zone, preventing repeated actions during a held gaze.
- Left/right dwell filling resets gradually when gaze is elsewhere or face detection fails.
- PDF navigation is limited to previous and next page; it cannot skip multiple pages with one turn.
- No failure set is included, only example frames where failure occurs

## Development Documentation

- `docs/STAGE1_PLAN.md` records the original proposed stages, baseline, and validation plan. It is a planning document, not a description of all features currently implemented.
- `docs/STAGE2_AI_RESPONSE.md` records an AI critique and the team's response during project development.

## License

See `LICENSE` for the repository license.
