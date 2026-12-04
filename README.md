# Automatic Page Turner

Automatic Page Turner is a Windows application that uses a webcam to estimate gaze and change PDF pages. It combines MediaPipe Face Landmarker with an iTracker Caffe model and optional affine calibration. Looking into the left or right side of the screen for a configurable dwell period triggers a previous-page or next-page action.

This repository currently provides:

- a fullscreen PDF viewer in `main.py`;
- a landmark-based baseline PDF viewer and evaluator in `baseline.py`;
- a fullscreen iTracker gaze evaluation interface in `evaluate.py`; and
- the model and mean-image assets used by the applications.

## How It Works

1. OpenCV captures frames from the default webcam.
2. MediaPipe Face Landmarker detects one face and its landmarks.
3. The program creates 224 × 224 crops for the face and two eye regions, plus a 25 × 25 face-grid vector.
4. OpenCV's DNN module runs the iTracker Caffe network and reads gaze coordinates from `fc3`.
5. A `0.85` EMA smoothing factor reduces jitter in the predicted camera coordinates.
6. A nine-point affine calibration maps camera coordinates to screen coordinates.
7. A dwell detector fills for 1.75 seconds in a left or right screen zone. It triggers only once per dwell, and the turn remains guarded until the gaze returns outside the zone.

Without calibration, `main.py` uses a fixed approximation from camera coordinates to screen coordinates. In `evaluate.py`, gaze turns are usable only after a calibration matrix has been fitted.

`baseline.py` uses the MediaPipe eye landmarks directly instead of iTracker coordinates. It issues a page-turn command only after a continuous left or right direction for 1.75 seconds; up, down, center, and missing-face detections do not turn pages. Its integrated evaluator uses these discrete turn commands and does not require calibration.

## Repository Layout

```text
main.py                         Fullscreen PDF viewer and gaze-to-page-turn application
baseline.py                     Landmark-based viewer and integrated baseline evaluator
evaluate.py                     Fullscreen live evaluator and CSV outcome logger
requirements.txt                Python package versions used by the project
models/
  itracker_deploy.prototxt      iTracker Caffe network definition
  snapshots/
    face_landmarker.task        MediaPipe Face Landmarker model
    itracker25x_iter...caffemodel  iTracker trained weights
  mean_images/
    mean_face_224.mat          Face preprocessing mean
    mean_left_224.mat          Left-eye preprocessing mean
    mean_right_224.mat         Right-eye preprocessing mean
results/
  baseline_metrics/
    baseline_evaluation.csv     Baseline evaluator outcomes and summary
  metrics/
    gaze_evaluation.csv         Latest structured live trial outcomes and summary
  README.md                     Placeholder; evidence limitations are described below
docs/
  STAGE1_PLAN.md                Original project plan and proposed validation protocol
  STAGE2_AI_RESPONSE.md         AI critique and the team's written response
```

No training scripts or original training datasets are committed in this repository. The referenced Caffe and MediaPipe model assets are the executable model inputs.

## Requirements

- Windows, because `main.py` and `evaluate.py` use Windows screen-size APIs.
- Python and a virtual environment.
- A working webcam.
- A PDF only for the PDF-viewing workflow.
- The model files listed above.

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
- `[` / `]`: decrease / increase the face-crop margin;
- `,` / `.`: decrease / increase the eye-crop margin;
- `Q` / `Escape`: exit.

You can also select **Calibrate** in the toolbar and press `Space` at each of nine targets. Calibration replaces the fixed gaze approximation with a least-squares affine mapping fitted from the captured samples.

A PDF file is not committed to this repository. PDFs remain local and are opened through a file dialog or command-line argument.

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

The model weights and preprocessing mean files are already included in `models/`, so no model download is required. Reviewers must provide their own Windows webcam and, for PDF viewing, their own PDF file.

**TODO — Small evaluation dataset or sample input:** No committed sample PDF or recorded webcam dataset is available. Add a non-sensitive sample PDF or short synthetic/recorded webcam test clip and document the exact command that uses it.

**TODO — Download instructions:** If a sample PDF or evaluation recording is hosted externally, add a direct download link and checksum here.

A reviewer can start the live evaluator with:

```powershell
python evaluate.py --output-csv results/metrics/gaze_evaluation.csv
```

> The evaluator requires a usable webcam and PDF. After calibration, it runs randomized five-second trials and records outcomes automatically.

## Run the Live Evaluator

```powershell
python evaluate.py
```

`evaluate.py` opens a fullscreen test interface. Open a multi-page PDF and move to a page away from either end before calibrating; randomized trials begin after calibration completes.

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

Each completed trial adds a row containing its command, outcome, cumulative counts, and accuracy. A final `SUMMARY` row is written when the application closes.

## Current Evaluation Status

The latest structured evaluation CSV, [gaze_evaluation.csv](./results/metrics/gaze_evaluation.csv), contains 49 completed trials and reports 95.9% accuracy (47/49):

- true positives: 27
- false positives: 0
- true negatives: 20
- false negatives: 2

By prompt, the run recorded 15 TP and 1 FN for 16 **Look right** trials, 12 TP and 1 FN for 13 **Look left** trials, and 20 TN for 20 **Look at the center** trials. This is one small live session and does not establish cross-user or cross-session performance. The evaluator does not measure gaze-coordinate error or page-turn latency.

The implementation also does not currently report aggregate processing FPS. Therefore, neither real-time throughput nor general gaze accuracy should be inferred from the CSV alone.

## Main Results

| Metric | Result | Baseline or target | 
|---|---:|---:|
| Live confusion-matrix accuracy | 95.9% (47/49 trials) | 90% | 
| True positives | 27 | N/A |
| False positives | 0 | N/A |
| True negatives | 20 | N/A |
| False negatives | 2 | N/A |

The CSV and summary above are from one structured live run, not a complete generalization study.

## Video Demonstration

**TODO — Replace this placeholder with a public or unlisted video link:** `[Project demonstration video](https://example.com/REPLACE_WITH_VIDEO_URL)`

The repository does not yet include a working public video URL.

## AI Use

AI assistance was used for generating documentation and code, as well as ensuring project requirements were met. The team reviewed AI-generated outputs and made necessary edits. Testing of code and scripts was done manually.

## Known Implementation Details and Limitations

- The camera is always device `0`.
- Both programs require the webcam and all model assets to be available locally.
- MediaPipe is run with one detected/tracked face.
- iTracker outputs are smoothed with EMA and mapped through affine calibration.
- Turn zones are based on the primary screen's width and the fixed `ZONE_WIDTH` constant derived from a 60-pixel dot radius.
- A turn is disarmed until the gaze leaves the corresponding zone, preventing repeated actions during a held gaze.
- Left/right dwell filling resets gradually when gaze is elsewhere or face detection fails.
- PDF navigation is limited to previous and next page; it cannot skip multiple pages with one turn.
- The repository does not include public webcam or PDF files.
- `preprocess_crop()` contains a TODO marker in `main.py` concerning the preprocessing implementation.

## Development Documentation

- `docs/STAGE1_PLAN.md` records the original proposed stages, baseline, and validation plan. It is a planning document, not a description of all features currently implemented.
- `docs/STAGE2_AI_RESPONSE.md` records an AI critique and the team's response during project development.

## Missing or Partial Repository Elements

The following items are missing or incomplete outside this README. They should be added or corrected before the repository is submitted as a fully reproducible project:

- **Public demonstration video:** No public or unlisted video URL is available. Replace the placeholder in **Video Demonstration** with a YouTube or OneDrive link that allows reviewer access.
- **Performance Test:** Include some sort of performance test; this test likely won't have any sort of metrics associated with it other than pass/fail
- **Pipeline structure:** The stages are implemented mainly as functions and classes in `main.py` rather than as clearly named modules such as capture, preprocessing, inference, calibration, and turn decision. The README's pipeline description is accurate, but the repository organization does not isolate these stages.

## License

See `LICENSE` for the repository license.
