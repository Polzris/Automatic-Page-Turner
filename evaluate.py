#!/usr/bin/env python3
"""Live, camera-based evaluation of the gaze page-turn pipeline."""

import argparse
import csv
import math
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

import cv2 as cv
import fitz
from mediapipe.tasks.python import vision
from PIL import Image, ImageTk

from main import (
    FILL_SECONDS,
    MEAN_FACE,
    MEAN_LEFT,
    MEAN_RIGHT,
    MODEL_DEF,
    MODEL_WEIGHTS,
    TURN_MESSAGE_SECONDS,
    ZONE_WIDTH,
    AffineCalibrator,
    GazeTurnDetector,
    build_landmarker_options,
    estimate_camera_gaze,
    get_screen_size,
    load_itracker_net,
    load_mean_image,
)

ANNOTATION_KEYS = {
    ";": "TP",
    "'": "FP",
    ".": "TN",
    "/": "FN",
}
OUTCOMES = ("TP", "FP", "TN", "FN")


def calculate_accuracy(counts):
    """Return confusion-matrix accuracy, or None before any outcomes are logged."""
    total = sum(counts[label] for label in OUTCOMES)
    if total == 0:
        return None
    return (counts["TP"] + counts["TN"]) / total


class MetricsCsv:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        suffix_number = 1
        while True:
            try:
                self.handle = self.path.open(
                    "x", newline="", encoding="utf-8"
                )
                break
            except FileExistsError:
                self.path = path.with_name(
                    f"{path.stem}_{suffix_number}{path.suffix}"
                )
                suffix_number += 1
        self.writer = csv.writer(self.handle)
        self.counts = {label: 0 for label in OUTCOMES}
        self.record_number = 0
        self.closed = False
        self.writer.writerow(
            [
                "record",
                "outcome",
                "true_positives",
                "false_positives",
                "true_negatives",
                "false_negatives",
                "accuracy",
            ]
        )
        self.handle.flush()

    def _write_row(self, record, outcome):
        accuracy = calculate_accuracy(self.counts)
        self.writer.writerow(
            [
                record,
                outcome,
                self.counts["TP"],
                self.counts["FP"],
                self.counts["TN"],
                self.counts["FN"],
                "" if accuracy is None else accuracy,
            ]
        )
        self.handle.flush()

    def record(self, outcome):
        if outcome not in self.counts:
            raise ValueError(f"Unknown evaluation outcome: {outcome}")
        self.counts[outcome] += 1
        self.record_number += 1
        self._write_row(self.record_number, outcome)
        return calculate_accuracy(self.counts)

    def close(self):
        if self.closed:
            return
        self._write_row("SUMMARY", "SUMMARY")
        self.handle.close()
        self.closed = True


class EvaluationView:
    def __init__(self, root, calibrator):
        self.root = root
        self.calibrator = calibrator
        self.pdf_doc = None
        self.page_index = 0
        self.photo = None
        self.photo_position = (0, 0)

        toolbar = ttk.Frame(root)
        toolbar.pack(side=tk.TOP, fill=tk.X)
        ttk.Button(toolbar, text="Open PDF", command=self.open_pdf).pack(
            side=tk.LEFT, padx=6, pady=6
        )
        ttk.Button(toolbar, text="Previous", command=self.previous_page).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(toolbar, text="Next", command=self.next_page).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Button(
            toolbar, text="Calibrate", command=self.start_calibration
        ).pack(side=tk.LEFT, padx=8, pady=6)
        self.page_label = ttk.Label(toolbar, text="No PDF loaded")
        self.page_label.pack(side=tk.LEFT, padx=8)
        self.turn_label = ttk.Label(toolbar, text="Turn events: 0")
        self.turn_label.pack(side=tk.LEFT, padx=8)
        self.status_label = ttk.Label(
            toolbar, text="Uncalibrated - calibrate to begin"
        )
        self.status_label.pack(side=tk.LEFT, padx=12)
        ttk.Label(toolbar, text="Keys: ; TP   ' FP   . TN   / FN").pack(
            side=tk.LEFT, padx=12
        )
        self.metrics_label = ttk.Label(
            toolbar,
            text=self._metrics_text({label: 0 for label in OUTCOMES}, None),
        )
        self.metrics_label.pack(side=tk.RIGHT, padx=12)

        self.canvas = tk.Canvas(root, bg="#202020", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.focus_set()
        self.canvas.bind("<Configure>", self._on_canvas_configure)

    @staticmethod
    def _metrics_text(counts, accuracy):
        accuracy_text = "--" if accuracy is None else f"{accuracy:.1%}"
        return (
            f"TP {counts['TP']}   FP {counts['FP']}   "
            f"TN {counts['TN']}   FN {counts['FN']}   "
            f"Accuracy {accuracy_text}"
        )

    def start_calibration(self):
        self.calibrator.start()
        self.canvas.focus_set()

    def open_pdf(self):
        path = filedialog.askopenfilename(
            title="Choose a PDF",
            filetypes=[("PDF files", "*.pdf")],
            parent=self.root,
        )
        if not path:
            return

        document = fitz.open(path)
        if self.pdf_doc is not None:
            self.pdf_doc.close()
        self.pdf_doc = document
        self.page_index = 0
        self.render_pdf_page()
        self.canvas.focus_set()

    def previous_page(self):
        if self.pdf_doc is None or self.page_index <= 0:
            return
        self.page_index -= 1
        self.render_pdf_page()

    def next_page(self):
        if self.pdf_doc is None or self.page_index >= self.pdf_doc.page_count - 1:
            return
        self.page_index += 1
        self.render_pdf_page()

    def render_pdf_page(self, canvas_size=None):
        if self.pdf_doc is None:
            return

        if canvas_size is None:
            canvas_w = max(self.canvas.winfo_width(), 1)
            canvas_h = max(self.canvas.winfo_height(), 1)
        else:
            canvas_w, canvas_h = canvas_size
        page = self.pdf_doc.load_page(self.page_index)
        page_rect = page.rect
        scale = min(canvas_w / page_rect.width, canvas_h / page_rect.height)
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        self.photo = ImageTk.PhotoImage(image)
        self.photo_position = (
            (canvas_w - pixmap.width) // 2,
            (canvas_h - pixmap.height) // 2,
        )
        self.page_label.configure(
            text=f"Page {self.page_index + 1} / {self.pdf_doc.page_count}"
        )

    def _on_canvas_configure(self, event):
        self.render_pdf_page((event.width, event.height))

    def update_turn_count(self, turn_count, last_turn):
        self.turn_label.configure(
            text=f"Turn events: {turn_count} ({last_turn or 'None'})"
        )

    def close(self):
        if self.pdf_doc is not None:
            self.pdf_doc.close()
            self.pdf_doc = None

    def update_metrics(self, counts):
        self.metrics_label.configure(
            text=self._metrics_text(counts, calculate_accuracy(counts))
        )

    def draw(self, screen_xy, turn_detector, screen_w, turn_count, last_turn):
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w <= 1 or canvas_h <= 1:
            return

        self.canvas.delete("all")
        zone_width = max(1, min(canvas_w // 3, int(canvas_w * ZONE_WIDTH / screen_w)))
        center_left = zone_width
        center_right = canvas_w - zone_width

        if self.photo is not None:
            self.canvas.create_image(
                *self.photo_position,
                anchor=tk.NW,
                image=self.photo,
            )
        else:
            self.canvas.create_rectangle(
                center_left,
                0,
                center_right,
                canvas_h,
                fill="#292929",
                outline="#777777",
                width=2,
            )
        self.canvas.create_rectangle(
            0, 0, zone_width, canvas_h, fill="#454545", outline="#dddddd", width=2
        )
        self.canvas.create_rectangle(
            center_right,
            0,
            canvas_w,
            canvas_h,
            fill="#454545",
            outline="#dddddd",
            width=2,
        )

        left_fill_h = int(canvas_h * turn_detector.left_fill)
        right_fill_h = int(canvas_h * turn_detector.right_fill)
        self.canvas.create_rectangle(
            0,
            canvas_h - left_fill_h,
            zone_width,
            canvas_h,
            fill="#ffb400",
            outline="",
        )
        self.canvas.create_rectangle(
            center_right,
            canvas_h - right_fill_h,
            canvas_w,
            canvas_h,
            fill="#ffb400",
            outline="",
        )

        self.canvas.create_text(
            zone_width // 2,
            45,
            text="TURN\nLEFT",
            fill="white",
            font=("Segoe UI", 18, "bold"),
        )
        self.canvas.create_text(
            center_right + zone_width // 2,
            45,
            text="TURN\nRIGHT",
            fill="white",
            font=("Segoe UI", 18, "bold"),
        )
        if self.photo is None:
            self.canvas.create_text(
                canvas_w // 2,
                canvas_h // 2 - 35,
                text="MIDDLE",
                fill="white",
                font=("Segoe UI", 32, "bold"),
            )
            self.canvas.create_text(
                canvas_w // 2,
                canvas_h // 2 + 15,
                text=f"Detected turn events: {turn_count}",
                fill="#dddddd",
                font=("Segoe UI", 18),
            )
            self.canvas.create_text(
                canvas_w // 2,
                canvas_h // 2 + 50,
                text=f"Last event: {last_turn or 'None'}",
                fill="#dddddd",
                font=("Segoe UI", 18),
            )
        if screen_xy is not None:
            gaze_x = int(screen_xy[0] - self.canvas.winfo_rootx())
            gaze_y = int(screen_xy[1] - self.canvas.winfo_rooty())
            self.canvas.create_oval(
                gaze_x - 12,
                gaze_y - 12,
                gaze_x + 12,
                gaze_y + 12,
                fill="#00d66b",
                outline="white",
                width=2,
            )

        if self.calibrator.active:
            canvas_x = self.canvas.winfo_rootx()
            canvas_y = self.canvas.winfo_rooty()
            for index, (target_x, target_y) in enumerate(self.calibrator.targets):
                x = int(round(target_x - canvas_x))
                y = int(round(target_y - canvas_y))
                color = "#00ffff" if index == self.calibrator.target_idx else "#888888"
                self.canvas.create_oval(
                    x - 26,
                    y - 26,
                    x + 26,
                    y + 26,
                    outline=color,
                    width=3,
                )
                self.canvas.create_oval(
                    x - 5,
                    y - 5,
                    x + 5,
                    y + 5,
                    fill=color,
                    outline=color,
                )
            status = (
                f"{self.calibrator.status_text()} - look at target and press SPACE"
            )
        elif self.calibrator.matrix is None:
            status = "Uncalibrated - click Calibrate, then follow the targets"
        else:
            status = "Calibrated - annotate each outcome with its key"
        self.status_label.configure(text=status)


def main():
    parser = argparse.ArgumentParser(
        description="Run live gaze-turn evaluation and log labeled outcomes."
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("results/gaze_evaluation.csv"),
        help="CSV file for outcome annotations and cumulative accuracy",
    )
    args = parser.parse_args()

    for model_path in (MODEL_DEF, MODEL_WEIGHTS):
        if not model_path.exists():
            print(f"Error: Required model file was not found: {model_path}")
            return
    for mean_path in (MEAN_FACE, MEAN_LEFT, MEAN_RIGHT):
        if not mean_path.exists():
            print(f"Error: Missing mean image file: {mean_path}")
            return

    mean_face = load_mean_image(MEAN_FACE)
    mean_left = load_mean_image(MEAN_LEFT)
    mean_right = load_mean_image(MEAN_RIGHT)
    try:
        net = load_itracker_net(MODEL_DEF, MODEL_WEIGHTS)
    except Exception as exc:
        print(f"Error: Failed to load the iTracker model: {exc}")
        return

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        print("Error: Could not open camera.")
        return

    screen_w, screen_h = get_screen_size()
    calibrator = AffineCalibrator(screen_w, screen_h)
    turn_detector = GazeTurnDetector(
        ZONE_WIDTH, FILL_SECONDS, TURN_MESSAGE_SECONDS
    )
    camera_fps = cap.get(cv.CAP_PROP_FPS)
    if not math.isfinite(camera_fps) or camera_fps <= 0:
        camera_fps = 30.0
    turn_detector.fill_seconds *= camera_fps
    turn_detector.message_seconds *= camera_fps

    recorder = None
    view = None
    try:
        recorder = MetricsCsv(args.output_csv)
        root = tk.Tk()
        root.title("Gaze Turn Evaluation")
        root.attributes("-fullscreen", True)
        root.configure(bg="#202020")
        view = EvaluationView(root, calibrator)

        current_cam_xy = [None]
        ema_cam = None
        frame_count = 0
        left_turn_handled = False
        right_turn_handled = False
        turn_count = 0
        last_turn = None

        def handle_key_press(event):
            key = event.keysym.lower()
            if key in ("escape", "q"):
                root.destroy()
            elif key == "c":
                view.start_calibration()
            elif key == "space" and calibrator.active:
                if current_cam_xy[0] is None:
                    view.status_label.configure(
                        text="No face detected - keep your face visible and retry"
                    )
                else:
                    calibrator.add_sample(current_cam_xy[0])

        def handle_key_release(event):
            outcome = ANNOTATION_KEYS.get(event.char)
            if outcome is None:
                return
            recorder.record(outcome)
            view.update_metrics(recorder.counts)
            view.canvas.focus_set()

        root.bind("<KeyPress>", handle_key_press)
        root.bind("<KeyRelease>", handle_key_release)
        root.protocol("WM_DELETE_WINDOW", root.destroy)

        def process_frame():
            nonlocal ema_cam, frame_count
            nonlocal left_turn_handled, right_turn_handled
            nonlocal turn_count, last_turn

            ret, frame = cap.read()
            if not ret:
                root.after(30, process_frame)
                return

            cam_xy, ema_cam = estimate_camera_gaze(
                frame,
                net,
                landmarker,
                mean_face,
                mean_left,
                mean_right,
                ema_cam,
                face_margin=0.10,
                eye_margin=0.60,
            )
            current_cam_xy[0] = cam_xy
            screen_xy = calibrator.predict(cam_xy) if cam_xy is not None else None

            frame_count += 1
            turn_detector.update(screen_xy, screen_w, frame_count, 1)

            if turn_detector.left_turn and not left_turn_handled:
                turn_count += 1
                last_turn = "LEFT"
                view.previous_page()
                left_turn_handled = True
            elif not turn_detector.left_turn:
                left_turn_handled = False

            if turn_detector.right_turn and not right_turn_handled:
                turn_count += 1
                last_turn = "RIGHT"
                view.next_page()
                right_turn_handled = True
            elif not turn_detector.right_turn:
                right_turn_handled = False

            view.update_turn_count(turn_count, last_turn)
            view.draw(
                screen_xy,
                turn_detector,
                screen_w,
                turn_count,
                last_turn,
            )
            root.after(1, process_frame)

        with vision.FaceLandmarker.create_from_options(
            build_landmarker_options()
        ) as landmarker:
            root.after(0, process_frame)
            root.mainloop()
    finally:
        cap.release()
        cv.destroyAllWindows()
        if view is not None:
            view.close()
        if recorder is not None:
            recorder.close()
            print(f"Evaluation CSV saved to: {recorder.path}")


if __name__ == "__main__":
    main()
