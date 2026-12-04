import math
import random
import sys
import time
from pathlib import Path

import cv2 as cv
import fitz
import mediapipe as mp
import numpy as np
import tkinter as tk
from tkinter import ttk
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from main import (
    AffineCalibrator,
    FILL_SECONDS,
    PdfViewer,
    TURN_MESSAGE_SECONDS,
    get_screen_size,
)
from evaluate import (
    COMMANDS,
    MetricsCsv,
    OUTCOMES,
    TRIAL_COOLDOWN_SECONDS,
    TRIAL_SECONDS,
    calculate_accuracy,
    classify_trial,
)

BASE_DIR = Path(__file__).resolve().parent
BASELINE_METRICS_PATH = (
    BASE_DIR / "results" / "baseline_metrics" / "baseline_evaluation.csv"
)

RIGHT_EYE = {"left": 33, "right": 133, "top": 159, "bottom": 145, "iris": 468}
LEFT_EYE = {"left": 362, "right": 263, "top": 386, "bottom": 374, "iris": 473}
HORIZONTAL_WEIGHT = 1.7
UP_THRESHOLD = 4
DOWN_THRESHOLD = 5


def viewing_direction(pts):
    """Return horizontal and vertical gaze directions for one eye."""
    left = np.array(pts["left"], dtype=float)
    right = np.array(pts["right"], dtype=float)
    top = np.array(pts["top"], dtype=float)
    iris = np.array(pts["iris"], dtype=float)

    if abs(iris[0] - right[0]) > HORIZONTAL_WEIGHT * abs(iris[0] - left[0]):
        horizontal_direction = "right"
    elif abs(iris[0] - left[0]) > HORIZONTAL_WEIGHT * abs(iris[0] - right[0]):
        horizontal_direction = "left"
    else:
        horizontal_direction = "center"

    midline = (left[1] + right[1]) / 2
    if abs(top[1] - midline) < DOWN_THRESHOLD:
        vertical_direction = "down"
    elif abs(iris[1] - midline) > UP_THRESHOLD:
        vertical_direction = "up"
    else:
        vertical_direction = "center"

    return horizontal_direction, vertical_direction


def px(face, idx, width, height):
    landmark = face[idx]
    return landmark.x * width, landmark.y * height


def combined_direction(eye_directions):
    """Combine both eyes, rejecting conflicting or diagonal directions."""
    horizontal = {direction[0] for direction in eye_directions}
    vertical = {direction[1] for direction in eye_directions}

    horizontal.discard("center")
    vertical.discard("center")
    horizontal_direction = next(iter(horizontal)) if len(horizontal) == 1 else "center"
    vertical_direction = next(iter(vertical)) if len(vertical) == 1 else "center"

    if horizontal_direction in ("left", "right") and vertical_direction == "center":
        return horizontal_direction
    if vertical_direction in ("up", "down") and horizontal_direction == "center":
        return vertical_direction
    return "center"


class DirectionTurnDetector:
    """Require one continuous horizontal direction for a full dwell interval."""

    def __init__(self, fill_seconds, message_seconds):
        self.fill_seconds = fill_seconds
        self.message_seconds = message_seconds
        self.left_fill = 0.0
        self.right_fill = 0.0
        self.left_turn = False
        self.right_turn = False
        self.turn_message = ""
        self.turn_message_until = 0.0
        self.active_direction = None
        self.active_since = None
        self.left_armed = True
        self.right_armed = True

    def reset(self):
        self.left_fill = 0.0
        self.right_fill = 0.0
        self.left_turn = False
        self.right_turn = False
        self.turn_message = ""
        self.turn_message_until = 0.0
        self.active_direction = None
        self.active_since = None
        self.left_armed = True
        self.right_armed = True

    def update(self, direction, now):
        if now >= self.turn_message_until:
            self.left_turn = False
            self.right_turn = False

        if direction != self.active_direction:
            self.active_direction = direction
            self.active_since = now if direction in ("left", "right") else None

        if direction != "left":
            self.left_fill = 0.0
            self.left_armed = True
        elif self.left_armed and self.active_since is not None:
            elapsed = now - self.active_since
            self.left_fill = min(1.0, elapsed / self.fill_seconds)
            if elapsed >= self.fill_seconds:
                self.left_turn = True
                self.right_turn = False
                self.turn_message = "left_turn"
                self.turn_message_until = now + self.message_seconds
                self.left_fill = 0.0
                self.left_armed = False

        if direction != "right":
            self.right_fill = 0.0
            self.right_armed = True
        elif self.right_armed and self.active_since is not None:
            elapsed = now - self.active_since
            self.right_fill = min(1.0, elapsed / self.fill_seconds)
            if elapsed >= self.fill_seconds:
                self.right_turn = True
                self.left_turn = False
                self.turn_message = "right_turn"
                self.turn_message_until = now + self.message_seconds
                self.right_fill = 0.0
                self.right_armed = False


class BaselinePdfViewer(PdfViewer):
    def __init__(self, root, calibrator, evaluate_callback):
        super().__init__(root, calibrator)
        self.calibrate_button.pack_forget()
        toolbar = self.calibrate_button.master
        self.evaluate_button = ttk.Button(
            toolbar,
            text="Evaluate",
            command=evaluate_callback,
        )
        self.evaluate_button.pack(side=tk.LEFT, padx=6)
        self.turn_label = ttk.Label(toolbar, text="Turn events: 0")
        self.turn_label.pack(side=tk.LEFT, padx=8)
        self.trial_label = ttk.Label(
            toolbar, text="Press Evaluate to start the structured test"
        )
        self.trial_label.pack(side=tk.LEFT, padx=8)
        self.metrics_label = ttk.Label(
            toolbar,
            text=self._metrics_text(
                {label: 0 for label in OUTCOMES}, None
            ),
        )
        self.metrics_label.pack(side=tk.RIGHT, padx=8)
        self.current_command = None

    def open_pdf(self):
        super().open_pdf()
        self.root.after_idle(self.canvas.focus_set)

    @staticmethod
    def _metrics_text(counts, accuracy):
        accuracy_text = "--" if accuracy is None else f"{accuracy:.1%}"
        return (
            f"TP {counts['TP']}   FP {counts['FP']}   "
            f"TN {counts['TN']}   FN {counts['FN']}   "
            f"Accuracy {accuracy_text}"
        )

    def update_metrics(self, counts):
        self.metrics_label.configure(
            text=self._metrics_text(counts, calculate_accuracy(counts))
        )

    def update_turn_count(self, turn_count, last_turn):
        self.turn_label.configure(
            text=f"Turn events: {turn_count} ({last_turn or 'None'})"
        )

    def update_trial(self, command, seconds_remaining):
        self.current_command = command
        self.trial_label.configure(
            text=f"{command} - {seconds_remaining}s remaining"
        )

    def update_transition(self, seconds_remaining):
        self.current_command = None
        self.trial_label.configure(text=f"Next command in {seconds_remaining}s")

    def draw_gaze_overlay(self, screen_xy, turn_detector, screen_w):
        super().draw_gaze_overlay(screen_xy, turn_detector, screen_w)
        self.canvas.delete("baseline-evaluation")
        if self.current_command is None:
            return

        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        center_y = canvas_h // 2
        self.canvas.create_rectangle(
            canvas_w // 10,
            center_y - 60,
            canvas_w * 9 // 10,
            center_y + 60,
            fill="#000000",
            stipple="gray50",
            outline="#ff2020",
            width=3,
            tags="baseline-evaluation",
        )
        self.canvas.create_text(
            canvas_w // 2,
            center_y,
            text=self.current_command,
            fill="#ff2020",
            font=("Segoe UI", 48, "bold"),
            tags="baseline-evaluation",
        )


def main():
    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path=str(
                BASE_DIR / "models" / "snapshots" / "face_landmarker.task"
            )
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        print("Error: Could not open camera.")
        return

    screen_w, screen_h = get_screen_size()
    calibrator = AffineCalibrator(screen_w, screen_h)
    turn_detector = DirectionTurnDetector(FILL_SECONDS, TURN_MESSAGE_SECONDS)

    root = tk.Tk()
    root.title("Automatic Page Turner")
    root.attributes("-fullscreen", True)
    root.configure(bg="#202020")

    recorder = None
    evaluation_active = False
    current_trial = None
    cooldown_until = None
    turn_count = 0
    last_turn = None

    def start_evaluation():
        nonlocal recorder, evaluation_active

        try:
            recorder = MetricsCsv(BASELINE_METRICS_PATH)
        except OSError as exc:
            print(f"Error: Could not start evaluation: {exc}")
            pdf_viewer.status_label.configure(text="Could not start evaluation")
            return

        turn_detector.reset()
        evaluation_active = True
        pdf_viewer.evaluate_button.configure(text="Evaluating", state=tk.DISABLED)
        pdf_viewer.update_metrics(recorder.counts)
        if pdf_viewer.doc is None:
            pdf_viewer.trial_label.configure(
                text="Open a PDF to begin the structured test"
            )

    pdf_viewer = BaselinePdfViewer(root, calibrator, start_evaluation)

    if len(sys.argv) > 1:
        startup_pdf = Path(sys.argv[1])
        if startup_pdf.is_file() and startup_pdf.suffix.lower() == ".pdf":
            pdf_viewer.doc = fitz.open(startup_pdf)
            pdf_viewer.page_index = 0
            pdf_viewer.render()
    else:
        root.after(100, pdf_viewer.open_pdf)

    closing = False

    def close_window():
        nonlocal closing
        if not closing:
            closing = True
            root.quit()
            root.destroy()
        return "break"

    def handle_close_key(event):
        if event.keysym.lower() in ("escape", "q"):
            return close_window()

    def handle_key(event):
        key = event.keysym.lower()
        if key in ("escape", "q"):
            return close_window()
        elif key == "left":
            pdf_viewer.previous_page()
        elif key == "right":
            pdf_viewer.next_page()

    root.bind("<Escape>", handle_close_key)
    root.bind("<KeyPress-q>", handle_close_key)
    root.bind("<KeyPress-Q>", handle_close_key)
    root.bind_all("<KeyPress>", handle_key)
    root.after_idle(root.focus_force)
    root.after_idle(pdf_viewer.canvas.focus_set)
    root.protocol("WM_DELETE_WINDOW", close_window)
    left_turn_handled = False
    right_turn_handled = False

    def process_gaze(landmarker):
        nonlocal left_turn_handled, right_turn_handled
        nonlocal current_trial, cooldown_until, turn_count, last_turn

        if not root.winfo_exists():
            return

        ret, frame = cap.read()
        if not ret:
            turn_detector.update("center", time.monotonic())
            root.after(30, process_gaze, landmarker)
            return

        rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = int(time.monotonic() * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        eye_directions = []
        if result.face_landmarks:
            face = result.face_landmarks[0]
            height, width = frame.shape[:2]
            for eye in (RIGHT_EYE, LEFT_EYE):
                points = {
                    name: px(face, index, width, height)
                    for name, index in eye.items()
                }
                eye_directions.append(viewing_direction(points))

        direction = combined_direction(eye_directions)
        now = time.monotonic()
        turn_detector.update(direction, now)

        if evaluation_active:
            if pdf_viewer.doc is None:
                current_trial = None
                cooldown_until = None
                pdf_viewer.trial_label.configure(
                    text="Open a PDF to begin the structured test"
                )
            elif current_trial is None:
                if cooldown_until is None or now >= cooldown_until:
                    current_trial = {
                        "command": random.choice(COMMANDS),
                        "started_at": now,
                        "turns": set(),
                    }
                    cooldown_until = None
                else:
                    pdf_viewer.update_transition(
                        max(1, math.ceil(cooldown_until - now))
                    )
            elif now - current_trial["started_at"] >= TRIAL_SECONDS:
                outcome = classify_trial(
                    current_trial["command"], current_trial["turns"]
                )
                recorder.record(current_trial["command"], outcome)
                pdf_viewer.update_metrics(recorder.counts)
                current_trial = None
                cooldown_until = now + TRIAL_COOLDOWN_SECONDS
                pdf_viewer.update_transition(TRIAL_COOLDOWN_SECONDS)

            if current_trial is not None:
                remaining = max(
                    0,
                    math.ceil(
                        TRIAL_SECONDS - (now - current_trial["started_at"])
                    ),
                )
                pdf_viewer.update_trial(current_trial["command"], remaining)

        screen_xy = {
            "left": (0, screen_h // 2),
            "right": (screen_w - 1, screen_h // 2),
            "up": (screen_w // 2, 0),
            "down": (screen_w // 2, screen_h - 1),
            "center": (screen_w // 2, screen_h // 2),
        }[direction]

        if turn_detector.left_turn and not left_turn_handled:
            pdf_viewer.previous_page()
            if evaluation_active:
                turn_count += 1
                last_turn = "LEFT"
                if current_trial is not None:
                    current_trial["turns"].add("LEFT")
            left_turn_handled = True
        elif not turn_detector.left_turn:
            left_turn_handled = False

        if turn_detector.right_turn and not right_turn_handled:
            pdf_viewer.next_page()
            if evaluation_active:
                turn_count += 1
                last_turn = "RIGHT"
                if current_trial is not None:
                    current_trial["turns"].add("RIGHT")
            right_turn_handled = True
        elif not turn_detector.right_turn:
            right_turn_handled = False

        if evaluation_active:
            pdf_viewer.update_turn_count(turn_count, last_turn)
        pdf_viewer.status_label.configure(text=f"Detected direction: {direction}")
        pdf_viewer.draw_gaze_overlay(screen_xy, turn_detector, screen_w)
        root.after(1, process_gaze, landmarker)

    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            root.after(0, process_gaze, landmarker)
            root.mainloop()
    finally:
        cap.release()
        cv.destroyAllWindows()
        if pdf_viewer.doc is not None:
            pdf_viewer.doc.close()
        if recorder is not None:
            recorder.close()
            print(f"Evaluation CSV saved to: {recorder.path}")
        if root.winfo_exists():
            root.destroy()


if __name__ == "__main__":
    main()
