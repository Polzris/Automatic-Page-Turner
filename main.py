import ctypes
import sys
import time
from pathlib import Path

import cv2 as cv
import mediapipe as mp
import numpy as np
import scipy.io as sio
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import tkinter as tk
from tkinter import filedialog, ttk

import pymupdf as fitz
from PIL import Image, ImageTk

# --- Configuration ---
MODEL_DEF = Path("models/itracker_deploy.prototxt")
MODEL_WEIGHTS = Path("models/snapshots/itracker25x_iter_92000.caffemodel")
MEAN_FACE = Path("models/mean_images/mean_face_224.mat")
MEAN_LEFT = Path("models/mean_images/mean_left_224.mat")
MEAN_RIGHT = Path("models/mean_images/mean_right_224.mat")

INPUT_SIZE = (224, 224)
GRID_SIZE = 25
SMOOTHING = 0.85

DOT_RADIUS = 60
ZONE_WIDTH = int(DOT_RADIUS * 5)
FILL_SECONDS = 1.75
TURN_MESSAGE_SECONDS = 3.0


def get_screen_size():
    try:
        user32 = ctypes.windll.user32
        return user32.GetSystemMetrics(0), user32.GetSystemMetrics(1)
    except Exception:
        return 1920, 1080


# --- Stage 2: Face detection and landmarks ---
# Tight eye contours from MediaPipe Face Mesh.
RIGHT_EYE_INDICES = [33, 133, 159, 145, 160, 144, 158, 153, 173]
LEFT_EYE_INDICES = [362, 263, 386, 374, 387, 373, 385, 380, 398]


def clamp_rect(x, y, w, h, frame_w, frame_h):
    x = max(0, min(int(x), frame_w - 1))
    y = max(0, min(int(y), frame_h - 1))
    w = max(1, int(w))
    h = max(1, int(h))
    w = min(w, frame_w - x)
    h = min(h, frame_h - y)
    return x, y, w, h


def crop_repeating_edge(image, rect):
    x, y, w, h = [int(v) for v in rect]
    frame_h, frame_w = image.shape[:2]

    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(frame_w, x + w)
    y1 = min(frame_h, y + h)

    crop = image[y0:y1, x0:x1]
    if crop.size == 0:
        return np.zeros((h, w, 3), dtype=image.dtype)

    top = y0 - y
    left = x0 - x
    bottom = (y + h) - y1
    right = (x + w) - x1

    if top > 0 or left > 0 or bottom > 0 or right > 0:
        crop = cv.copyMakeBorder(
            crop, top, bottom, left, right, borderType=cv.BORDER_REPLICATE
        )

    return crop


def rect_from_points(points_xy, frame_w, frame_h, margin=0.15):
    xs = points_xy[:, 0]
    ys = points_xy[:, 1]
    x_min = np.min(xs)
    x_max = np.max(xs)
    y_min = np.min(ys)
    y_max = np.max(ys)
    w = x_max - x_min
    h = y_max - y_min

    x = x_min - margin * w
    y = y_min - margin * h
    w = (1.0 + 2.0 * margin) * w
    h = (1.0 + 2.0 * margin) * h
    return clamp_rect(x, y, w, h, frame_w, frame_h)


def landmarks_to_pixels(face_landmarks, frame_w, frame_h):
    pts = np.array(
        [(lm.x * frame_w, lm.y * frame_h) for lm in face_landmarks], dtype=np.float32
    )
    return pts


def build_landmarker_options():
    return vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(
            model_asset_path="models/snapshots/face_landmarker.task"
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


# --- Stage 3: Gaze classification ---
def load_mean_image(path):
    mat = sio.loadmat(str(path))
    return mat["image_mean"].astype(np.float32)


def preprocess_crop(crop_bgr, mean_rgb):
    crop_rgb = cv.cvtColor(crop_bgr, cv.COLOR_BGR2RGB)
    crop_rgb = cv.resize(crop_rgb, INPUT_SIZE, interpolation=cv.INTER_LINEAR)
    crop_rgb = crop_rgb.astype(np.float32)
    crop_rgb = crop_rgb - mean_rgb
    return np.transpose(crop_rgb, (2, 0, 1))


def make_face_grid(face_rect, frame_w, frame_h, grid_size=GRID_SIZE):
    x, y, w, h = face_rect
    scale_x = grid_size / float(frame_w)
    scale_y = grid_size / float(frame_h)

    x_lo = int(round(x * scale_x))
    y_lo = int(round(y * scale_y))
    gw = int(round(w * scale_x))
    gh = int(round(h * scale_y))

    x_hi = x_lo + gw
    y_hi = y_lo + gh

    x_lo = max(0, min(grid_size, x_lo))
    y_lo = max(0, min(grid_size, y_lo))
    x_hi = max(0, min(grid_size, x_hi))
    y_hi = max(0, min(grid_size, y_hi))

    grid = np.zeros((grid_size, grid_size), dtype=np.float32)
    if x_hi > x_lo and y_hi > y_lo:
        grid[y_lo:y_hi, x_lo:x_hi] = 1.0

    # Match Matlab flatten convention used by the original code.
    return grid.T.reshape(-1)


def load_itracker_net(model_def, model_weights):
    if hasattr(cv.dnn, "readNetFromCaffe"):
        return cv.dnn.readNetFromCaffe(str(model_def), str(model_weights))

    if hasattr(cv.dnn, "readNet"):
        try:
            return cv.dnn.readNet(str(model_weights), str(model_def), "caffe")
        except TypeError:
            return cv.dnn.readNet(str(model_weights), str(model_def))

    raise RuntimeError("OpenCV DNN Caffe loader is unavailable in this build.")


def estimate_camera_gaze(
    frame,
    net,
    landmarker,
    mean_face,
    mean_left,
    mean_right,
    ema_cam,
    face_margin,
    eye_margin,
):
    frame_h, frame_w = frame.shape[:2]
    rgb = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    timestamp_ms = int(time.monotonic() * 1000)
    result = landmarker.detect_for_video(mp_image, timestamp_ms)

    cam_xy = None
    if result.face_landmarks:
        # Stage 2 provides face and eye regions; Stage 3 classifies the crops.
        face_lm = result.face_landmarks[0]
        all_pts = landmarks_to_pixels(face_lm, frame_w, frame_h)

        face_rect = rect_from_points(all_pts, frame_w, frame_h, margin=face_margin)
        right_eye_rect = rect_from_points(
            all_pts[RIGHT_EYE_INDICES], frame_w, frame_h, margin=eye_margin
        )
        left_eye_rect = rect_from_points(
            all_pts[LEFT_EYE_INDICES], frame_w, frame_h, margin=eye_margin
        )

        face_crop = crop_repeating_edge(frame, face_rect)
        left_crop = crop_repeating_edge(frame, left_eye_rect)
        right_crop = crop_repeating_edge(frame, right_eye_rect)

        face_blob = preprocess_crop(face_crop, mean_face)[np.newaxis, ...]
        left_blob = preprocess_crop(left_crop, mean_left)[np.newaxis, ...]
        right_blob = preprocess_crop(right_crop, mean_right)[np.newaxis, ...]
        grid = make_face_grid(face_rect, frame_w, frame_h).reshape(1, 625, 1, 1)

        net.setInput(left_blob, "image_left")
        net.setInput(right_blob, "image_right")
        net.setInput(face_blob, "image_face")
        net.setInput(grid, "facegrid")

        pred = net.forward("fc3").reshape(-1)
        cam_xy = (float(pred[0]), float(pred[1]))

        if ema_cam is None:
            ema_cam = np.array(cam_xy, dtype=np.float32)
        else:
            ema_cam = SMOOTHING * ema_cam + (1.0 - SMOOTHING) * np.array(
                cam_xy, dtype=np.float32
            )
        cam_xy = (float(ema_cam[0]), float(ema_cam[1]))

    return cam_xy, ema_cam


# --- Stage 4: Map gaze to a screen position ---
def approximate_screen_position(cam_xy, screen_w, screen_h):
    range_x_cm = 15.0
    range_y_cm = 10.0
    x = screen_w / 2 + cam_xy[0] * screen_w / (2 * range_x_cm)
    y = screen_h / 2 + cam_xy[1] * screen_h / (2 * range_y_cm)
    return (
        float(np.clip(x, 0, screen_w - 1)),
        float(np.clip(y, 0, screen_h - 1)),
    )


class AffineCalibrator:
    def __init__(self, screen_w, screen_h):
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.targets = [
            (0.10 * screen_w, 0.10 * screen_h),
            (0.50 * screen_w, 0.10 * screen_h),
            (0.90 * screen_w, 0.10 * screen_h),
            (0.10 * screen_w, 0.50 * screen_h),
            (0.50 * screen_w, 0.50 * screen_h),
            (0.90 * screen_w, 0.50 * screen_h),
            (0.10 * screen_w, 0.90 * screen_h),
            (0.50 * screen_w, 0.90 * screen_h),
            (0.90 * screen_w, 0.90 * screen_h),
        ]
        self.samples_cam = []
        self.samples_screen = []
        self.target_idx = 0
        self.matrix = None
        self.active = False

    def start(self):
        self.samples_cam = []
        self.samples_screen = []
        self.target_idx = 0
        self.matrix = None
        self.active = True

    def add_sample(self, cam_xy):
        if not self.active or self.target_idx >= len(self.targets):
            return
        self.samples_cam.append([cam_xy[0], cam_xy[1], 1.0])
        self.samples_screen.append(self.targets[self.target_idx])
        self.target_idx += 1

        if self.target_idx >= len(self.targets):
            self._fit()
            self.active = False

    def add_arbitrary_sample(self, cam_xy, screen_xy):
        if cam_xy is None:
            return False
        self.samples_cam.append([cam_xy[0], cam_xy[1], 1.0])
        self.samples_screen.append(screen_xy)
        if len(self.samples_cam) >= 3:
            self._fit()
            self.active = False
            return True
        return False

    def _fit(self):
        a = np.asarray(self.samples_cam, dtype=np.float32)
        b = np.asarray(self.samples_screen, dtype=np.float32)
        coeff, _, _, _ = np.linalg.lstsq(a, b, rcond=None)
        self.matrix = coeff

    def predict(self, cam_xy):
        if self.matrix is None:
            return None
        v = np.array([cam_xy[0], cam_xy[1], 1.0], dtype=np.float32)
        out = v @ self.matrix
        x = float(np.clip(out[0], 0, self.screen_w - 1))
        y = float(np.clip(out[1], 0, self.screen_h - 1))
        return x, y

    def status_text(self):
        if self.active and self.target_idx < len(self.targets):
            tx, ty = self.targets[self.target_idx]
            return f"Calibrating {self.target_idx + 1}/{len(self.targets)} target=({int(tx)}, {int(ty)})"
        if self.matrix is not None:
            return "Calibrated"
        return "Uncalibrated"


def draw_gaze_screen(
    calibrator,
    screen_w,
    screen_h,
    screen_xy=None,
    raw_cam=None,
    ema_cam=None,
    manual_offset=(0.0, 0.0),
    arbitrary_count=0,
    face_margin=0.10,
    eye_margin=0.60,
):
    screen = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    if calibrator.active:
        for idx, (x, y) in enumerate(calibrator.targets):
            point = (int(round(x)), int(round(y)))
            color = (0, 255, 255) if idx == calibrator.target_idx else (120, 120, 120)
            cv.circle(screen, point, 26, color, 3, cv.LINE_AA)
            cv.circle(screen, point, 5, color, -1, cv.LINE_AA)

        cv.putText(
            screen,
            "Look at the highlighted circle and press SPACE",
            (30, 50),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )
    else:
        if calibrator.matrix is None:
            status = "Uncalibrated - approximate gaze; press C to calibrate"
        else:
            status = "Calibrated gaze tracking"
        cv.putText(
            screen,
            status,
            (30, 50),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )
        if screen_xy is not None:
            point = (int(round(screen_xy[0])), int(round(screen_xy[1])))
            cv.circle(screen, point, DOT_RADIUS, (0, 255, 0), -1, cv.LINE_AA)

        y = 85
        if raw_cam is not None:
            cv.putText(
                screen,
                f"Raw cam: x={raw_cam[0]:+.2f} y={raw_cam[1]:+.2f}",
                (30, y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (180, 180, 255),
                2,
                cv.LINE_AA,
            )
        y += 35
        if ema_cam is not None:
            cv.putText(
                screen,
                f"EMA cam: x={ema_cam[0]:+.2f} y={ema_cam[1]:+.2f}",
                (30, y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (180, 255, 180),
                2,
                cv.LINE_AA,
            )
        y += 35
        if screen_xy is not None:
            cv.putText(
                screen,
                f"Screen px: x={int(screen_xy[0])} y={int(screen_xy[1])}",
                (30, y),
                cv.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv.LINE_AA,
            )
        y += 35
        cv.putText(
            screen,
            f"Manual offset: x={int(manual_offset[0])} y={int(manual_offset[1])}",
            (30, y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 180, 180),
            2,
            cv.LINE_AA,
        )
        y += 35
        cv.putText(
            screen,
            f"Click-calibration samples: {arbitrary_count}",
            (30, y),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )
        cv.putText(
            screen,
            "Arrows: nudge | Left click: calibrate | C: 9-point routine",
            (30, y + 35),
            cv.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv.LINE_AA,
        )

    cv.putText(
        screen,
        f"Face margin: {face_margin:.2f} ([ / ])   Eye margin: {eye_margin:.2f} (, / .)",
        (30, screen_h - 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )
    return screen


# --- Stage 5: Decide whether to turn a page ---
class GazeTurnDetector:
    def __init__(self, zone_width, fill_seconds, message_seconds):
        self.zone_width = zone_width
        self.fill_seconds = fill_seconds
        self.message_seconds = message_seconds
        self.left_fill = 0.0
        self.right_fill = 0.0
        self.left_armed = True
        self.right_armed = True
        self.left_turn = False
        self.right_turn = False
        self.turn_message = ""
        self.turn_message_until = 0.0

    def update(self, screen_xy, screen_w, now, dt):
        if now >= self.turn_message_until:
            self.left_turn = False
            self.right_turn = False

        if screen_xy is None:
            decay = dt / self.fill_seconds
            self.left_fill = max(0.0, self.left_fill - decay)
            self.right_fill = max(0.0, self.right_fill - decay)
            return

        sx, _ = screen_xy
        in_left = sx < self.zone_width
        in_right = sx >= screen_w - self.zone_width
        if not in_left:
            self.left_armed = True
        if not in_right:
            self.right_armed = True

        change = dt / self.fill_seconds

        if in_left:
            if self.left_armed:
                self.left_fill = min(1.0, self.left_fill + change)
            else:
                self.left_fill = 0.0
            self.right_fill = max(0.0, self.right_fill - change)
        elif in_right:
            if self.right_armed:
                self.right_fill = min(1.0, self.right_fill + change)
            else:
                self.right_fill = 0.0
            self.left_fill = max(0.0, self.left_fill - change)
        else:
            decay = change
            self.left_fill = max(0.0, self.left_fill - decay)
            self.right_fill = max(0.0, self.right_fill - decay)

        if self.left_fill >= 1.0:
            self.left_turn = True
            self.right_turn = False
            self.turn_message = "left_turn"
            self.turn_message_until = now + self.message_seconds
            self.left_fill = 0.0
            self.left_armed = False

        if self.right_fill >= 1.0:
            self.right_turn = True
            self.left_turn = False
            self.turn_message = "right_turn"
            self.turn_message_until = now + self.message_seconds
            self.right_fill = 0.0
            self.right_armed = False

    def draw(self, canvas, now):
        h, w = canvas.shape[:2]

        cv.rectangle(canvas, (0, 0), (self.zone_width, h), (70, 70, 70), -1)
        cv.rectangle(canvas, (w - self.zone_width, 0), (w, h), (70, 70, 70), -1)

        left_height = int(h * self.left_fill)
        right_height = int(h * self.right_fill)
        cv.rectangle(
            canvas, (0, h - left_height), (self.zone_width, h), (0, 180, 255), -1
        )
        cv.rectangle(
            canvas, (w - self.zone_width, h - right_height), (w, h), (0, 180, 255), -1
        )

        cv.rectangle(canvas, (0, 0), (self.zone_width - 1, h - 1), (220, 220, 220), 2)
        cv.rectangle(
            canvas, (w - self.zone_width, 0), (w - 1, h - 1), (220, 220, 220), 2
        )

        if now < self.turn_message_until:
            remaining = self.turn_message_until - now
            alpha = min(1.0, remaining / 0.5)
            text = self.turn_message
            font_scale = 1.2
            thickness = 3
            (text_w, text_h), _ = cv.getTextSize(
                text, cv.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            x = (w - text_w) // 2
            y = text_h + 35
            overlay = canvas.copy()
            cv.putText(
                overlay,
                text,
                (x, y),
                cv.FONT_HERSHEY_SIMPLEX,
                font_scale,
                (0, 255, 255),
                thickness,
            )
            cv.addWeighted(overlay, alpha, canvas, 1.0 - alpha, 0, canvas)


def make_crop_preview(
    face_crop, left_crop, right_crop, screen_w, screen_h, face_margin, eye_margin
):
    crops = []
    for label, crop in (
        ("Face", face_crop),
        ("Left eye", left_crop),
        ("Right eye", right_crop),
    ):
        if crop is None:
            panel = np.zeros((224, 224, 3), dtype=np.uint8)
        else:
            panel = cv.resize(crop, (224, 224), interpolation=cv.INTER_NEAREST)
        cv.putText(
            panel,
            label,
            (12, 28),
            cv.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2,
            cv.LINE_AA,
        )
        crops.append(panel)
    preview = np.hstack(crops)
    preview = cv.resize(preview, (screen_w, screen_h), interpolation=cv.INTER_NEAREST)
    cv.putText(
        preview,
        f"Face margin: {face_margin:.2f} ([ / ])   Eye margin: {eye_margin:.2f} (, / .)   F: gaze view",
        (30, screen_h - 30),
        cv.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv.LINE_AA,
    )
    return preview


# --- Presentation: PDF viewer and gaze feedback ---
class PdfViewer:
    def __init__(self, root, calibrator):
        self.root = root
        self.calibrator = calibrator
        self.doc = None
        self.page_index = 0
        self.photo = None
        self.show_gaze = True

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
        self.calibrate_button = ttk.Button(
            toolbar, text="Calibrate", command=self.start_calibration, state=tk.DISABLED
        )
        self.calibrate_button.pack(side=tk.LEFT, padx=6)
        self.gaze_button = ttk.Button(
            toolbar, text="Hide gaze", command=self.toggle_gaze
        )
        self.gaze_button.pack(side=tk.LEFT, padx=6)

        self.page_label = ttk.Label(toolbar, text="No PDF loaded")
        self.page_label.pack(side=tk.LEFT, padx=12)

        self.status_label = ttk.Label(toolbar, text="Look left/right to turn pages")
        self.status_label.pack(side=tk.RIGHT, padx=12)

        self.canvas = tk.Canvas(root, bg="#202020", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", lambda _event: self.render())

    def start_calibration(self):
        if self.doc is None:
            return
        self.calibrator.start()
        self.canvas.focus_set()
        print("Calibration started. Look at each target and press SPACE.")

    def toggle_gaze(self):
        self.show_gaze = not self.show_gaze
        self.gaze_button.configure(text="Hide gaze" if self.show_gaze else "Show gaze")
        self.canvas.focus_set()

    def open_pdf(self):
        path = filedialog.askopenfilename(
            title="Choose a PDF",
            filetypes=[("PDF files", "*.pdf")],
        )
        if not path:
            return

        if self.doc is not None:
            self.doc.close()

        self.doc = fitz.open(path)
        self.page_index = 0
        self.render()

    def previous_page(self):
        if self.doc is None or self.page_index <= 0:
            return
        self.page_index -= 1
        self.render()

    def next_page(self):
        if self.doc is None or self.page_index >= self.doc.page_count - 1:
            return
        self.page_index += 1
        self.render()

    def render(self):
        if self.doc is None:
            self.calibrate_button.configure(state=tk.DISABLED)
            self.canvas.delete("all")
            cw = max(self.canvas.winfo_width(), 1)
            ch = max(self.canvas.winfo_height(), 1)
            self.canvas.create_text(
                cw // 2,
                ch // 2,
                text="Open a PDF to begin",
                fill="white",
                font=("Segoe UI", 24),
            )
            return

        self.calibrate_button.configure(state=tk.NORMAL)
        cw = max(self.canvas.winfo_width(), 1)
        ch = max(self.canvas.winfo_height(), 1)
        page = self.doc.load_page(self.page_index)
        page_rect = page.rect
        scale = min(cw / page_rect.width, ch / page_rect.height)
        pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        image = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        self.photo = ImageTk.PhotoImage(image)

        self.canvas.delete("all")
        x = (cw - pix.width) // 2
        y = (ch - pix.height) // 2
        self.canvas.create_image(x, y, anchor=tk.NW, image=self.photo)
        self.page_label.configure(
            text=f"Page {self.page_index + 1} / {self.doc.page_count}"
        )

    def draw_gaze_overlay(self, screen_xy, turn_detector, screen_w):
        if self.doc is None:
            return

        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw <= 1 or ch <= 1:
            return

        self.canvas.delete("gaze")
        zone_width = max(20, int(cw * ZONE_WIDTH / screen_w))
        self.canvas.create_rectangle(
            0,
            0,
            zone_width,
            ch,
            fill="#4a4a4a",
            stipple="gray25",
            outline="",
            tags="gaze",
        )
        self.canvas.create_rectangle(
            cw - zone_width,
            0,
            cw,
            ch,
            fill="#4a4a4a",
            stipple="gray25",
            outline="",
            tags="gaze",
        )

        lh = int(ch * turn_detector.left_fill)
        rh = int(ch * turn_detector.right_fill)
        self.canvas.create_rectangle(
            0,
            ch - lh,
            zone_width,
            ch,
            fill="#ffb400",
            outline="",
            tags="gaze",
        )
        self.canvas.create_rectangle(
            cw - zone_width,
            ch - rh,
            cw,
            ch,
            fill="#ffb400",
            outline="",
            tags="gaze",
        )

        if self.show_gaze and screen_xy is not None:
            gx = int(np.clip(screen_xy[0] - self.canvas.winfo_rootx(), 0, cw - 1))
            gy = int(np.clip(screen_xy[1] - self.canvas.winfo_rooty(), 0, ch - 1))
            radius = max(8, int(DOT_RADIUS * cw / screen_w))
            self.canvas.create_oval(
                gx - radius,
                gy - radius,
                gx + radius,
                gy + radius,
                fill="#00d66b",
                outline="white",
                width=2,
                tags="gaze",
            )

        if self.calibrator.active:
            canvas_x = self.canvas.winfo_rootx()
            canvas_y = self.canvas.winfo_rooty()
            for idx, (x, y) in enumerate(self.calibrator.targets):
                gx = int(round(x - canvas_x))
                gy = int(round(y - canvas_y))
                color = "#00ffff" if idx == self.calibrator.target_idx else "#787878"
                self.canvas.create_oval(
                    gx - 26,
                    gy - 26,
                    gx + 26,
                    gy + 26,
                    outline=color,
                    width=3,
                    tags="gaze",
                )
                self.canvas.create_oval(
                    gx - 5,
                    gy - 5,
                    gx + 5,
                    gy + 5,
                    fill=color,
                    outline=color,
                    tags="gaze",
                )
            self.canvas.create_text(
                30,
                30,
                anchor=tk.NW,
                text="Look at the highlighted circle and press SPACE",
                fill="white",
                font=("Segoe UI", 16, "bold"),
                tags="gaze",
            )

        now = time.monotonic()
        if now < turn_detector.turn_message_until:
            self.canvas.create_text(
                cw // 2,
                35,
                text=turn_detector.turn_message,
                fill="#ffd400",
                font=("Segoe UI", 22, "bold"),
                tags="gaze",
            )


def main():
    # --- Runtime orchestration ---
    # Stage 3 setup: load the gaze classifier and its input means.
    if not MODEL_DEF.exists() or not MODEL_WEIGHTS.exists():
        print("Error: Caffe model files were not found.")
        print(f"Expected: {MODEL_DEF} and {MODEL_WEIGHTS}")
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
        print("Error: Failed to load the Caffe iTracker model via OpenCV DNN.")
        print(f"Details: {exc}")
        print(
            "Install a compatible OpenCV build if this persists (for example: opencv-python<5)."
        )
        return

    # Stage 1: open the camera feed used to produce frames for the pipeline.
    cap = cv.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open camera.")
        return

    screen_w, screen_h = get_screen_size()
    calibrator = AffineCalibrator(screen_w, screen_h)
    turn_detector = GazeTurnDetector(ZONE_WIDTH, FILL_SECONDS, TURN_MESSAGE_SECONDS)
    ema_cam = None
    last_update = time.monotonic()

    root = tk.Tk()
    root.title("Automatic Page Turner")
    root.attributes("-fullscreen", True)
    root.configure(bg="#202020")

    pdf_viewer = PdfViewer(root, calibrator)

    if len(sys.argv) > 1:
        startup_pdf = sys.argv[1]
        if Path(startup_pdf).is_file() and startup_pdf.lower().endswith(".pdf"):
            if pdf_viewer.doc is not None:
                pdf_viewer.doc.close()
            pdf_viewer.doc = fitz.open(startup_pdf)
            pdf_viewer.page_index = 0
            pdf_viewer.render()
    else:
        root.after(100, pdf_viewer.open_pdf)

    root.update_idletasks()

    face_margin = 0.10
    eye_margin = 0.60
    left_turn_handled = False
    right_turn_handled = False

    def handle_key(event):
        nonlocal face_margin, eye_margin
        key = event.keysym.lower()

        if key == "escape" or key == "q":
            on_close()
        elif key == "left":
            pdf_viewer.previous_page()
        elif key == "right":
            pdf_viewer.next_page()
        elif key == "c" and pdf_viewer.doc is not None:
            pdf_viewer.start_calibration()
        elif key == "bracketleft":
            face_margin = max(0.0, round(face_margin - 0.05, 2))
        elif key == "bracketright":
            face_margin = min(2.0, round(face_margin + 0.05, 2))
        elif key == "comma":
            eye_margin = max(0.0, round(eye_margin - 0.05, 2))
        elif key == "period":
            eye_margin = min(2.0, round(eye_margin + 0.05, 2))
        elif key == "space" and cam_xy_state[0] is not None:
            calibrator.add_sample(cam_xy_state[0])
            if calibrator.active:
                print(
                    f"Captured calibration sample {calibrator.target_idx}/{len(calibrator.targets)}."
                )
            elif calibrator.matrix is not None:
                print("Calibration complete.")

    root.bind("<Key>", handle_key)
    cam_xy_state = [None]

    # Stages 2-5: detect landmarks, classify gaze, map it to the screen,
    # then update the page-turn decision for each camera frame.
    def process_gaze():
        nonlocal ema_cam, last_update, left_turn_handled, right_turn_handled

        if not cap.isOpened() or not root.winfo_exists():
            return

        ret, frame = cap.read()
        if not ret:
            root.after(30, process_gaze)
            return

        cam_xy, ema_cam = estimate_camera_gaze(
            frame,
            net,
            landmarker,
            mean_face,
            mean_left,
            mean_right,
            ema_cam,
            face_margin,
            eye_margin,
        )
        screen_xy = calibrator.predict(cam_xy) if cam_xy is not None else None

        cam_xy_state[0] = cam_xy

        now = time.monotonic()
        dt = max(0.0, now - last_update)
        last_update = now
        turn_detector.update(screen_xy, screen_w, now, dt)

        if turn_detector.left_turn and not left_turn_handled:
            pdf_viewer.previous_page()
            left_turn_handled = True
        elif not turn_detector.left_turn:
            left_turn_handled = False

        if turn_detector.right_turn and not right_turn_handled:
            pdf_viewer.next_page()
            right_turn_handled = True
        elif not turn_detector.right_turn:
            right_turn_handled = False

        pdf_viewer.draw_gaze_overlay(screen_xy, turn_detector, screen_w)

        root.update_idletasks()
        root.update()
        root.after(1, process_gaze)

    def on_close():
        cap.release()
        cv.destroyAllWindows()
        if pdf_viewer.doc is not None:
            pdf_viewer.doc.close()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    with vision.FaceLandmarker.create_from_options(
        build_landmarker_options()
    ) as landmarker:
        process_gaze()
        root.mainloop()


if __name__ == "__main__":
    # Start the camera-to-page-turn application.
    main()
