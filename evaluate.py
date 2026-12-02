#!/usr/bin/env python3
"""Fast, hardware-independent evaluation of gaze-calibration math and turn logic."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from main import AffineCalibrator, GazeTurnDetector


def calibration_results(screen_w=1920, screen_h=1080):
    calibrator = AffineCalibrator(screen_w, screen_h)
    calibrator.start()

    residuals = []
    for target, (screen_x, screen_y) in zip(
        calibrator.targets,
        calibrator.targets,
    ):
        source = np.array(
            [(screen_x - screen_w / 2) / (screen_w / 2),
             (screen_y - screen_h / 2) / (screen_h / 2),
             1.0],
            dtype=np.float32,
        )
        del target
        calibrator.add_sample(source[:2])

    # The synthetic source points are not known to be affine in the 9-point target
    # coordinate system. Measure the resulting fitted predictions instead.
    for cam_xy, (screen_x, screen_y) in zip(calibrator.samples_cam, calibrator.samples_screen):
        prediction = calibrator.predict(cam_xy)
        residuals.append(float(np.hypot(prediction[0] - screen_x,
                                        prediction[1] - screen_y)))

    return {
        "samples": len(calibrator.samples_cam),
        "mean_residual_px": float(np.mean(residuals)) if residuals else None,
        "max_residual_px": float(np.max(residuals)) if residuals else None,
        "fit_completed": calibrator.matrix is not None,
    }


def turn_results():
    detector = GazeTurnDetector(zone_width=300, fill_seconds=1.75,
                                message_seconds=3.0)
    detector.update((100.0, 540.0), 1920, now=1.0, dt=1.75)
    left_triggered = detector.left_fill >= 1.0 or detector.left_turn

    detector = GazeTurnDetector(zone_width=300, fill_seconds=1.75,
                                message_seconds=3.0)
    detector.update((1900.0, 540.0), 1920, now=1.0, dt=1.75)
    right_triggered = detector.right_fill >= 1.0 or detector.right_turn

    center = GazeTurnDetector(zone_width=300, fill_seconds=1.75,
                              message_seconds=3.0)
    center.update((960.0, 540.0), 1920, now=1.0, dt=1.75)

    return {
        "left_zone_triggered": bool(left_triggered),
        "right_zone_triggered": bool(right_triggered),
        "center_fill_left": float(center.left_fill),
        "center_fill_right": float(center.right_fill),
        "left_zone_fill": float(detector.left_fill),
        "right_zone_fill": float(detector.right_fill),
    }


def write_csv(path, calibration, turns):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value", "unit", "status"])
        for name, value in calibration.items():
            writer.writerow([f"calibration_{name}", value, "px/count/bool", "measured"])
        for name, value in turns.items():
            writer.writerow([f"turn_{name}", value, "bool/fill", "measured"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    calibration = calibration_results()
    turns = turn_results()
    report = {
        "evaluation_type": "hardware-independent synthetic unit evaluation",
        "calibration": calibration,
        "turn_logic": turns,
        "limitations": [
            "Does not measure real gaze error or camera frame rate.",
            "Does not replace a held-out, device-specific user study.",
            "Synthetic results do not establish page-turn success in the field.",
        ],
    }

    (args.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    write_csv(args.output_dir / "metrics.csv", calibration, turns)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
