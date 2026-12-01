"""Download the detection models once, so later analyses also work offline.

Run automatically by the setup scripts; safe to run again. Writes models/accurate.ok when all
models of the (only) Accurate analysis mode are in place, so the start scripts can tell whether an
older installation still needs them.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gazeplay.config import MODELS_DIR, Settings  # noqa: E402
from gazeplay.detectors import UltralyticsBackend  # noqa: E402

MARKER = MODELS_DIR / "accurate.ok"


def main():
    print(f"Models folder: {MODELS_DIR}")
    s = Settings()
    be = UltralyticsBackend(log=print)
    be.configure(s)
    print("1/3 Object detector + text encoder (YOLOE, Accurate mode)...")
    be.prepare_objects(["ball", "teddy bear", "person"])
    img = np.zeros((480, 640, 3), np.uint8)
    be.detect_objects(img, s.det_imgsz)
    print("2/3 Person / pose model...")
    be.detect_people(img, s.pose_imgsz)
    print("3/3 Prompt-free model for automatic object discovery...")
    be.discover_objects([img], 640)
    MARKER.write_text("ok\n")
    print(f"\nAll models ready (device: {be.device}).")


if __name__ == "__main__":
    main()
