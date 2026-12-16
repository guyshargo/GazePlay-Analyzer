"""Gaze-point object detection must inspect the complete eye-tracking frame."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from gazeplay.config import Settings  # noqa: E402
from gazeplay.gaze_analysis import GazeAnalyzer  # noqa: E402


class CaptureBackend:
    def __init__(self):
        self.image = None

    def detect_objects(self, image, imgsz):
        self.image = image
        return []


def test_gaze_detection_receives_the_full_frame_without_a_crop():
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    backend = CaptureBackend()
    analyzer = GazeAnalyzer(backend, Settings())

    detections, crop = analyzer.detect(frame, (640, 360, None))

    assert backend.image is frame
    assert detections == []
    assert crop is None
