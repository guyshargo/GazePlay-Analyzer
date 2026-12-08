"""Keyframe selection: run the detection models only when something relevant has changed.

Each time point on the `sample_rate` grid (0.1 s by default) is still visited, but each video runs
its detectors only at content-based keyframes (unrelated to video codec I-frames):

  * the watched area changed significantly (around the child in the room video, or around the
    motion-compensated gaze crop in the eye-tracking video),
  * the gaze point left the last searched crop (eye-tracking video, checked by the caller), or
  * `keyframe_max_gap_s` has elapsed since the previous keyframe,

subject to `min_gap_s` (`keyframe_min_gap_room_s`, `keyframe_min_gap_gaze_s`). Between keyframes,
the room video reuses the previous sample, while the eye-tracking video shifts the previous object
outlines for head movement and re-checks the current gaze point without calling the model.
Set `Settings.keyframes = False` to run detection at every time point.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import cv2
import numpy as np

THUMB_W = 192        # width of the small comparison copy (pixels)
MIN_CHANGED_PX = 4   # never trigger on fewer changed pixels than this (noise)
_SENTINEL = -1000.0  # marks pixels shifted in from outside the reference picture
_HANN: dict[tuple, np.ndarray] = {}


@dataclass
class Thumb:
    img: np.ndarray   # float32 grayscale, lightly blurred
    scale: float      # thumbnail pixels per frame pixel


def make_thumb(frame: np.ndarray) -> Thumb:
    h, w = frame.shape[:2]
    tw = min(THUMB_W, w)
    th = max(2, int(round(h * tw / w)))
    small = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    grey = cv2.GaussianBlur(grey, (3, 3), 0)
    return Thumb(grey.astype(np.float32), tw / w)


def _hann(shape) -> np.ndarray:
    if shape not in _HANN:
        _HANN[shape] = cv2.createHanningWindow((shape[1], shape[0]), cv2.CV_32F)
    return _HANN[shape]


def estimate_shift(ref: Thumb, cur: Thumb, min_response: float = 0.08) -> tuple[float, float]:
    """How far the whole picture moved from `ref` to `cur` (frame pixels), e.g. by a head turn.
    (0, 0) when the estimate is unreliable; the change test then decides on its own."""
    if ref.img.shape != cur.img.shape:
        return 0.0, 0.0
    # copies: some OpenCV versions apply the window to the input arrays in place
    (dx, dy), response = cv2.phaseCorrelate(ref.img.copy(), cur.img.copy(), _hann(ref.img.shape))
    if not (np.isfinite(dx) and np.isfinite(dy)) or response < min_response:
        return 0.0, 0.0
    return float(dx / cur.scale), float(dy / cur.scale)


def changed_pixels(ref: Thumb, cur: Thumb, roi=None, shift=(0.0, 0.0),
                   pixel_threshold: float = 20.0) -> tuple[int, int]:
    """(changed, compared) pixel counts inside `roi` (x1, y1, x2, y2 in current-frame pixels; None =
    whole frame), after moving the reference picture by `shift`. Pixels for which the moved reference
    has no data are not compared; if most of the region has no data, every pixel counts as changed."""
    if ref.img.shape != cur.img.shape:
        n = cur.img.size
        return n, n
    h, w = cur.img.shape
    sx, sy = shift[0] * cur.scale, shift[1] * cur.scale
    if abs(sx) > 0.05 or abs(sy) > 0.05:
        m = np.float32([[1, 0, sx], [0, 1, sy]])
        ref_img = cv2.warpAffine(ref.img, m, (w, h), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=_SENTINEL)
    else:
        ref_img = ref.img
    if roi is None:
        x1, y1, x2, y2 = 0, 0, w, h
    else:
        x1 = int(np.clip(np.floor(roi[0] * cur.scale), 0, w))
        y1 = int(np.clip(np.floor(roi[1] * cur.scale), 0, h))
        x2 = int(np.clip(np.ceil(roi[2] * cur.scale), 0, w))
        y2 = int(np.clip(np.ceil(roi[3] * cur.scale), 0, h))
    area = max(0, x2 - x1) * max(0, y2 - y1)
    if area == 0:
        return 1, 1
    r = ref_img[y1:y2, x1:x2]
    c = cur.img[y1:y2, x1:x2]
    valid = r > _SENTINEL / 2
    n_valid = int(valid.sum())
    if n_valid < 0.5 * area:
        return area, area
    changed = int(((np.abs(c - r) > pixel_threshold) & valid).sum())
    return changed, n_valid


class KeyframeSelector:
    """Decides, per time point, whether one video needs a new detection or can reuse the last one."""

    def __init__(self, settings, name: str, min_gap_s: float = 0.0):
        self.name = name
        self.enabled = bool(getattr(settings, "keyframes", True))
        self.min_gap_s = float(min_gap_s)
        self.max_gap_s = float(getattr(settings, "keyframe_max_gap_s", 1.0))
        self.pixel_threshold = float(getattr(settings, "keyframe_pixel_threshold", 20.0))
        self.min_change = float(getattr(settings, "keyframe_min_change", 0.001))
        self.ref: Thumb | None = None
        self.t_ref: float | None = None
        self.keyframes = 0
        self.reused = 0
        self.reasons: Counter = Counter()

    def thumb(self, frame) -> Thumb | None:
        return make_thumb(frame) if self.enabled else None

    def shift(self, thumb: Thumb | None) -> tuple[float, float]:
        if not self.enabled or self.ref is None or thumb is None:
            return 0.0, 0.0
        return estimate_shift(self.ref, thumb)

    def is_changed(self, thumb: Thumb, roi=None, shift=(0.0, 0.0)) -> bool:
        changed, _ = changed_pixels(self.ref, thumb, roi, shift, self.pixel_threshold)
        return changed >= max(MIN_CHANGED_PX, self.min_change * thumb.img.size)

    def too_soon(self, t: float) -> bool:
        """Less than the minimum gap since this video's last detection."""
        return self.enabled and self.t_ref is not None and t - self.t_ref < self.min_gap_s - 1e-6

    def reason(self, t: float, thumb: Thumb | None, roi=None, shift=(0.0, 0.0)) -> str | None:
        """Why a detection is needed at `t`, or None when the last one can be reused."""
        if not self.enabled:
            return "every time point"
        if self.ref is None or thumb is None:
            return "first detection"
        if self.too_soon(t):
            return None
        if t - self.t_ref >= self.max_gap_s - 1e-6:
            return "regular check"
        if self.is_changed(thumb, roi, shift):
            return "picture changed"
        return None

    def mark(self, t: float, thumb: Thumb | None, reason: str):
        """A detection was run at `t`: it becomes the reference for the next decisions."""
        self.ref, self.t_ref = thumb, t
        self.keyframes += 1
        self.reasons[reason] += 1

    def mark_reused(self):
        self.reused += 1

    def describe(self) -> dict:
        total = self.keyframes + self.reused
        return {"keyframes": self.keyframes, "reused": self.reused, "time_points_with_frame": total,
                "keyframe_pct": round(100.0 * self.keyframes / total, 1) if total else None,
                "reasons": dict(self.reasons)}