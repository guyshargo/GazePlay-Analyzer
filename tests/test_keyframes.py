"""Keyframe selection (keyframes.py) and elapsed-time durations (timeline.py).

    pytest tests/test_keyframes.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from gazeplay.config import Settings  # noqa: E402
from gazeplay.keyframes import KeyframeSelector, estimate_shift, make_thumb  # noqa: E402
from gazeplay.timeline import (COL_GAZE, COL_INTER, COL_T, play_bouts, row_durations,  # noqa: E402
                               segments, summary_metrics)

DT = 0.1


def scene(w=1280, h=720, seed=3):
    """A textured, static room-like picture."""
    rng = np.random.default_rng(seed)
    img = np.full((h, w, 3), 190, np.uint8)
    for _ in range(40):
        x, y = int(rng.integers(0, w - 80)), int(rng.integers(0, h - 80))
        col = tuple(int(c) for c in rng.integers(30, 230, 3))
        cv2.rectangle(img, (x, y), (x + int(rng.integers(20, 80)), y + int(rng.integers(20, 80))), col, -1)
    return img


def run_selector(frames, settings=None, roi=None, motion=False):
    """Feed frames at 10 per second; returns the keyframe times and reasons."""
    kf = KeyframeSelector(settings or Settings(), "test")
    out = []
    for k, fr in enumerate(frames):
        t = round(k * DT, 3)
        th = kf.thumb(fr)
        shift = kf.shift(th) if motion else (0.0, 0.0)
        reason = kf.reason(t, th, roi, shift)
        if reason:
            kf.mark(t, th, reason)
            out.append((t, reason))
        else:
            kf.mark_reused()
    return out, kf


def test_static_scene_only_regular_checks():
    img = scene()
    keys, kf = run_selector([img.copy() for _ in range(50)])          # 5 s
    assert [r for _, r in keys] == ["first detection"] + ["regular check"] * 4
    assert [t for t, _ in keys] == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert kf.keyframes == 5 and kf.reused == 45


def test_brief_small_appearance_is_caught_on_both_edges():
    """A 40x40 px toy (0.17 % of a 1280x720 frame) visible for 0.3 s between regular checks."""
    base = scene()
    frames = []
    for k in range(30):
        fr = base.copy()
        if 4 <= k < 7:                                                     # t = 0.4 .. 0.6 s
            cv2.rectangle(fr, (700, 400), (740, 440), (30, 30, 220), -1)
        frames.append(fr)
    keys, _ = run_selector(frames)
    times = dict(keys)
    assert times.get(0.4) == "picture changed", keys                     # appears -> detection at once
    assert times.get(0.7) == "picture changed", keys                     # leaves -> detection at once
    assert not any(0.4 < t < 0.7 for t in times), keys                   # nothing in between


def test_change_outside_the_watched_region_waits_for_the_regular_check():
    base = scene()
    frames = []
    for k in range(10):
        fr = base.copy()
        if k >= 3:
            cv2.rectangle(fr, (50, 50), (250, 250), (0, 0, 0), -1)          # far from the child
        frames.append(fr)
    keys, _ = run_selector(frames, roi=(600, 300, 1000, 700))
    assert [t for t, _ in keys] == [0.0]


def test_head_movement_is_compensated():
    """Eye-tracking camera: the whole picture moves 3 px per time point (a slow head turn)."""
    base = scene(1600, 900)
    frames = []
    for k in range(10):
        m = np.float32([[1, 0, 3 * k], [0, 1, -1 * k]])
        frames.append(cv2.warpAffine(base, m, (1600, 900), borderMode=cv2.BORDER_REFLECT)[90:810, 160:1440])
    keys_comp, _ = run_selector(frames, roi=(300, 150, 900, 600), motion=True)
    keys_raw, _ = run_selector(frames, roi=(300, 150, 900, 600), motion=False)
    assert [t for t, _ in keys_comp] == [0.0], keys_comp                  # outlines can simply move along
    assert len(keys_raw) > 1                                               # without compensation: changes
    dx, dy = estimate_shift(make_thumb(frames[0]), make_thumb(frames[5]))
    assert abs(dx - 15) < 2 and abs(dy + 5) < 2, (dx, dy)


def test_switch_off_detects_at_every_time_point():
    keys, _ = run_selector([scene() for _ in range(12)], Settings(keyframes=False))
    assert len(keys) == 12 and {r for _, r in keys} == {"every time point"}


def test_durations_use_elapsed_time():
    """Rows are not assumed to be one frame (or one sample interval) apart."""
    times = [10.0, 10.1, 10.2, 10.5, 11.5, 11.6]
    assert row_durations(times, 0.1) == [0.1, 0.1, 0.3, 1.0, 0.1, 0.1]
    df = pd.DataFrame({COL_T: times,
                       COL_INTER: ["ball"] * 5 + ["No object in hand"],
                       COL_GAZE: ["ball", "ball", "No object", "ball", "No gaze data", "ball"]})
    b = play_bouts(df, 0.1).iloc[0]
    assert b["Duration (s)"] == 1.6                       # 10.0 -> 11.6, not 5 rows x 0.1 s
    assert b["% Time Looking at It"] == round(100 * 1.2 / 1.5, 1)   # no-gaze second excluded
    m = summary_metrics(df, play_bouts(df, 0.1), 0.1)
    assert m["duration_s"] == 1.7 and m["playing_time_s"] == 1.6
    seg = segments(df[COL_INTER].tolist(), times, 0.1)
    assert seg == [{"start": 10.0, "end": 11.6, "label": "ball"},
                   {"start": 11.6, "end": 11.7, "label": "No object in hand"}]


def test_synthetic_session_same_labels_far_fewer_calls():
    from test_synthetic import run, timeline
    every = run(out=ROOT / "tests" / "out_every", make_review_video=False, keyframes=False)
    keyed = run(out=ROOT / "tests" / "out_keyed", make_review_video=False, keyframes=True)
    a, b = timeline(every), timeline(keyed)
    for col in ("Interacted (unsmoothed)", "Gazed-at (unsmoothed)", "Interacted Object", "Gazed-at Object"):
        assert (a[col] == b[col]).all(), col
    ce, ck = every["detection"]["model_calls"], keyed["detection"]["model_calls"]
    assert ck < 0.4 * ce, (ce, ck)
    assert every["metrics"] == keyed["metrics"]
