"""Durations are measured from timestamps (timeline.py).

    pytest tests/test_timeline.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from gazeplay.timeline import (COL_GAZE, COL_INTER, COL_T, play_bouts, row_durations,  # noqa: E402
                               segments, summary_metrics)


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
