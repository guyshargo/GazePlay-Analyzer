"""Play sections by object (timeline.play_sections): for each play bout with an object, what else the
child looked at and for how many seconds, and how many times the gaze was on / off the object.

    pytest tests/test_play_sections.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import pandas as pd  # noqa: E402

from gazeplay.config import NO_GAZE, NO_INTERACTION, NO_OBJECT, OUTSIDE_VIEW  # noqa: E402
from gazeplay.timeline import COL_GAZE, COL_INTER, COL_T, play_sections  # noqa: E402


def frame(parts):
    """parts: (interaction label, [gaze labels]); one row per gaze label, 0.1 s apart."""
    rows = []
    for inter, gazes in parts:
        for g in gazes:
            rows.append({COL_T: round(0.1 * len(rows), 4), COL_INTER: inter, COL_GAZE: g})
    return pd.DataFrame(rows)


def test_rules():
    df = frame([
        ("ball", ["ball"] * 5 + [NO_OBJECT] * 3 + [NO_GAZE] * 2 + [NO_OBJECT] * 2 + ["ball"] * 4
                 + ["block"] * 3 + [OUTSIDE_VIEW]),
        (NO_INTERACTION, ["block"] * 5),
        ("ball + block", ["block"] * 4 + ["toy car"] * 3 + ["ball"] * 3),
        ("toy car", [NO_GAZE] * 6),
    ])
    out = play_sections(df, 0.1, ["toy car", "ball", "block"])
    assert [o["object"] for o in out] == ["toy car", "ball", "block"]          # the typed order
    car, ball, block = (o["sections"] for o in out)

    s = ball[0]
    assert (s["start_s"], s["end_s"], s["duration_s"]) == (0.0, 2.0, 2.0)
    # "No object" counts (0.3 + 0.2 s, the blink between does not); outside the picture does not
    assert s["looked_at"] == [{"label": NO_OBJECT, "seconds": 0.5}, {"label": "block", "seconds": 0.3}]
    # on (5) - off (3, blink skipped, 2 more off: one stretch) - on (4) - off (block) = 2 in, 2 out
    assert (s["gaze_in"], s["gaze_out"]) == (2, 2)
    assert s["with"] == []

    # two objects in hand: a section of each, looking at either counts as on the played object
    for sec, other in ((ball[1], "block"), (block[0], "ball")):
        assert sec["with"] == [other] and sec["start_s"] == pytest.approx(2.5)
        assert sec["looked_at"] == [{"label": "toy car", "seconds": 0.3}]
        assert (sec["gaze_in"], sec["gaze_out"]) == (2, 1)
    assert len(ball) == 2 and len(block) == 1

    # no gaze data at all: nothing looked at, no looks counted
    assert car[0]["looked_at"] == [] and (car[0]["gaze_in"], car[0]["gaze_out"]) == (0, 0)


def test_durations_follow_the_real_timestamps():
    df = frame([("ball", ["block", "block", "ball"])])
    df[COL_T] = [10.0, 10.1, 10.25]                      # an irregular step
    s = play_sections(df, 0.1)[0]["sections"][0]
    assert s["looked_at"] == [{"label": "block", "seconds": 0.25}] and s["end_s"] == pytest.approx(10.35)


def test_synthetic_session():
    """Script: 0-20 s ball in hand (gaze on the ball, on the background 10-12 s), 20-40 s block (gaze
    on the ball), 40-55 s toy car (gaze on the car)."""
    from test_synthetic import run
    res = run(out=ROOT / "tests" / "out_sections", make_review_video=False)
    by = {o["object"]: o["sections"] for o in res["play_sections"]}
    assert set(by) == {"ball", "block", "toy car"} and all(len(v) == 1 for v in by.values())
    ball, block, car = by["ball"][0], by["block"][0], by["toy car"][0]
    # a frame or two at a handover is normal (the eyes reach the next toy just before the hand)
    def looked(sec):
        return {x["label"]: x["seconds"] for x in sec["looked_at"] if x["seconds"] > 0.25}
    assert set(looked(ball)) == {NO_OBJECT} and 1.5 < looked(ball)[NO_OBJECT] < 2.6
    assert (ball["gaze_in"], ball["gaze_out"]) == (2, 1)                 # ball, background, ball
    assert set(looked(block)) == {"ball"} and looked(block)["ball"] > 0.9 * block["duration_s"]
    assert block["gaze_in"] == 0 and block["gaze_out"] == 1            # never on the block
    # on the car the whole time; the last frame may already be on the next toy
    assert looked(car) == {} and car["gaze_in"] == 1 and car["gaze_out"] <= 1
    import json
    saved = json.loads(Path(res["files"]["json"]).read_text())
    assert saved["play_sections"] == res["play_sections"]
