"""A second room camera: the fusion rules (multiview.fuse), and an end-to-end analysis of a synthetic
two-camera session in which each camera misses things the other one sees.

    pytest tests/test_multicam.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from gazeplay.config import CHILD_NOT_VISIBLE, HANDS_NOT_VISIBLE, NO_INTERACTION, Settings  # noqa: E402
from gazeplay.multiview import OFF_TIME, View, fuse  # noqa: E402
from gazeplay.pipeline import run_analysis  # noqa: E402
from gazeplay.room_analysis import RoomSample  # noqa: E402
from make_synthetic import (OFFSET, OFFSET2, ROOM1_HIDDEN, ROOM1_MISSED, ROOM2_HIDDEN,  # noqa: E402
                            ROOM2_MISSED, ground_truth_multicam, make_multicam)
from make_synthetic import main as make_data  # noqa: E402
from mock_backend import MockBackend  # noqa: E402

DATA = ROOT / "tests" / "synthetic"


# ---------------------------------------------------------------------------- fusion rules
def views(fps=(25.0, 30.0), offsets=(7.3, 4.1)):
    return [View("room", "Room video", "a.mp4", SimpleNamespace(fps=fps[0]), offsets[0]),
            View("room2", "Room video 2", "b.mp4", SimpleNamespace(fps=fps[1]), offsets[1])]


def obs(v: View, t: float, label=NO_INTERACTION, contacts=(), frame=True, dt_frame=0.0, conf=0.6):
    """What camera v saw at eye-tracking time t (its frame time = t + offset, unless shifted)."""
    tr = t + v.offset_s
    if not frame:
        return RoomSample(tr, CHILD_NOT_VISIBLE, detected=False, has_frame=False)
    contacts = [(lab, d, sc) for lab, d, sc in contacts]
    if contacts:
        label = " + ".join(sorted(c[0] for c in contacts))
    return RoomSample(tr, label, objects_in_hand=tuple(sorted(c[0] for c in contacts)), confidence=conf,
                      contacts=contacts, t_frame=tr + dt_frame, t_detected=tr + dt_frame)


def fused(a, b, t=10.0, vs=None):
    vs = vs or views()
    vs[0].samples, vs[1].samples = [a(vs[0], t)], [b(vs[1], t)]
    return fuse(vs, 0, t)


def test_same_object_in_both_views_is_one_confirmed_finding():
    f = fused(lambda v, t: obs(v, t, contacts=[("ball", 0.10, 0.7)]),
              lambda v, t: obs(v, t, contacts=[("ball", 0.05, 0.6)]))
    assert f.sample.label == "ball" and f.sample.objects_in_hand == ("ball",)
    assert f.confirmed == {"ball"} and f.seen_in == "both cameras" and f.category == "agree"
    assert f.sample.confidence == pytest.approx(1 - 0.3 * 0.4)        # agreement raises the confidence
    assert f.sample.contacts[0][1] == pytest.approx(0.05)              # nearest hand of the two views


def test_hidden_hands_in_one_view_are_recovered_from_the_other():
    f = fused(lambda v, t: obs(v, t, label=HANDS_NOT_VISIBLE),
              lambda v, t: obs(v, t, contacts=[("block", 0.1, 0.8)]))
    assert f.sample.label == "block" and f.seen_in == "room video 2" and f.category == "only room2"
    assert f.labels == {"room": HANDS_NOT_VISIBLE, "room2": "block"}


def test_a_missing_detection_is_not_a_contradiction():
    f = fused(lambda v, t: obs(v, t, contacts=[("ball", 0.1, 0.8)]),
              lambda v, t: obs(v, t, label=NO_INTERACTION))              # hands visible, nothing found
    assert f.sample.label == "ball" and f.seen_in == "room video" and f.category == "differ"


def test_different_objects_are_not_merged():
    f = fused(lambda v, t: obs(v, t, contacts=[("ball", 0.1, 0.8)]),
              lambda v, t: obs(v, t, contacts=[("block", 0.1, 0.8)]))
    assert f.sample.label == "ball + block" and f.confirmed == set()
    assert f.seen_in == "ball: room video; block: room video 2"


def test_confirmed_objects_rank_first():
    f = fused(lambda v, t: obs(v, t, contacts=[("car", 0.01, 0.9), ("ball", 0.2, 0.5)]),
              lambda v, t: obs(v, t, contacts=[("ball", 0.25, 0.5), ("block", 0.02, 0.9)]))
    # ball: confirmed by both views (first); then the nearest single-view contact (car 0.01 < block 0.02)
    assert f.sample.objects_in_hand == ("ball", "car") and f.confirmed == {"ball"}
    assert f.seen_in == "ball: both cameras; car: room video"


def test_views_without_a_frame_or_with_a_frame_far_in_time_give_no_evidence():
    f = fused(lambda v, t: obs(v, t, frame=False), lambda v, t: obs(v, t, label=NO_INTERACTION))
    assert f.sample.label == NO_INTERACTION and f.seen_in == "room video 2" and f.labels["room"] == "No video frame"
    # room 2 runs at 30 fps: its frame may be up to half a frame (16.7 ms) from the moment, not more
    ok = fused(lambda v, t: obs(v, t, frame=False), lambda v, t: obs(v, t, contacts=[("ball", .1, .8)], dt_frame=0.015))
    far = fused(lambda v, t: obs(v, t, frame=False), lambda v, t: obs(v, t, contacts=[("ball", .1, .8)], dt_frame=0.05))
    assert ok.sample.label == "ball"
    assert far.states["room2"] == OFF_TIME and far.sample.label == CHILD_NOT_VISIBLE and far.seen_in == "-"


def test_the_clearest_view_decides_without_contact():
    f = fused(lambda v, t: obs(v, t, label=CHILD_NOT_VISIBLE), lambda v, t: obs(v, t, label=HANDS_NOT_VISIBLE))
    assert f.sample.label == HANDS_NOT_VISIBLE and f.seen_in == "room video 2" and f.category == "none"
    f = fused(lambda v, t: obs(v, t, label=HANDS_NOT_VISIBLE), lambda v, t: obs(v, t, label=NO_INTERACTION))
    assert f.sample.label == NO_INTERACTION


# ---------------------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def data():
    if not (DATA / "gazedata.gz").exists():
        make_data(DATA)
    if not (DATA / "room_camera_2.mp4").exists() or not (DATA / "room_occluded.mp4").exists():
        make_multicam(DATA)
    return DATA


def analyse(data, out, room2=True, review=False, **kw):
    out = ROOT / "tests" / out
    shutil.rmtree(out, ignore_errors=True)
    s = Settings.create(objects=["ball", "block", "toy car"], child_selection="smallest",
                        make_review_video=review, **kw)
    return run_analysis(str(data / "tobii_scene.mp4"), str(data / "room_occluded.mp4"),
                        str(data / "gaze_export.tsv"), out, s, backend=MockBackend(),
                        room2_video=str(data / "room_camera_2.mp4") if room2 else None)


EDGES = (0, 20, 40, 55, ROOM1_HIDDEN, ROOM1_MISSED, ROOM2_HIDDEN, ROOM2_MISSED)


def near_edge(t, margin=0.7):
    pts = []
    for e in EDGES:
        pts += list(e) if isinstance(e, tuple) else [e]
    return any(abs(t - p) < margin for p in pts)


def interaction_accuracy(df):
    gt = {round(t, 1): (h, who) for t, h, who in ground_truth_multicam(10.0)}
    rows = [(r["Interacted Object"], gt[round(r["Time (s)"], 1)][0]) for _, r in df.iterrows()
            if round(r["Time (s)"], 1) in gt and not near_edge(r["Time (s)"])]
    return sum(a == b for a, b in rows) / len(rows), len(rows)


@pytest.fixture(scope="module")
def both(data):
    return analyse(data, "out_multicam", review=True)


@pytest.fixture(scope="module")
def one(data):
    return analyse(data, "out_multicam_one", room2=False)


def timeline(res):
    return res["timeline"].copy()       # one row per time point, in memory only


def test_second_camera_recovers_what_the_first_misses(both, one):
    acc_one, _ = interaction_accuracy(timeline(one))
    acc_both, n = interaction_accuracy(timeline(both))
    assert n > 500
    assert acc_one < 0.9, acc_one              # 10 s of the session are hidden from room camera 1
    assert acc_both > 0.97, acc_both


def test_audio_sync_of_each_room_video(both):
    assert abs(both["sync"]["offset_s"] - OFFSET) < 0.05
    v2 = both["views"][1]
    assert v2["key"] == "room2" and v2["sync"]["method"] == "audio" and abs(v2["offset_s"] - OFFSET2) < 0.05


def test_timeline_keeps_each_camera_and_its_timestamps(both):
    df = timeline(both)
    cols = list(df.columns)
    assert cols[:6] == ["Timestamp", "Interacted Object", "Gazed-at Object", "Looking at Played Object",
                        "Time (s)", "Room Video Time (s)"]
    assert cols[6] == "Room Video 2 Time (s)"
    i = cols.index("Interacted (unsmoothed)")
    assert cols[i + 1:i + 4] == ["Interacted (room video)", "Interacted (room video 2)", "Interaction Seen In"]
    off2 = both["views"][1]["offset_s"]
    assert np.allclose(df["Room Video 2 Time (s)"] - df["Time (s)"], off2, atol=1e-3)   # by timestamp
    gt = {round(t, 1): who for t, _, who in ground_truth_multicam(10.0)}

    def seen(lo, hi):
        part = df[(df["Time (s)"] >= lo + 0.7) & (df["Time (s)"] < hi - 0.7)]
        return part["Interaction Seen In"].value_counts().idxmax(), part

    who, part = seen(*ROOM1_HIDDEN)
    assert who == "room video 2" and (part["Interacted (room video)"] == HANDS_NOT_VISIBLE).all()
    assert (part["Interacted Object"] == "block").all()
    who, part = seen(*ROOM2_HIDDEN)
    assert who == "room video" and (part["Interacted Object"] == "toy car").all()
    who, part = seen(*ROOM2_MISSED)                        # ball missed by camera 2: not a contradiction
    assert who == "room video" and (part["Interacted (room video 2)"] == NO_INTERACTION).all()
    assert (part["Interacted Object"] == "ball").all()
    who, part = seen(12.0, 18.0)
    assert who == "both cameras" and (part["Interacted Object"] == "ball").all()
    assert gt[15.0] == "both cameras"


def test_room_detections_sheet_has_source_and_timestamps(both):
    det = pd.read_excel(both["files"]["excel"], sheet_name="Room Detections", keep_default_na=False)
    assert list(det.columns) == ["Camera", "Timestamp", "Time (s)", "Video Time (s)", "Child", "Hands",
                                 "Objects Detected", "Object(s) in Hand"]
    assert set(det["Camera"]) == {"Room video", "Room video 2"}
    for cam, view in zip(("Room video", "Room video 2"), both["views"]):
        part = det[det["Camera"] == cam]
        assert len(part) == view["keyframes"]
        # each detection's own video timestamp = its time on the shared clock + that video's offset,
        # to within half a frame of that video (25 and 30 fps)
        assert np.allclose(part["Video Time (s)"] - part["Time (s)"], view["offset_s"], atol=1e-3)
    assert det["Time (s)"].is_monotonic_increasing


def test_report_sheets_and_summary(both):
    xl = pd.ExcelFile(both["files"]["excel"])
    assert xl.sheet_names == ["Play Bouts", "Per Object", "Room Detections"]
    per = xl.parse("Per Object")
    assert "Detected in Room Video 2 (% samples)" in per.columns and "Play Time Seen by Both Cameras (s)" in per.columns
    ball = per[per["Object"] == "ball"].iloc[0]
    assert 0 < ball["Play Time Seen by Both Cameras (s)"] < ball["Play Time (s)"]
    bouts = xl.parse("Play Bouts")
    assert {"Seen by Both Cameras (%)", "Room Video Only (%)", "Room Video 2 Only (%)"} <= set(bouts.columns)
    details = both["details"]                      # what the Summary sheet used to hold
    assert "Room cameras" in details
    text = " ".join(f"{k} {v}" for rows in details.values() for k, v in rows)
    for s in ("Room video 2: offset used", "room_camera_2.mp4", "Room video 2"):
        assert s in text, s
    agree = both["view_agreement"]
    # 55 s of play; 10 s of it hidden from each camera in turn: ~35/55 seen by both, ~10/55 by each alone
    assert 58 < agree["play_both_pct"] < 68, agree
    assert 14 < agree["play_only_room_pct"] < 22 and 14 < agree["play_only_room2_pct"] < 22, agree
    assert both["detection"]["room2"]["object_calls"] > 0
    assert both["detection"]["model_calls"] > both["detection"]["room"]["pose_calls"] + both["detection"]["room2"]["pose_calls"]


def test_review_video_has_a_panel_per_camera(both):
    import cv2
    cap = cv2.VideoCapture(both["files"]["video"])
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cap.release()
    assert w == 640 + 640 + 640                            # room 1 | room 2 | eye-tracking, 360 px high


def test_confirmed_segments_with_two_rooms(data):
    """The app's confirmed sync: each room video on the eye-tracking clock by its own offset."""
    res = analyse(data, "out_multicam_seg", sync_mode="segments", ego_start_s=5.0, ego_end_s=50.0,
                  sync_offset_s=7.3, room_start_s=12.3, room_end_s=57.3, room2_offset_s=4.1,
                  room2_audio_offset_s=4.11, room2_audio_confidence="high")
    df = timeline(res)
    assert abs(df["Time (s)"].min() - 5.0) < 1e-6 and df["Time (s)"].max() < 50.0
    assert np.allclose(df["Room Video 2 Time (s)"] - df["Time (s)"], 4.1, atol=1e-6)
    assert res["views"][1]["sync"]["method"] == "segments" and "adjusted by hand by -0.010 s" in res["views"][1]["sync"]["message"]
    assert not any("covers" in w for w in res["warnings"])


def test_partial_coverage_is_reported_not_contradicted(data):
    """A second camera that stops early: the rest of the session uses the first camera alone."""
    res = analyse(data, "out_multicam_part", sync_mode="manual", manual_offset_s=7.3, room2_offset_s=40.0)
    df = timeline(res)
    late = df[df["Time (s)"] > 37]                         # room video 2 (76 s long) has ended
    assert (late["Interacted (room video 2)"] == "No video frame").all()
    assert any("covers" in w for w in res["warnings"])
