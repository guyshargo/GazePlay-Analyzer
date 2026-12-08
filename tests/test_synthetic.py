"""End-to-end test on synthetic data with the colour mock detector.

    python tests/test_synthetic.py            (generates data on first run)
    pytest tests/test_synthetic.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from gazeplay.config import Settings  # noqa: E402
from gazeplay.pipeline import run_analysis  # noqa: E402
from make_synthetic import OFFSET, ground_truth, main as make_data  # noqa: E402
from mock_backend import MockBackend  # noqa: E402

DATA = ROOT / "tests" / "synthetic"


def run(objects=("ball", "block", "toy car"), out=None, gaze_file="gaze_export.tsv", backend=None, **kw):
    if not (DATA / "gazedata.gz").exists():
        make_data(DATA)
    s = Settings.create(objects=list(objects), **kw)
    out = Path(out or (ROOT / "tests" / "out"))
    shutil.rmtree(out, ignore_errors=True)          # no files left over from an earlier version
    return run_analysis(str(DATA / "tobii_scene.mp4"), str(DATA / "room_camera.mp4"),
                        str(DATA / gaze_file), out, s,
                        backend=backend or MockBackend())


def timeline(result) -> pd.DataFrame:
    return pd.read_excel(result["files"]["excel"], sheet_name="Timeline", keep_default_na=False)


def accuracy(result, glasses3=False):
    df = timeline(result)
    gt = {round(t, 1): (i, g) for t, i, g in ground_truth(rate=10.0, glasses3=glasses3)}
    n = ok_i = ok_g = 0
    for t, inter, gaze in zip(df["Time (s)"], df["Interacted Object"], df["Gazed-at Object"]):
        t = round(t, 1)
        if t not in gt:
            continue
        # ignore 0.6 s around scripted transitions (smoothing window)
        if any(abs(t - b) < 0.6 for b in (0, 10, 12, 20, 30, 30.6, 40, 55, 61, 62, 64, 66)):
            continue
        n += 1
        ok_i += inter == gt[t][0]
        ok_g += gaze == gt[t][1]
    return ok_i / n, ok_g / n, n


def test_end_to_end():
    res = run()
    assert abs(res["sync"]["offset_s"] - OFFSET) < 0.05
    acc_i, acc_g, n = accuracy(res)
    assert n > 250
    assert acc_i > 0.97, acc_i
    assert acc_g > 0.97, acc_g
    m = res["metrics"]
    # ball 0-20 s looked at (minus 2 s background), block 20-40 not looked at, car 40-55 looked at
    assert 55 < m["looking_at_played_pct"] < 70
    for f in res["files"].values():
        assert f is None or Path(f).exists()
    assert "csv" not in res["files"] and not list(Path(res["files"]["excel"]).parent.glob("*_timeline.csv"))


def test_glasses3_gazedata():
    res = run(out=ROOT / "tests" / "out_g3", gaze_file="gazedata.gz", make_review_video=False)
    assert res["inputs"]["gaze"]["format"].startswith("Tobii Pro Glasses 3")
    acc_i, acc_g, n = accuracy(res, glasses3=True)
    assert acc_i > 0.97 and acc_g > 0.97, (acc_i, acc_g)
    df = timeline(res)
    down = df[(df["Time (s)"] >= 64.6) & (df["Time (s)"] < 65.4)]
    assert (down["Gazed-at Object"] == "Outside camera view").all()
    assert (down["Looking at Played Object"] == "n/a").all()   # unknown, not "No"


def test_selected_segments():
    """Segments from the sync window: offset = room_start - ego_start; only the overlap is analysed."""
    res = run(out=ROOT / "tests" / "out_seg", make_review_video=False, sync_mode="segments",
              ego_start_s=5.0, ego_end_s=50.0, room_start_s=12.3, room_end_s=60.0)
    assert res["sync"]["method"] == "segments" and abs(res["sync"]["offset_s"] - 7.3) < 1e-6
    df = timeline(res)
    assert abs(df["Time (s)"].min() - 5.0) < 1e-6 and df["Time (s)"].max() < 50.0
    assert abs(df["Room Video Time (s)"].iloc[0] - 12.3) < 1e-6
    acc_i, acc_g, n = accuracy(res)
    assert n > 150 and acc_i > 0.97 and acc_g > 0.97, (acc_i, acc_g, n)


def test_auto_discovery():
    res = run(objects=(), out=ROOT / "tests" / "out_auto", make_review_video=False)
    assert set(res["objects"]) == {"ball", "block", "toy car"}, res["objects"]


def test_no_default_toy_list():
    """Without named objects and nothing found automatically, the analysis stops (no default toys)."""
    import pytest

    class NothingFound(MockBackend):
        def discover_objects(self, images, imgsz=640):
            return {"floor": {"frames": len(images), "mean_conf": 0.9, "median_area": 0.6}}

    with pytest.raises(ValueError, match="Name the objects"):
        run(objects=(), out=ROOT / "tests" / "out_none", make_review_video=False, backend=NothingFound())


if __name__ == "__main__":
    r = run()
    a = accuracy(r)
    print("sync:", r["sync"])
    print("metrics:", r["metrics"])
    print(f"interaction accuracy {a[0]:.3f}, gaze accuracy {a[1]:.3f} over {a[2]} samples")
    print("files:", r["files"])
    print("timing:", r["timing"])
    print("warnings:", r["warnings"])
    test_glasses3_gazedata()
    print("Glasses 3 gazedata.gz ok")
    test_selected_segments()
    print("selected segments ok")
    test_auto_discovery()
    print("auto-discovery ok")
