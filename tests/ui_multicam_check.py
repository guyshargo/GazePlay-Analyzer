"""Browser check of the second room video, the start popup and date-time analysis IDs
(needs Playwright + Chromium, and a running app with the stand-in detector):

    python tests/make_synthetic.py                                                  # once
    GAZEPLAY_BACKEND=mock GAZEPLAY_DATA_DIR=/tmp/gp_ui python app.py --no-browser    # in another terminal
    GAZEPLAY_DATA_DIR=/tmp/gp_ui python tests/ui_multicam_check.py
"""
import json
import os
import re
import sqlite3
import sys
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from gazeplay.runs import RunStore  # noqa: E402

D = str(ROOT / "synthetic") + "/"
OUT = ROOT / "screenshots"
OUT.mkdir(exist_ok=True)
URL = os.environ.get("GAZEPLAY_URL", "http://127.0.0.1:8765/")
ID_RE = re.compile(r"^\d{8}T\d{6}\.\d{6}Z$")
fails = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


# an analysis from before date-time IDs (12 hex characters), to check that its link still works
store = RunStore(os.environ["GAZEPLAY_DATA_DIR"])
LEGACY = "a1b2c3d4e5f6"
with sqlite3.connect(store.db_path) as db:
    db.execute("INSERT OR IGNORE INTO runs (id, name, created_at, created_year, created_month, status, error, params_json) "
               "VALUES (?, 'Old analysis', '2026-11-01T09:00:00+02:00', 2026, 11, 'failed', 'test', '{}')", (LEGACY,))

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None)
    pg = b.new_page(viewport={"width": 1440, "height": 1000})
    errors, run_bodies = [], []
    pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    pg.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type == "error" and "status of 400" not in m.text else None)
    pg.on("request", lambda r: run_bodies.append(json.loads(r.post_data)) if r.url.endswith("/api/run") else None)
    S = lambda: pg.evaluate("""(() => { const s = VideoSync._state; return {status: s.status, off1: s.rooms.room.offset,
        off2: s.rooms.room2.offset, sync2: s.rooms.room2.sync, a: s.egoStart, b: s.egoEnd, locked: s.locked,
        t: [s.vids.ego.currentTime, s.vids.room.currentTime, s.vids.room2.currentTime]}; })()""")
    shown = lambda v, pt: sum(float(x) * 60 ** i for i, x in enumerate(reversed(
        pg.input_value(f".tl[data-v={v}] input[data-pt={pt}]").split(":"))))
    upload = lambda kind, name: pg.set_input_files(f".drop[data-kind={kind}] input[type=file]", D + name)

    def align(v, offset):
        """Align a room video by eye: show the matching moment in it, then use the current frames."""
        pg.check("#separateChk")
        pg.evaluate(f"(() => {{ const s = VideoSync._state; s.vids['{v}'].currentTime = s.vids.ego.currentTime + {offset}; }})()")
        pg.wait_for_timeout(300)
        pg.click("#matchBtn" + ("2" if v == "room2" else ""))
        pg.wait_for_timeout(300)
    pg.goto(URL + "#/new")
    pg.evaluate("localStorage.clear()")
    pg.reload()

    print("\n1. At least one room video is needed; the second one is optional")
    upload("ego", "tobii_scene.mp4")
    upload("gaze", "gaze_export.tsv")
    pg.wait_for_selector(".drop[data-kind=gaze].ready")
    pg.wait_for_selector(".drop[data-kind=ego].has-video")
    check(pg.is_disabled("#runBtn") and "a room video" in pg.inner_text("#runHint"),
          f"without a room video: Run disabled ('{pg.inner_text('#runHint')}')")
    upload("room2", "room_camera_2.mp4")                         # only the second room slot
    pg.wait_for_selector("#syncBar[data-state=ready]", timeout=40000)
    s = S()
    check(abs(s["off2"] - 4.1) < 0.02 and s["status"] == "ready", f"room video 2 alone is synchronised: {s['off2']:+.3f} s")
    check(pg.locator(".tl.is-disabled").count() == 1 and pg.locator(".tl[data-v=room].is-disabled").count() == 1,
          "POV and room-2 timelines active; the empty room slot stays grey")
    pg.click("#confirmSyncBtn")
    check(pg.is_disabled("#runBtn") and "the objects to track" in pg.inner_text("#runHint"),
          f"objects are required: Run still disabled ('{pg.inner_text('#runHint')}')")
    pg.fill("#objectsInput", "ball, block, toy car"); pg.keyboard.press("Enter")
    check(not pg.is_disabled("#runBtn"), "POV + room video 2 + gaze data + objects: Run enabled")

    print("\n2. Adding a room video asks for a new confirmation, keeping the other offsets")
    pg.click("#editSyncBtn"); pg.wait_for_timeout(200)
    align("room2", 4.15)
    pg.click("#confirmSyncBtn")
    upload("room", "room_occluded.mp4")
    pg.wait_for_selector("#syncBar[data-state=partial], #syncBar[data-state=running]", timeout=10000)
    check(pg.is_disabled("#runBtn") and not S()["locked"], "new room video: confirmation cleared, Run disabled")
    check(abs(S()["off2"] - 4.15) < 1e-9, "room video 2 keeps its hand-set offset (+4.150 s)")
    pg.wait_for_selector("#syncBar[data-state=ready]", timeout=40000)
    pg.wait_for_timeout(500)
    s = S()
    check(abs(s["off1"] - 7.3) < 0.02 and abs(s["off2"] - 4.15) < 1e-9, f"both offsets: {s['off1']:+.3f} / {s['off2']:+.3f} s")
    check(pg.locator(".tl.is-disabled").count() == 0 and pg.locator("#offsetInput, #offsetInput2, .step-btn").count() == 0,
          "three active timelines, no offset section")
    pg.screenshot(path=str(OUT / "m1_three_videos.png"), full_page=True)

    print("\n3. Three linked timelines (each room video by its own offset)")
    pg.locator(".tl[data-v=ego] input[data-pt=start]").fill("00:05.00"); pg.keyboard.press("Enter")
    pg.locator(".tl[data-v=room2] input[data-pt=end]").fill("00:30.15"); pg.keyboard.press("Enter")
    pg.wait_for_timeout(300)
    s = S()
    ok = all(abs(shown(v, "start") - (s["a"] + o)) < 0.011 and abs(shown(v, "end") - (s["b"] + o)) < 0.011
             for v, o in (("ego", 0), ("room", s["off1"]), ("room2", s["off2"])))
    check(ok and abs(s["a"] - 5.0) < 1e-6 and abs(s["b"] - 26.0) < 1e-6,
          f"markers linked: POV {s['a']:.2f}-{s['b']:.2f}, room +{s['off1']:.3f}, room 2 +{s['off2']:.3f}")
    check(abs(s["t"][2] - (s["t"][0] + s["off2"])) < 0.03 and abs(s["t"][1] - (s["t"][0] + s["off1"])) < 0.03,
          f"all three videos show the same moment {s['t']}")
    align("room2", 4.1)
    check(abs(S()["off2"] - 4.1) < 1e-9 and abs(S()["off1"] - s["off1"]) < 1e-9, "room 2 aligned by eye; room 1 offset unchanged")
    pg.check("#separateChk")
    pg.evaluate("(() => { const s = VideoSync._state; s.vids.ego.currentTime = 69.5; s.vids.room2.currentTime = 0; })()")
    pg.wait_for_timeout(300)
    pg.click("#matchBtn2"); pg.wait_for_timeout(300)
    check(abs(S()["off2"] - 4.1) < 1e-9 and pg.locator("#alignHelp .err-inline").is_visible(), "impossible room 2 alignment refused")
    pg.uncheck("#separateChk"); pg.wait_for_timeout(200)
    pg.click("#confirmSyncBtn"); pg.wait_for_timeout(200)
    conf = pg.evaluate("VideoSync.getConfirmed()")
    check(conf["room2"]["offset"] == 4.1 and conf["offset"] == s["off1"] and conf["ego_start"] == 5.0
          and abs(conf["room2"]["room_end"] - 30.1) < 1e-6, f"confirmed: {conf}")

    print("\n4. Start popup")
    pg.click("details.advanced summary"); pg.select_option("#childSel", "smallest")
    pg.fill("#objectsInput", "ball, block, toy car"); pg.keyboard.press("Enter")
    pg.fill("#runName", "Two cameras")
    pg.click("#runBtn")
    pg.wait_for_selector("#startDialog[open]", timeout=20000)
    pg.wait_for_timeout(400)
    body = run_bodies[-1]
    check(body["room"] and body["room2"] and body["sync"] == conf, "request: both room videos and the confirmed sync")
    title, msg = pg.inner_text("#startDialogTitle"), pg.inner_text("#startDialogMsg")
    href = pg.get_attribute("#startDialogFollow", "href")
    rid = href.split("/")[-1]
    check(title == '"Two cameras" has started.' and "background" in msg, f"popup: {title}")
    check(ID_RE.match(rid) is not None and rid in msg, f"date-time analysis ID in the popup and link: {rid}")
    check(pg.locator("#startedNote").count() == 0 and "started" not in pg.inner_text("#setupView .runbar"),
          "no success message at the bottom of the page")
    pg.screenshot(path=str(OUT / "m2_popup.png"))
    pg.keyboard.press("Escape"); pg.wait_for_timeout(300)
    check(not pg.evaluate("document.getElementById('startDialog').open"), "Esc closes the popup")
    time.sleep(1.0)
    st = pg.evaluate(f"fetch('/api/runs/{rid}').then(r => r.json()).then(d => d.status)")
    check(st in ("running", "completed"), f"closing the popup did not stop the analysis ({st})")
    for i in range(2):                                           # fill the slots: the next one is queued
        pg.click("#runBtn"); pg.wait_for_selector("#startDialog[open]", timeout=20000)
        last_title = pg.inner_text("#startDialogTitle")
        pg.click("#startDialogClose"); pg.wait_for_timeout(200)
    check(last_title.endswith("is queued.") or last_title.endswith("has started."), f"later popup: {last_title}")
    pg.click("#runBtn"); pg.wait_for_selector("#startDialog[open]", timeout=20000)
    pg.click("#startDialogFollow")
    pg.wait_for_selector("#runView:not([hidden])")
    check(re.match(r"^#/runs/\d{8}T\d{6}\.\d{6}Z$", pg.evaluate("location.hash")) is not None
          and not pg.evaluate("document.getElementById('startDialog').open"), "Follow opens the analysis page (and closes the popup)")

    print("\n5. Error instead of the success popup")
    pg.goto(URL + "#/new"); pg.wait_for_timeout(300)
    pg.route("**/api/run", lambda r: r.fulfill(status=400, content_type="application/json",
                                                body=json.dumps({"error": "Please add at least one room video first."})))
    pg.click("#runBtn")
    pg.wait_for_selector("#startDialog[open].is-error", timeout=10000)
    pg.wait_for_timeout(300)
    check(pg.inner_text("#startDialogTitle") == "The analysis could not be started"
          and "at least one room video" in pg.inner_text("#startDialogMsg") and not pg.is_visible("#startDialogFollow"),
          "error popup with the server's reason, no Follow button")
    pg.screenshot(path=str(OUT / "m3_error.png"))
    pg.click("#startDialogClose")
    check("at least one room video" in pg.inner_text("#runHint"), "the reason stays next to the Run button")
    pg.unroute("**/api/run")

    print("\n6. Results, library and links (new and old IDs)")
    pg.goto(URL + f"#/runs/{rid}")
    pg.wait_for_selector("#resultsBlock:not([hidden])", timeout=240000)
    check(pg.locator("#origVideos video").count() == 3, "three original videos")
    kinds = pg.evaluate("state.run.data.files.map(f => f.kind)")
    check("room2_video" in kinds and pg.locator(".callout.info").count() == 1, f"room video 2 stored, cameras summary shown {kinds}")
    pg.screenshot(path=str(OUT / "m4_results.png"), full_page=True)
    pg.goto(URL + "#/library"); pg.wait_for_selector(f"#libTable tr[data-id='{rid}']")
    check("room_camera_2.mp4" in pg.inner_text(f"#libTable tr[data-id='{rid}'] .inputs-cell"), "library lists room video 2")
    pg.goto(URL + f"#/runs/{LEGACY}")
    pg.wait_for_function("document.getElementById('runTitle').textContent === 'Old analysis'", timeout=10000)
    check(True, "an analysis with an old-style ID still opens from its link")
    check(not errors, f"no browser errors {errors}")
    b.close()

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
