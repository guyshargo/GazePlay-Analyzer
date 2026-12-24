"""Browser check of the synchronisation workflow (needs: pip install playwright && playwright install chromium).

    python tests/make_synthetic.py                      # once, creates tests/synthetic/
    GAZEPLAY_BACKEND=mock python app.py --no-browser    # in another terminal
    python tests/ui_sync_check.py
"""
import json
import os
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
D = str(ROOT / "synthetic") + "/"
OUT = str(ROOT / "screenshots") + "/"
os.makedirs(OUT, exist_ok=True)
TRUE_OFFSET = 7.3
fails = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


def parse_tc(s):
    parts = [float(p) for p in s.split(":")]
    t = 0.0
    for p in parts:
        t = t * 60 + p
    return t


with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None,
                          args=["--autoplay-policy=no-user-gesture-required"])
    pg = b.new_page(viewport={"width": 1440, "height": 1000}, accept_downloads=True)
    errors, sync_starts, run_bodies = [], [], []
    pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    pg.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type == "error" else None)
    pg.on("request", lambda r: sync_starts.append(r.url) if r.url.endswith("/api/sync/start") else
          (run_bodies.append(r.post_data) if r.url.endswith("/api/run") else None))
    # hold the first status answers at "running" so the loading state can be seen and photographed
    held = {"n": 0}

    def hold(route):
        if held["n"] < 4:
            held["n"] += 1
            route.fulfill(status=200, content_type="application/json",
                          body=json.dumps({"state": "running", "step": "Reading the sound tracks of both videos...", "progress": 0.45}))
        else:
            route.continue_()
    pg.route("**/api/sync/status*", hold)

    S = lambda: pg.evaluate("""(() => { const s = VideoSync._state; return {status: s.status, offset: s.rooms.room.offset,
        egoStart: s.egoStart, egoEnd: s.egoEnd, locked: s.locked, separate: s.separate, confirmed: s.confirmed,
        egoT: s.vids.ego.currentTime, roomT: s.vids.room.currentTime, audio: s.rooms.room.audio}; })()""")
    shown = lambda v, pt: parse_tc(pg.input_value(f".tl[data-v={v}] input[data-pt={pt}]"))
    mark_time = lambda v, cls: pg.evaluate(f"""(() => {{ const s = VideoSync._state;
        return parseFloat(document.querySelector('.tl[data-v={v}] .tl-mark.{cls}').style.left) / 100 * s.dur['{v}']; }})()""")

    def invariant(label):
        s = S()
        rs, re_ = shown("room", "start"), shown("room", "end")
        es, ee = shown("ego", "start"), shown("ego", "end")
        ok = (abs(rs - (es + s["offset"])) < 0.011 and abs(re_ - (ee + s["offset"])) < 0.011 and
              abs(mark_time("room", "s") - (s["egoStart"] + s["offset"])) < 0.01 and
              abs(mark_time("ego", "s") - s["egoStart"]) < 0.01 and
              abs(mark_time("room", "e") - (s["egoEnd"] + s["offset"])) < 0.01)
        check(ok, f"{label}: room markers = POV markers + offset (POV {es:.2f}-{ee:.2f}, room {rs:.2f}-{re_:.2f}, offset {s['offset']:+.3f})")
        return s

    def drag(v, cls, frac):
        h = pg.locator(f".tl[data-v={v}] .tl-mark.{cls}").bounding_box()
        tr = pg.locator(f".tl[data-v={v}] .tl-track").bounding_box()
        pg.mouse.move(h["x"] + h["width"] / 2, h["y"] + h["height"] / 2)
        pg.mouse.down()
        pg.mouse.move(tr["x"] + tr["width"] * frac, h["y"] + h["height"] / 2, steps=6)
        pg.mouse.up()
        pg.wait_for_timeout(350)

    pg.goto(os.environ.get("GAZEPLAY_URL", "http://127.0.0.1:8765/"))
    pg.evaluate("localStorage.clear()")
    pg.reload()
    print("\n1. Layout and defaults")
    check(pg.locator(".vgrid .vcol").count() == 3, "three video boxes: POV, room video, room video 2 (optional)")
    bx = [pg.locator(f".drop[data-kind={k}]").bounding_box() for k in ("ego", "room", "room2")]
    check(len({round(b["y"]) for b in bx}) == 1 and bx[0]["x"] < bx[1]["x"] < bx[2]["x"]
          and len({(round(b["width"]), round(b["height"])) for b in bx}) == 1,
          f"the three boxes sit in one row, room video 2 right after the room video, all the same size {bx}")
    check(pg.locator(".tl.is-disabled").count() == 3, "all timelines start as grey placeholders")
    check(pg.locator("#sbStatus .sb-ico").count() == 0 and "Add the POV video" in pg.inner_text("#sbStatus"),
          "waiting message without the '1' circle")
    check(pg.locator("#setupView .card:has(#objectsInput) .optional").count() == 0, "Objects is not marked optional")
    check(pg.locator(".gdrop").count() == 1 and pg.locator(".gdrop").bounding_box()["y"] > pg.locator(".vgrid").bounding_box()["y"] + 200,
          "gaze data box sits below the video section")
    check(not pg.is_checked("#includePeople"), "'Count people as gaze targets' unchecked by default")
    check(pg.input_value("#childSel") == "only", "child default = 'There is only one person'")
    check(pg.locator("#setupView >> text=Output").count() == 0 and pg.locator("#optReviewVideo").count() == 0, "Output section removed")
    check(pg.locator("#presetGroup").count() == 0 and pg.locator("text=Analysis quality").count() == 0,
          "quality selector removed (the analysis always runs in Accurate mode)")
    pg.screenshot(path=OUT + "v0_empty.png", full_page=True)

    print("\n2. Upload -> automatic audio sync in the background")
    pg.set_input_files('.drop[data-kind=ego] input[type=file]', D + "tobii_scene.mp4")
    pg.wait_for_selector(".drop[data-kind=ego].has-video")
    check(pg.locator(".tl.is-disabled").count() == 3 and len(sync_starts) == 0, "after one video: timelines still grey, no sync yet")
    pg.set_input_files('.drop[data-kind=room] input[type=file]', D + "room_camera.mp4")
    pg.wait_for_selector("#syncBar[data-state=running]", timeout=10000)
    check(pg.locator("#syncBar .spin.big").is_visible() and pg.locator(".tl-ph.busy").count() == 2,
          "loading indicator visible while synchronising (spinner + timelines)")
    check(pg.is_disabled("#confirmSyncBtn") and pg.is_disabled("#separateChk"), "controls disabled while synchronising")
    pg.screenshot(path=OUT + "v1_syncing.png", full_page=True)
    pg.wait_for_selector("#syncBar[data-state=ready]", timeout=20000)
    pg.wait_for_timeout(800)
    s = S()
    check(len(sync_starts) == 1, f"audio sync started exactly once (calls: {len(sync_starts)})")
    check(abs(s["audio"]["offset"] - TRUE_OFFSET) < 0.02 and abs(s["offset"] - s["audio"]["offset"]) < 1e-9,
          f"audio sync result applied: {s['offset']:+.3f} s (true {TRUE_OFFSET:+.3f})")
    check(pg.locator(".tl.is-disabled").count() == 1 and pg.locator(".tl[data-v=room2].is-disabled").count() == 1,
          "timelines enabled and coloured after sync (only the empty, optional room video 2 stays grey)")
    check(abs(s["roomT"] - (s["egoT"] + s["offset"])) < 0.02, f"videos show the same moment (POV {s['egoT']:.3f}, room {s['roomT']:.3f})")
    invariant("initial")
    pg.screenshot(path=OUT + "v2_ready.png", full_page=True)

    print("\n3. Linked markers")
    drag("ego", "s", 0.20)
    s = invariant("drag POV start")
    check(abs(s["roomT"] - (s["egoT"] + s["offset"])) < 0.02 and abs(s["egoT"] - s["egoStart"]) < 0.02,
          "dragging a marker shows that moment in both videos")
    drag("room", "e", 0.70)
    invariant("drag room end")
    inp = pg.locator(".tl[data-v=room] input[data-pt=start]")
    inp.fill("00:20.00"); inp.press("Enter"); pg.wait_for_timeout(300)
    s = invariant("type room start 00:20.00")
    check(abs(s["egoStart"] - (20.0 - s["offset"])) < 0.0015, f"typed room start kept exactly (POV start {s['egoStart']:.3f} = 20.000 - offset)")
    pg.locator(".tl[data-v=ego] .tl-mark.e").focus(); pg.keyboard.press("ArrowLeft"); pg.wait_for_timeout(200)
    invariant("keyboard: POV end one frame back")

    print("\n4. No offset section and no step circle")
    check(pg.locator("#offsetInput, #offsetInput2, .step-btn, #returnAudioBtn, #offsetTitle").count() == 0
          and pg.locator("#syncBar >> text=Synchronisation offset").count() == 0, "the Synchronisation offset section is gone")
    check(pg.locator(".vgrid > #transportBar .tp").count() == 5 and pg.locator("#syncBar .tp").count() == 0,
          "playback controls sit with the videos, not in the settings box")

    print("\n5. Move the video segments separately")
    pg.check("#separateChk")
    ego_before = (shown("ego", "start"), shown("ego", "end"))
    room_before = (shown("room", "start"), shown("room", "end"))
    duration = pg.evaluate("VideoSync._state.dur.room")
    drag("room", "s", min(0.85, (room_before[0] + 2.0) / duration))
    ego_after = (shown("ego", "start"), shown("ego", "end"))
    room_after = (shown("room", "start"), shown("room", "end"))
    shift_start = room_after[0] - room_before[0]
    shift_end = room_after[1] - room_before[1]
    check(max(abs(a - b) for a, b in zip(ego_after, ego_before)) < 0.01
          and shift_start > 1.0 and abs(shift_start - shift_end) < 0.02,
          "dragging a room marker shifts only that video segment; the POV markers stay put")
    check(pg.locator("#matchBtn, #matchBtn2, #alignHelp").count() == 0,
          "no extra frame-matching buttons or help boxes appear")
    pg.uncheck("#separateChk")
    check(len(sync_starts) == 1, "manual marker movement did not restart the audio sync")

    print("\n6. Confirm / Edit")
    expect = S()
    pg.set_input_files('.drop[data-kind=gaze] input[type=file]', D + "gaze_export.tsv")
    pg.wait_for_selector(".drop[data-kind=gaze].ready")
    pg.fill("#objectsInput", "ball, block, toy car"); pg.keyboard.press("Enter")
    check(pg.is_disabled("#runBtn"), f"Run disabled until the sync is confirmed ('{pg.inner_text('#runHint')}')")
    pg.click("#confirmSyncBtn"); pg.wait_for_timeout(300)
    s = S()
    check(s["locked"] and pg.is_visible("#editSyncBtn") and not pg.is_visible("#confirmSyncBtn"), "Confirm replaced by Edit")
    check(s["confirmed"]["offset"] == round(expect["offset"], 3) and abs(s["confirmed"]["ego_start"] - expect["egoStart"]) < 0.0011,
          "confirmed values stored")
    check(pg.is_disabled("#separateChk") and pg.locator(".tl.is-locked").count() == 2, "controls locked after confirming")
    before = (s["egoStart"], s["egoEnd"], s["offset"])
    drag("ego", "s", 0.05)
    s = S()
    check((s["egoStart"], s["egoEnd"], s["offset"]) == before, "markers cannot be moved while confirmed")
    check(not pg.is_disabled("#runBtn"), "Run enabled once confirmed")
    pg.screenshot(path=OUT + "v3_confirmed.png", full_page=True)
    pg.click("#editSyncBtn"); pg.wait_for_timeout(200)
    check(not S()["locked"] and pg.is_disabled("#runBtn") and not pg.is_disabled("#separateChk"), "Edit unlocks; Run waits for a new confirmation")
    drag("ego", "s", 0.40)
    pg.click("#cancelEditBtn"); pg.wait_for_timeout(200)
    s = S()
    check(s["locked"] and (s["egoStart"], s["egoEnd"], s["offset"]) == before, "Cancel changes restores the confirmed settings")
    pg.click("#editSyncBtn"); pg.wait_for_timeout(200)
    drag("room", "s", 0.30)
    pg.click("#confirmSyncBtn"); pg.wait_for_timeout(300)
    final = S()["confirmed"]
    print("   confirmed:", final)
    check(len(sync_starts) == 1, "audio sync never re-ran during manual work")

    print("\n7. The analysis uses exactly the confirmed settings")
    while pg.locator(".chip button").count():
        pg.locator(".chip button").first.click()
    check(pg.is_disabled("#runBtn") and "objects" in pg.inner_text("#runHint"),
          f"no objects: Run disabled ('{pg.inner_text('#runHint')}')")
    pg.fill("#objectsInput", "ball")
    check(not pg.is_disabled("#runBtn"), "a name being typed counts (it is added when the analysis starts)")
    pg.fill("#objectsInput", "")
    pg.fill("#objectsInput", "ball, block, toy car"); pg.keyboard.press("Enter")
    pg.click("#runBtn")
    pg.wait_for_selector("#startDialog[open]", timeout=30000)
    check(not pg.is_disabled("#runBtn"), "Run is available again right away (the analysis runs in the background)")
    check(pg.locator("#startedNote").count() == 0, "no started message at the bottom of the page (it is in the popup)")
    pg.click("#startDialogFollow")
    pg.wait_for_selector("#resultsBlock:not([hidden])", timeout=240000)
    sent = json.loads(run_bodies[-1])["sync"]
    check(sent == final, "request carried the confirmed settings unchanged")
    used = pg.evaluate("state.result.sync_used")
    check(abs(used["offset"] - final["offset"]) < 1e-9 and abs(used["ego_start"] - final["ego_start"]) < 1e-9
          and abs(used["ego_end"] - final["ego_end"]) < 1e-9, f"server used them: {used}")
    res = pg.evaluate("({sync: state.result.sync, t0: state.result.t_start, t1: state.result.t_end, dt: state.result.dt})")
    check(abs(res["sync"]["offset_s"] - final["offset"]) < 1e-6 and res["sync"]["method"] == "segments",
          f"room time = POV time + {final['offset']} (analysis used {res['sync']['offset_s']})")
    check(res["t0"] >= final["ego_start"] - 1e-6 and res["t1"] <= final["ego_end"] + res["dt"] + 1e-6,
          f"time points only inside the confirmed part ({res['t0']:.2f}-{res['t1']:.2f})")
    print("   results tile:", pg.inner_text(".stat:nth-child(4) .detail"))
    pg.screenshot(path=OUT + "v4_run_completed.png", full_page=True)
    check(pg.locator(".tl-now").count() == 0, "the position is shown on the videos only")
    check(pg.evaluate("$('#transportBar').getBoundingClientRect().top >= Math.max(...[...document.querySelectorAll('.tlwrap')].map(e => e.getBoundingClientRect().bottom))"),
          "playback controls are under the timelines")
    print("\n8. Clear all inputs")
    pg.click("#startDialogClose") if pg.locator("#startDialog[open]").count() else None
    pg.goto(os.environ.get("GAZEPLAY_URL", "http://127.0.0.1:8765/") + "#/new")
    pg.fill("#runName", "temporary")
    pg.click("#clearBtn"); pg.click("#askCancel")
    check(pg.evaluate("!!state.files.ego && state.objects.length > 0"), "Cancel keeps everything")
    pg.click("#clearBtn"); pg.click("#askOk")
    pg.wait_for_selector("#syncBar[data-state=waiting]", timeout=5000)
    check(pg.evaluate("Object.values(state.files).every(f => !f) && !state.objects.length && !VideoSync.getConfirmed()")
          and pg.input_value("#runName") == "" and pg.is_disabled("#clearBtn") and pg.is_disabled("#runBtn"),
          "videos, gaze data, objects, name and sync are cleared")
    check(not errors, f"no browser errors {errors}")
    b.close()

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
