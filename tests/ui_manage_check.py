"""Browser check of the library management (rename, delete one or several), the default name
(DD\\MM\\YYYY_HH:MM, taken when Run analysis is clicked) and the run page tables (needs Playwright +
Chromium, and a running app with the stand-in detector):

    python tests/make_synthetic.py                                                  # once
    GAZEPLAY_BACKEND=mock GAZEPLAY_DATA_DIR=/tmp/gp_ui python app.py --no-browser    # in another terminal
    GAZEPLAY_DATA_DIR=/tmp/gp_ui python tests/ui_manage_check.py
"""
import json
import os
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from gazeplay.runs import RunStore  # noqa: E402

D = str(ROOT / "synthetic") + "/"
OUT = ROOT / "screenshots"
OUT.mkdir(exist_ok=True)
URL = os.environ.get("GAZEPLAY_URL", "http://127.0.0.1:8765/")
fails = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


# a few finished analyses to manage, and one that is running (it cannot be deleted)
store = RunStore(os.environ["GAZEPLAY_DATA_DIR"])
seeded = {}
for name in ("Manage A", "Manage B", "Manage C"):
    rid = store.create_run(name, {})["id"]
    (store.run_dir(rid) / "output" / "note.txt").write_text("x")
    store.add_file(rid, "output", "log", "note.txt", store.run_dir(rid) / "output" / "note.txt")
    store.set_status(rid, "completed")
    seeded[name] = rid
BUSY = store.create_run("Manage busy", {})["id"]
store.set_status(BUSY, "running")

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None)
    pg = b.new_page(viewport={"width": 1440, "height": 1000})
    errors, run_bodies = [], []
    pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    pg.on("console", lambda m: errors.append(f"{m.type}: {m.text}")
          if m.type == "error" and "status of 409" not in m.text else None)
    pg.on("request", lambda r: run_bodies.append(json.loads(r.post_data)) if r.url.endswith("/api/run") else None)
    upload = lambda kind, name: pg.set_input_files(f".drop[data-kind={kind}] input[type=file]", D + name)  # noqa: E731
    row = lambda rid: pg.locator(f"#libTable tr[data-id='{rid}']")  # noqa: E731

    print("\n1. Default name: the date and time of the Run analysis click")
    pg.goto(URL + "#/new")
    pg.evaluate("localStorage.clear()")
    pg.reload()
    check("DD\\MM\\YYYY_HH:MM" in (pg.get_attribute("#runName", "placeholder") or ""), "the name box says what an empty name becomes")
    upload("ego", "tobii_scene.mp4"); upload("room", "room_camera.mp4"); upload("gaze", "gaze_export.tsv")
    pg.wait_for_selector(".drop[data-kind=gaze].ready", timeout=20000)
    pg.wait_for_selector("#syncBar[data-state=ready]", timeout=40000)
    pg.click("#confirmSyncBtn")
    pg.fill("#objectsInput", "ball, block, toy car"); pg.keyboard.press("Enter")
    pg.fill("#runName", "")
    # the clock reads 2 January 2027, 23:59 from now on: the name must come from the click, not the page load
    pg.evaluate("""(() => { const Real = Date; window.Date = class extends Real {
        constructor(...a) { if (a.length) super(...a); else super(2027, 0, 2, 23, 59, 30); } }; })()""")
    pg.click("#runBtn")
    pg.wait_for_selector("#startDialog[open]", timeout=20000)
    body = run_bodies[-1]
    check(body["name"] == "" and body["clicked_at"].startswith("2027-01-02T23:59:30"), f"request carries the click time: {body}")
    check(pg.inner_text("#startDialogTitle") == '"02\\01\\2027_23:59" has started.', pg.inner_text("#startDialogTitle"))
    rid = pg.get_attribute("#startDialogFollow", "href").split("/")[-1]
    check(store.get_run(rid)["name"] == "02\\01\\2027_23:59" and rid == "02-01-2027_23-59", f"ID and name are that time: {rid}")
    pg.evaluate("window.Date = Object.getPrototypeOf(Date)")
    pg.click("#startDialogFollow")

    print("\n2. Run page tables")
    pg.wait_for_selector("#resultsBlock:not([hidden])", timeout=240000)
    heads = pg.locator("#boutTable thead th").all_inner_texts()
    check("First look after" not in heads and heads == ["#", "Start", "Duration", "Played with", "Looking at it", "Looked?",
                                                         "Also looked at"], f"Play bouts columns: {heads}")
    check(all(len(r.locator("td").all()) == 7 for r in pg.locator("#boutTable tbody tr").all()), "every bout row has 7 cells")
    look = pg.locator("#objTable tbody tr td:nth-child(4)").all_inner_texts()
    check(look and all(re.search(r"\d s$", t.strip()) for t in look) and not any("%" in t for t in look),
          f"'Looked while playing' in seconds: {look}")
    check(all("%" in (pg.locator("#objTable tbody tr td:nth-child(4)").nth(i).get_attribute("title") or "")
              for i in range(len(look))), "the percentage is still in the tooltip")

    sec = pg.evaluate("state.result.play_sections")
    objs = pg.locator("#sectionTable td.obj-cell").all_inner_texts()
    check([o.strip() for o in objs] == [o["object"] for o in sec] and len(sec) >= 3, f"one block per object: {objs}")
    first = pg.locator("#sectionTable tbody tr").first
    span = int(first.locator("td.obj-cell").get_attribute("rowspan"))
    check(span == sum(max(1, len(s["looked_at"])) for s in sec[0]["sections"]),
          f"the object cell spans all its rows ({span})")
    want_rows = sum(max(1, len(s["looked_at"])) for o in sec for s in o["sections"])
    check(pg.locator("#sectionTable tbody tr").count() == want_rows, f"one row per thing looked at ({want_rows})")
    ball = next(o for o in sec if o["object"] == "ball")["sections"][0]
    check(any(x["label"] == "No object" for x in ball["looked_at"]) and "No object" in pg.inner_text("#sectionTable"),
          "'No object' is listed with its seconds")
    io = pg.locator("#sectionTable td.io-cell").first.inner_text()
    check(io == f"{ball['gaze_in']} in · {ball['gaze_out']} out", f"gaze in / out shown: {io}")
    heads = pg.locator("#sectionTable thead th").all_inner_texts()
    check(heads == ["Object", "Play section", "Also looked at", "Seconds", "Gaze in / out of the object"], f"columns {heads}")
    car = next(o for o in sec if o["object"] == "toy car")["sections"][0]
    pg.locator("#sectionTable td.sec-cell").nth(
        sum(len(o["sections"]) for o in sec[:[o["object"] for o in sec].index("toy car")])).click()
    pg.wait_for_timeout(700)
    t = pg.evaluate("document.getElementById('reviewVideo').currentTime")
    check(abs(t - car["start_s"]) < 1.0, f"clicking a section moves the review video ({t:.1f} s, section at {car['start_s']} s)")
    pg.locator("#sectionTable").scroll_into_view_if_needed()
    pg.screenshot(path=str(OUT / "g1_sections.png"), full_page=True)
    pg.locator("#sectionTable").screenshot(path=str(OUT / "g1_sections_table.png"))

    print("\n3. Rename from the run page")
    pg.click("#renameBtn")
    pg.wait_for_selector("#askDialog[open]")
    check(pg.input_value("#askInput") == "02\\01\\2027_23:59", "the box holds the current name")
    pg.fill("#askInput", "   ")
    pg.click("#askOk")
    check(pg.is_visible("#askError") and pg.evaluate("document.getElementById('askDialog').open"), "an empty name is refused, the popup stays")
    pg.fill("#askInput", "Child 3, session 1")
    pg.screenshot(path=str(OUT / "g2_rename.png"))
    pg.keyboard.press("Enter")
    pg.wait_for_function("document.getElementById('runTitle').textContent === 'Child 3, session 1'", timeout=5000)
    check(store.get_run(rid)["name"] == "Child 3, session 1" and not pg.evaluate("document.getElementById('askDialog').open"),
          "renamed (title and history)")
    pg.click("#renameBtn"); pg.wait_for_selector("#askDialog[open]")
    pg.fill("#askInput", "should not be saved"); pg.keyboard.press("Escape"); pg.wait_for_timeout(300)
    check(store.get_run(rid)["name"] == "Child 3, session 1", "Esc cancels")

    print("\n4. Library: rename, select, delete")
    pg.goto(URL + "#/library")
    pg.wait_for_selector(f"#libTable tr[data-id='{seeded['Manage A']}']")
    check(row(BUSY).locator("input.sel-run").is_disabled() and row(BUSY).locator("button.delete").is_disabled(),
          "a running analysis can't be selected or deleted")
    row(seeded["Manage A"]).locator("button.rename").click()
    pg.wait_for_selector("#askDialog[open]")
    pg.fill("#askInput", "Manage A renamed"); pg.click("#askOk")
    pg.wait_for_function(f"""document.querySelector("#libTable tr[data-id='{seeded['Manage A']}'] .run-link").textContent === 'Manage A renamed'""",
                         timeout=5000)
    check(pg.evaluate("location.hash") == "#/library", "renaming from the list stays on the list")
    check(pg.locator("#deleteSelected").is_hidden(), "no 'Delete selected' button while nothing is selected")
    row(seeded["Manage A"]).locator("input.sel-run").check()
    row(seeded["Manage B"]).locator("input.sel-run").check()
    check(pg.inner_text("#deleteSelected") == "Delete selected (2)" and pg.locator("#libTable tr.selected").count() == 2,
          "two selected")
    check(pg.evaluate("location.hash") == "#/library", "ticking a box does not open the analysis")
    pg.click("#deleteSelected"); pg.wait_for_selector("#askDialog[open]")
    msg = pg.inner_text("#askMsg")
    check(pg.inner_text("#askTitle") == "Delete 2 analyses?" and "Manage A renamed" in msg and "Manage B" in msg
          and "can't be undone" in msg, "the confirmation names them and warns")
    pg.screenshot(path=str(OUT / "g3_delete_confirm.png"))
    pg.click("#askCancel"); pg.wait_for_timeout(300)
    check(store.get_run(seeded["Manage A"]) is not None and row(seeded["Manage A"]).count() == 1, "Cancel deletes nothing")
    pg.click("#deleteSelected"); pg.wait_for_selector("#askDialog[open]"); pg.click("#askOk")
    pg.wait_for_function(f"""!document.querySelector("#libTable tr[data-id='{seeded['Manage B']}']")""", timeout=8000)
    gone = [seeded["Manage A"], seeded["Manage B"]]
    check(all(store.get_run(x) is None and not store.run_dir(x).exists() for x in gone), "both deleted with their folders")
    check(pg.locator("#deleteSelected").is_hidden() and row(seeded["Manage C"]).count() == 1, "the rest stays")
    pg.screenshot(path=str(OUT / "g4_library.png"), full_page=True)

    print("\n5. Select all on the page leaves the running one out")
    pg.locator("#libTable thead input.sel-all").check()
    n = pg.locator("#libTable tbody input.sel-run:not([disabled])").count()
    check(pg.inner_text("#deleteSelected") == f"Delete selected ({n})" and not row(BUSY).locator("input.sel-run").is_checked(),
          f"select all: {n} analyses, not the running one")
    pg.locator("#libTable thead input.sel-all").uncheck()
    check(pg.locator("#deleteSelected").is_hidden(), "clearing it clears the selection")

    print("\n6. Delete from the run page")
    pg.goto(URL + f"#/runs/{rid}")
    pg.wait_for_selector("#resultsBlock:not([hidden])", timeout=60000)
    pg.click("#deleteBtn"); pg.wait_for_selector("#askDialog[open]")
    check(pg.inner_text("#askTitle") == 'Delete "Child 3, session 1"?', pg.inner_text("#askTitle"))
    pg.click("#askOk")
    pg.wait_for_function("location.hash === '#/library'", timeout=10000)
    check(store.get_run(rid) is None and not store.run_dir(rid).exists(), "deleted (its videos were let go first)")
    pg.goto(URL + f"#/runs/{BUSY}")
    pg.wait_for_function("document.getElementById('runTitle').textContent === 'Manage busy'", timeout=10000)
    check(pg.is_disabled("#deleteBtn"), "Delete is disabled on a running analysis")
    check(not errors, f"no browser errors {errors}")
    b.close()

store.set_status(BUSY, "failed", "test")           # tidy up the seeded analyses
for x in (BUSY, seeded["Manage C"]):
    store.delete_run(x)
print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
