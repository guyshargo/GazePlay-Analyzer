"""Browser check of the drag-and-drop behaviour and the Library filters (needs Playwright + Chromium).

    GAZEPLAY_BACKEND=mock GAZEPLAY_DATA_DIR=/tmp/gp_ui python app.py --no-browser    # in another terminal
    GAZEPLAY_DATA_DIR=/tmp/gp_ui python tests/ui_library_check.py

The script adds a few finished runs with creation dates in different months to that data folder
(directly in its SQLite database) to check the Month / Year filters.
"""
import base64
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
from gazeplay.runs import RunStore  # noqa: E402

URL = os.environ.get("GAZEPLAY_URL", "http://127.0.0.1:8765/")
OUT = ROOT / "screenshots"
OUT.mkdir(exist_ok=True)
fails = []


def check(cond, msg):
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    if not cond:
        fails.append(msg)


# ---- seed runs created in different months (and one late on 30 November)
store = RunStore(os.environ["GAZEPLAY_DATA_DIR"])
tz = datetime.now().astimezone().tzinfo
SEED = [(2025, 11, 4), (2025, 11, 20), (2025, 12, 2), (2026, 3, 9), (2026, 11, 3), (2026, 11, 30)]
for i, (y, m, d) in enumerate(SEED):
    r = store.create_run(f"Seeded {y}-{m:02d}-{d:02d}", {}, created=datetime(y, m, d, 23 if d == 30 else 9, 30, tzinfo=tz))
    store.set_status(r["id"], "completed")
all_runs, TOTAL = store.list_runs(page_size=200)
expect = lambda month=None, year=None: store.list_runs(month=month, year=year, page_size=200)[1]  # noqa: E731

GAZE_TSV = (ROOT / "synthetic" / "gaze_export.tsv").read_bytes()

with sync_playwright() as p:
    b = p.chromium.launch(executable_path=os.environ.get("CHROME") or None)
    pg = b.new_page(viewport={"width": 1440, "height": 1000})
    errors = []
    pg.on("pageerror", lambda e: errors.append(f"pageerror: {e}"))
    pg.on("console", lambda m: errors.append(f"{m.type}: {m.text}") if m.type == "error" else None)
    uploads = []
    pg.on("request", lambda r: uploads.append(r.url) if "/api/upload" in r.url and r.method == "POST" else None)
    pg.goto(URL + "#/new")

    print("\n1. No full-page drop overlay")
    check(pg.locator("#dropOverlay, .drop-overlay").count() == 0, "overlay element removed from the page")
    make_dt = """(b64) => { const dt = new DataTransfer();
        const bytes = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
        dt.items.add(new File([bytes], 'gaze_export.tsv', { type: 'text/tab-separated-values' })); return dt; }"""
    dt = pg.evaluate_handle(make_dt, base64.b64encode(GAZE_TSV).decode())
    prevented = pg.evaluate("""(dt) => { const e = new DragEvent('dragover', { dataTransfer: dt, bubbles: true, cancelable: true });
        document.querySelector('.card-head h2').dispatchEvent(e); return e.defaultPrevented; }""", dt)
    fixed = pg.evaluate("""() => [...document.querySelectorAll('body *')].filter(x => { const s = getComputedStyle(x);
        return s.position === 'fixed' && x.offsetWidth >= innerWidth * 0.9 && x.offsetHeight >= innerHeight * 0.9; }).length""")
    check(fixed == 0, "dragging a file over the page shows no full-page overlay")
    check(prevented, "the browser does not open a file dragged over the page")
    pg.evaluate("""(dt) => document.querySelector('.card-head h2').dispatchEvent(
        new DragEvent('drop', { dataTransfer: dt, bubbles: true, cancelable: true }))""", dt)
    pg.wait_for_timeout(800)
    check(len(uploads) == 0 and not pg.locator(".drop[data-kind=gaze].ready").count(),
          "a file dropped outside the upload boxes is ignored (no new drop zones)")
    pg.dispatch_event(".drop[data-kind=gaze]", "dragover", {"dataTransfer": dt})
    check("dragover" in (pg.get_attribute(".drop[data-kind=gaze]", "class") or ""), "the gaze box still highlights while dragging over it")
    pg.dispatch_event(".drop[data-kind=gaze]", "drop", {"dataTransfer": dt})
    pg.wait_for_selector(".drop[data-kind=gaze].ready", timeout=20000)
    check(len(uploads) == 1, "dropping a file on the gaze box uploads it, as before")
    check(pg.locator(".drop[data-kind=ego] input[type=file]").count() == 1 and pg.locator(".drop[data-kind=room] input[type=file]").count() == 1,
          "the file pickers are still there")

    print("\n2. Library and filters")
    pg.click(".tabs a[data-nav=library]")
    pg.wait_for_selector("#libTable tbody tr")
    rows = lambda: pg.locator("#libTable tbody tr:not(:has(td.empty))").count()  # noqa: E731
    shown = lambda: sorted(pg.locator("#libTable .run-link").all_inner_texts())  # noqa: E731
    check(pg.input_value("#filterMonth") == "" and pg.input_value("#filterYear") == "", "defaults: All months, All years")
    check(rows() == min(25, TOTAL), f"full history listed ({rows()} rows, {TOTAL} runs)")
    years = pg.locator("#filterYear option").all_inner_texts()
    check({"2025", "2026"} <= set(years) and years[0] == "All years", f"year choices from the history: {years}")
    pg.screenshot(path=str(OUT / "lib1_all.png"), full_page=True)

    pg.select_option("#filterMonth", "11"); pg.wait_for_timeout(600)
    nov = shown()
    check(rows() == expect(month=11) and all("-11-" in n for n in nov if n.startswith("Seeded")),
          f"November alone: November runs across all years {nov}")
    check({"Seeded 2025-11-04", "Seeded 2025-11-20", "Seeded 2026-11-03", "Seeded 2026-11-30"} <= set(nov),
          "both Novembers included (2025 and 2026), incl. a run created late on 30 November")
    pg.select_option("#filterYear", "2026"); pg.wait_for_timeout(600)
    both = shown()
    check(rows() == expect(month=11, year=2026) and "Seeded 2025-11-04" not in both and "Seeded 2026-11-03" in both,
          f"November + 2026: only November 2026 {both}")
    check("created in November 2026" in pg.inner_text("#libCount"), f"count text: {pg.inner_text('#libCount')}")
    pg.screenshot(path=str(OUT / "lib2_nov_2026.png"), full_page=True)
    pg.select_option("#filterMonth", ""); pg.wait_for_timeout(600)
    y = shown()
    check(rows() == expect(year=2026) and "Seeded 2026-03-09" in y and "Seeded 2025-12-02" not in y,
          f"2026 alone: every month of 2026 ({rows()} rows)")
    pg.select_option("#filterYear", "2025"); pg.wait_for_timeout(600)
    check(rows() == expect(year=2025) == 3, "2025 alone: three runs")
    pg.click("#clearFilters"); pg.wait_for_timeout(600)
    check(pg.input_value("#filterMonth") == "" and pg.input_value("#filterYear") == "" and rows() == min(25, TOTAL),
          "Clear filters restores the full history")
    pg.select_option("#filterMonth", "2"); pg.wait_for_timeout(600)
    check(pg.locator("#libTable td.empty").count() == 1, "an empty month says so")
    pg.click("#clearFilters"); pg.wait_for_timeout(600)

    print("\n3. Status and detail view")
    statuses = set(pg.locator("#libTable .status").all_inner_texts())
    check(statuses <= {"Queued", "Running", "Completed", "Failed"}, f"statuses shown: {statuses}")
    real = [r for r in all_runs if not (r["name"] or "").startswith("Seeded") and r["status"] == "completed"]
    if real:
        pg.click(f"#libTable tr[data-id='{real[0]['id']}'] .run-link")
        pg.wait_for_selector("#resultsBlock:not([hidden])", timeout=20000)
        n_videos = pg.evaluate("state.run.data.files.filter(f => ['pov_video', 'room_video', 'room2_video'].includes(f.kind)).length")
        check(pg.locator("#origVideos video").count() == n_videos >= 2,
              f"detail view: every selected video segment ({n_videos}: POV, room video and room video 2 if given)")
        pg.wait_for_function("[...document.querySelectorAll('#origVideos video')].every(v => v.readyState >= 1)", timeout=20000)
        check(True, "selected video segments load in the browser")
        kinds = pg.evaluate("state.run.data.files.map(f => f.kind)")
        check({"pov_video", "room_video", "gaze_data", "excel", "review_video"} <= set(kinds), f"files offered: {kinds}")
        check(pg.locator("#runFiles a[download]").count() == len(kinds), "every file has a download link")
        pg.screenshot(path=str(OUT / "lib3_detail.png"), full_page=True)
        pg.click(".back-link")
        pg.wait_for_selector("#libraryView:not([hidden])")
        check(True, "back to the library")
    check(not errors, f"no browser errors {errors}")
    b.close()

print("\n" + ("ALL CHECKS PASSED" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
