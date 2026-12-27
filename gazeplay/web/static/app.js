"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const SVGNS = "http://www.w3.org/2000/svg";

const VIDEO_RE = /\.(mp4|mov|avi|mkv|m4v|wmv|webm|mts|mpg|mpeg)$/i;
const GAZE_RE = /\.(gz|json|jsonl|ndjson|tsv|csv|txt|xlsx|xls|xlsm)$/i;
const EGO_HINT = /(tobii|scene|ego|glass|eye|first|fpv|pov|gaze|child)/i;
const ROOM_HINT = /(room|ext|camera|cam\b|side|wall|overview|external|lab)/i;

const NEUTRAL = "#e3eaf3";
const NON_OBJECT_FILL = {
  "No object in hand": NEUTRAL,
  "No object": NEUTRAL,
  "Hands not visible": "url(#hatch)",
  "Child not visible": "url(#hatch)",
  "No gaze data": "url(#hatch)",
  "Outside camera view": "url(#hatch)",
};
const MATCH_FILL = { Yes: "#0ca30c", No: "#d03b3b" };
const LABEL_TEXT = { ego: "eye-tracking video", room: "room video", room2: "room video 2", gaze: "gaze data file" };
const ROOM_SLOTS = ["room", "room2"];     // at least one room video is needed; the second one is optional
const STATUS_TEXT = { queued: "Queued", running: "Running", completed: "Completed", failed: "Failed" };
const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September",
  "October", "November", "December"];
const MINE_KEY = "gp.myRuns";   // runs started from this browser tab: they are announced when done
const NOTICE_KEY = "gp.notices"; // announcements not closed yet (kept across page reloads)

const state = {
  config: null,
  files: { ego: null, room: null, room2: null, gaze: null },
  uploading: {},
  errors: {},
  objects: [],
  starting: false,
  startError: null,
  result: null,
  zoom: 1,
  view: null,
  lib: { month: "", year: "", page: 1, pageSize: 25, token: 0, timer: null, years: [], selected: new Set(), shown: [] },
  run: { id: null, data: null, timer: null, filesSig: "", resultFor: null, token: 0 },
  active: { ids: new Set(), timer: null },
};

/* ------------------------------------------------------------------ helpers */
function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v);
  }
  for (const c of children) if (c !== null && c !== undefined) e.append(c);
  return e;
}
function svgEl(tag, attrs = {}) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  return e;
}
function fmtBytes(n) {
  if (n > 1e9) return (n / 1e9).toFixed(2) + " GB";
  if (n > 1e6) return (n / 1e6).toFixed(1) + " MB";
  return Math.max(1, Math.round(n / 1e3)) + " KB";
}
function fmtSec(s) {
  if (s === null || s === undefined) return "-";
  if (s < 60) return `${s.toFixed(1)} s`;
  const m = Math.floor(s / 60), r = Math.round(s % 60);
  return `${m} min ${r} s`;
}
function fmtClock(t, decimals = 1) {
  t = Math.max(0, t);
  const m = Math.floor(t / 60), s = t - m * 60;
  return `${String(m).padStart(2, "0")}:${s.toFixed(decimals).padStart(decimals ? 3 + decimals : 2, "0")}`;
}
function fmtEta(s) {
  if (s === null || s === undefined || !isFinite(s)) return "";
  if (s < 50) return "Less than a minute left";
  const m = Math.round(s / 60);
  return m < 60 ? `About ${m} min left` : `About ${Math.floor(m / 60)} h ${m % 60} min left`;
}
function pct(v) { return v === null || v === undefined ? "-" : `${Math.round(v)}%`; }

async function getJSON(url, opts) {
  const r = await fetch(url, opts);
  let data = null;
  try { data = await r.json(); } catch { data = null; }
  if (!r.ok) throw new Error((data && data.error) || `Request failed (${r.status})`);
  return data;
}
/* Dates and times everywhere: DD\MM\YYYY_HH:MM, local time (also the default analysis name). */
function fmtStamp(d) {
  const p = n => String(n).padStart(2, "0");
  return `${p(d.getDate())}\\${p(d.getMonth() + 1)}\\${d.getFullYear()}_${p(d.getHours())}:${p(d.getMinutes())}`;
}
/* Local time as ISO 8601 with its UTC offset, e.g. 2026-12-24T14:05:09+02:00. */
function localIso(d) {
  const p = n => String(n).padStart(2, "0");
  const off = -d.getTimezoneOffset(), a = Math.abs(off);
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}T${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`
    + `${off < 0 ? "-" : "+"}${p(Math.floor(a / 60))}:${p(a % 60)}`;
}
/* The timestamp in an analysis ID (24-12-2026_14-05) as it is shown in names (24\12\2026_14:05).
   null for the IDs of earlier versions, which are not shown. */
function idStamp(id) {
  const m = /^(\d\d)-(\d\d)-(\d{4})_(\d\d)-(\d\d)(?:_(\d+))?$/.exec(id);
  return m ? `${m[1]}\\${m[2]}\\${m[3]}_${m[4]}:${m[5]}${m[6] ? ` (${m[6]})` : ""}` : null;
}
/* The ID is worth showing only when it says something the name doesn't. */
function idUnderName(run) {
  const stamp = idStamp(run.id);
  return stamp && run.name && run.name !== stamp ? stamp : null;
}
function fmtDateTime(iso) {
  if (!iso) return "-";
  const d = new Date(iso);
  return isNaN(d) ? iso : fmtStamp(d);
}
function statusBadge(status) {
  return el("span", { class: `status st-${status}`, text: STATUS_TEXT[status] || status });
}

/* ------------------------------------------------------------------ views & navigation */
function showView(name) {
  if (state.view !== name) window.scrollTo({ top: 0 });
  state.view = name;
  for (const v of ["setup", "library", "run"]) $(`#${v}View`).hidden = v !== name;
  $$(".tabs a").forEach(a => a.classList.toggle("active", a.dataset.nav === (name === "setup" ? "new" : "library")));
  // nothing keeps playing on a screen that is not shown
  $$("video").forEach(v => { const sec = v.closest("section"); if (sec && sec.hidden) v.pause(); });
  if (name !== "library") stopLibraryPoll();
  if (name !== "run") stopRunPoll();
}

function route() {
  const h = location.hash || "#/new";
  // run IDs: date-time IDs (24-12-2026_14-05) and those of earlier versions
  const m = h.match(/^#\/runs\/([\w.-]+)/);
  if (m) openRun(m[1]);
  else if (h.startsWith("#/library")) { showView("library"); loadLibrary(); }
  else { showView("setup"); updateRunButton(); }
}

/* ------------------------------------------------------------------ init */
async function init() {
  try {
    state.config = await (await fetch("/api/config")).json();
  } catch (e) {
    state.config = { stages: [] };
  }
  initObjects();
  initAdvanced();
  initDropzones();
  initLibrary();
  VideoSync.init();
  $("#runBtn").addEventListener("click", runAnalysis);
  $("#clearBtn").addEventListener("click", clearInputs);
  $("#runName").addEventListener("input", updateRunButton);
  initStartDialog();
  renderNotices();
  $("#cancelBtn").addEventListener("click", cancelRun);
  $("#openFolder").addEventListener("click", openFolder);
  $("#renameBtn").addEventListener("click", () => { if (state.run.data) renameRun(state.run.data).then(ok => { if (ok) loadRun(); }); });
  $("#deleteBtn").addEventListener("click", deleteThisRun);
  $$(".zoom button").forEach(b => b.addEventListener("click", () => {
    $$(".zoom button").forEach(x => x.classList.toggle("active", x === b));
    state.zoom = Number(b.dataset.zoom);
    renderTimeline();
  }));
  // redraw when the space for the timeline changes: window resized, or its page shown again
  let rt;
  new ResizeObserver(() => {
    clearTimeout(rt);
    rt = setTimeout(() => {
      const w = $("#tlScroll").clientWidth;
      if (w && state.result && !(state.tl && state.tl.viewW === w)) renderTimeline();
    }, 150);
  }).observe($("#tlScroll"));
  window.addEventListener("hashchange", route);
  route();
  pollActive();
}

/* ------------------------------------------------------------------ objects (chips) */
function initObjects() {
  try { state.objects = JSON.parse(localStorage.getItem("gp.objects") || "[]"); } catch { state.objects = []; }
  const input = $("#objectsInput");
  $("#chipsBox").addEventListener("click", () => input.focus());
  input.addEventListener("keydown", e => {
    if (e.key === "Enter" || e.key === ",") { e.preventDefault(); commitObjects(); }
    else if (e.key === "Backspace" && !input.value && state.objects.length) {
      state.objects.pop(); saveObjects(); renderChips();
    }
  });
  input.addEventListener("input", () => { if (/[,;\n]/.test(input.value)) commitObjects(); else updateRunButton(); });
  input.addEventListener("blur", commitObjects);
  renderChips();
}
function commitObjects() {
  const input = $("#objectsInput");
  const parts = input.value.split(/[,;\n]/).map(s => s.trim().toLowerCase().replace(/\s+/g, " ")).filter(Boolean);
  for (const p of parts) if (!state.objects.includes(p)) state.objects.push(p);
  input.value = "";
  saveObjects();
  renderChips();
}
function saveObjects() {
  localStorage.setItem("gp.objects", JSON.stringify(state.objects));
  updateRunButton();
}
/* The object list is required: at least one object (a name still being typed counts, it is added
   when the analysis starts). */
function hasObjects() {
  return state.objects.length > 0 || $("#objectsInput").value.split(/[,;\n]/).some(s => s.trim());
}
function renderChips() {
  const box = $("#chips");
  box.replaceChildren(...state.objects.map((o, i) => el("span", { class: "chip" },
    el("span", { text: o }),
    el("button", { type: "button", title: `Remove ${o}`, "aria-label": `Remove ${o}`, text: "×",
      onclick: e => { e.stopPropagation(); state.objects.splice(i, 1); saveObjects(); renderChips(); } }))));
  $("#objectsInput").placeholder = state.objects.length ? "Add another object..."
    : "e.g. red ball, teddy bear, blocks, toy car - press Enter or comma after each";
}

/* ------------------------------------------------------------------ advanced */
function initAdvanced() {
  const tol = $("#gazeTol");
  tol.addEventListener("input", () => { $("#gazeTolVal").textContent = Number(tol.value).toFixed(1); });
}
function collectAdvanced() {
  return {
    gaze_offset_s: Number($("#gazeOffset").value || 0),
    child_selection: $("#childSel").value,
    contact: $("#contactSel").value,
    gaze_tolerance_pct: Number($("#gazeTol").value),
    include_people: $("#includePeople").checked,
    fixations_only: $("#fixOnly").checked,
  };
}

/* ------------------------------------------------------------------ drop zones & uploads */
function initDropzones() {
  for (const zone of $$(".drop")) {
    const kind = zone.dataset.kind;
    const input = $("input[type=file]", zone);
    zone.addEventListener("click", e => {
      if (e.target.closest(".icon-btn") || state.files[kind] || state.uploading[kind]) return;
      input.click();
    });
    zone.addEventListener("keydown", e => {
      if ((e.key === "Enter" || e.key === " ") && !state.files[kind] && !state.uploading[kind]) { e.preventDefault(); input.click(); }
    });
    input.addEventListener("change", () => { if (input.files[0]) uploadFile(kind, input.files[0]); input.value = ""; });
    zone.addEventListener("dragover", e => { e.preventDefault(); e.stopPropagation(); zone.classList.add("dragover"); });
    zone.addEventListener("dragleave", () => zone.classList.remove("dragover"));
    zone.addEventListener("drop", e => {
      e.preventDefault(); e.stopPropagation();
      zone.classList.remove("dragover");
      const files = [...e.dataTransfer.files];
      if (files.length === 1) uploadFile(kind, files[0]);
      else if (files.length > 1) autoAssign(files);
    });
    renderZone(kind);
  }
  // Files dropped outside the upload boxes are ignored. Without this the browser would open the
  // dropped video itself and the page (with its uploads and synchronisation) would be lost.
  window.addEventListener("dragover", e => { e.preventDefault(); if (e.dataTransfer) e.dataTransfer.dropEffect = "none"; });
  window.addEventListener("drop", e => e.preventDefault());
}

function autoAssign(files) {
  const free = k => !state.files[k] && !state.uploading[k];
  const gazeFiles = files.filter(f => GAZE_RE.test(f.name));
  const videos = files.filter(f => VIDEO_RE.test(f.name));
  if (gazeFiles.length) uploadFile("gaze", gazeFiles[0]);
  const pending = [];
  const taken = k => pending.some(p => p.kind === k);
  for (const v of videos) {
    const ego = EGO_HINT.test(v.name), room = ROOM_HINT.test(v.name);
    const roomSlot = ROOM_SLOTS.find(k => free(k) && !taken(k));
    if (ego && !room && free("ego") && !taken("ego")) pending.push({ kind: "ego", file: v });
    else if (room && !ego && roomSlot) pending.push({ kind: roomSlot, file: v });
    else pending.push({ kind: null, file: v });
  }
  for (const p of pending) {
    if (!p.kind) p.kind = ["ego", ...ROOM_SLOTS].find(k => free(k) && !taken(k));
    if (p.kind) uploadFile(p.kind, p.file);
  }
  const unknown = files.filter(f => !GAZE_RE.test(f.name) && !VIDEO_RE.test(f.name));
  if (unknown.length) {
    const kind = ["ego", ...ROOM_SLOTS, "gaze"].find(free) || "gaze";
    state.errors[kind] = `"${unknown[0].name}" is not a video or gaze data file.`;
    renderZone(kind);
    updateRunButton();
  }
}

function uploadFile(kind, file) {
  const ok = kind === "gaze" ? GAZE_RE.test(file.name) : VIDEO_RE.test(file.name);
  if (!ok) {
    state.errors[kind] = `"${file.name}" doesn't look like a ${kind === "gaze" ? "gaze data file (gazedata.gz, .tsv, .csv, .xlsx)" : "video file"}.`;
    renderZone(kind);
    updateRunButton();
    return;
  }
  if (state.files[kind]) removeFile(kind, false);
  if (state.uploading[kind]) state.uploading[kind].xhr.abort();
  state.startError = null;
  const xhr = new XMLHttpRequest();
  state.uploading[kind] = { name: file.name, size: file.size, pct: 0, xhr };
  state.errors[kind] = null;
  renderZone(kind);
  xhr.upload.onprogress = e => {
    if (!e.lengthComputable || !state.uploading[kind]) return;
    state.uploading[kind].pct = e.loaded / e.total;
    const zone = $(`.drop[data-kind=${kind}]`);
    const bar = $(".upbar > div", zone), info = $(".file-info", zone);
    if (bar) bar.style.width = `${Math.round(100 * e.loaded / e.total)}%`;
    if (info) info.textContent = e.loaded >= e.total ? "Checking file..." : `Uploading... ${Math.round(100 * e.loaded / e.total)}%`;
  };
  xhr.onload = () => {
    delete state.uploading[kind];
    let data;
    try { data = JSON.parse(xhr.responseText); } catch { data = { error: "Upload failed." }; }
    if (xhr.status === 200) state.files[kind] = data;
    else state.errors[kind] = data.error || "Upload failed.";
    renderZone(kind);
    updateRunButton();
    if (kind !== "gaze" && window.VideoSync) VideoSync.onVideosChanged();
  };
  xhr.onerror = () => {
    delete state.uploading[kind];
    state.errors[kind] = "Upload failed - is the GazePlay window still running?";
    renderZone(kind);
    updateRunButton();
  };
  xhr.onabort = () => { delete state.uploading[kind]; renderZone(kind); updateRunButton(); };
  xhr.open("POST", `/api/upload?kind=${kind}`);
  xhr.setRequestHeader("X-File-Name", encodeURIComponent(file.name));
  xhr.setRequestHeader("Content-Type", "application/octet-stream");
  xhr.send(file);
  updateRunButton();
}

function removeFile(kind, render = true) {
  state.startError = null;
  const f = state.files[kind];
  if (f) fetch(`/api/upload/${f.id}`, { method: "DELETE" }).catch(() => {});
  state.files[kind] = null;
  if (render) { renderZone(kind); updateRunButton(); }
  if (kind !== "gaze" && window.VideoSync) VideoSync.onVideosChanged();
}

function renderZone(kind) {
  const zone = $(`.drop[data-kind=${kind}]`);
  const body = $(".drop-body", zone);
  zone.classList.remove("ready", "error");
  const up = state.uploading[kind], f = state.files[kind], err = state.errors[kind];
  const xBtn = (title, fn) => el("button", { class: "icon-btn", type: "button", title, "aria-label": title, text: "×",
    onclick: e => { e.stopPropagation(); fn(); } });
  if (up) {
    body.replaceChildren(el("div", { class: "file-row" },
      el("div", { class: "file-meta" },
        el("div", { class: "file-name", text: up.name, title: up.name }),
        el("div", { class: "file-info", text: `Uploading... ${Math.round(up.pct * 100)}%` }),
        el("div", { class: "upbar" }, el("div", { style: `width:${Math.round(up.pct * 100)}%` }))),
      xBtn("Cancel upload", () => up.xhr.abort())));
  } else if (f && kind !== "gaze") {
    zone.classList.add("ready");
    body.replaceChildren();
  } else if (f) {
    zone.classList.add("ready");
    const check = el("span", { class: "check" });
    check.innerHTML = '<svg viewBox="0 0 24 24"><path d="M5 12.5l4.5 4.5L19 7.5"/></svg>';
    body.replaceChildren(el("div", { class: "file-row" }, check,
      el("div", { class: "file-meta" },
        el("div", { class: "file-name", text: f.name, title: f.name }),
        el("div", { class: "file-info", text: `${f.summary} | ${fmtBytes(f.size)}` })),
      xBtn("Remove file", () => removeFile(kind))));
  } else {
    const nodes = [];
    if (err) { zone.classList.add("error"); nodes.push(el("p", { class: "err-text", text: err })); }
    const b = el("p", { class: "browse" });
    b.append("Drop file here or ", el("b", { text: "browse" }));
    nodes.push(b);
    body.replaceChildren(...nodes);
  }
  if (kind !== "gaze" && window.VideoSync) VideoSync.renderBox(kind);
}


/* Needed to start: the POV video, at least one room video (the second one is optional), the gaze
   data and at least one object to track, with a confirmed synchronisation. The server checks the same. */
function missingInputs() {
  const missing = [];
  if (!state.files.ego) missing.push(LABEL_TEXT.ego);
  if (!ROOM_SLOTS.some(k => state.files[k])) missing.push("a room video");
  if (!state.files.gaze) missing.push(LABEL_TEXT.gaze);
  if (!hasObjects()) missing.push("the objects to track (step 3)");
  return missing;
}

/* Anything on the New analysis page that "Clear all inputs" would remove. */
function hasInputs() {
  return Object.values(state.files).some(Boolean) || Object.keys(state.uploading).length > 0
    || Object.values(state.errors).some(Boolean) || hasObjects() || !!$("#runName").value.trim();
}

/* Empty the New analysis page for the next session. Analyses already started keep their own copies
   of the files. The advanced settings are left as they are. */
async function clearInputs() {
  const confirmed = await ask({
    title: "Clear all inputs?",
    message: ["This removes the videos and their synchronisation, the gaze data, the objects and the name from this page.",
      "Analyses you already started are not affected."],
    okText: "Clear all", danger: true, onOk: async () => true,
  });
  if (!confirmed) return;
  for (const kind of Object.keys(state.files)) {
    if (state.uploading[kind]) state.uploading[kind].xhr.abort();
    state.errors[kind] = null;
    removeFile(kind);
  }
  state.objects = [];
  $("#objectsInput").value = "";
  $("#runName").value = "";
  renderChips();
  saveObjects();          // also refreshes the buttons
}

function updateRunButton() {
  $("#clearBtn").disabled = state.starting || !hasInputs();
  const missing = missingInputs();
  const busy = Object.keys(state.uploading).length > 0;
  const synced = window.VideoSync && VideoSync.isConfirmed();
  $("#runBtn").disabled = missing.length > 0 || busy || !synced || state.starting;
  const hint = $("#runHint");
  hint.classList.toggle("err-text", !!state.startError && !busy && !missing.length && synced && !state.starting);
  hint.textContent = busy ? "Waiting for uploads to finish..."
    : missing.length ? `Still needed: ${missing.join(", ")}.`
    : !synced ? (VideoSync.isSyncing() ? "Synchronising the videos from their sound..." : "Confirm the video synchronisation (step 1) to continue.")
    : state.starting ? "Starting the analysis..."
    : state.startError ? `The analysis could not be started: ${state.startError}`
    : "Ready. The analysis runs in the background: you can keep working, start another one, and follow it in the Library.";
}

/* ------------------------------------------------------------------ start a run (in the background) */
function myRuns() {
  try { return JSON.parse(sessionStorage.getItem(MINE_KEY) || "{}"); } catch { return {}; }
}
function saveMyRuns(m) { sessionStorage.setItem(MINE_KEY, JSON.stringify(m)); }

async function runAnalysis() {
  if (state.starting) return;
  const clickedAt = new Date();          // the ID and default name are the moment Run analysis was clicked
  commitObjects();
  if (!state.objects.length) { updateRunButton(); return; }
  const body = {
    ego: state.files.ego.id, gaze: state.files.gaze.id,
    objects: state.objects.join(", "), advanced: collectAdvanced(),
    sync: VideoSync.getConfirmed(), name: $("#runName").value.trim(), clicked_at: localIso(clickedAt),
  };
  for (const k of ROOM_SLOTS) if (state.files[k]) body[k] = state.files[k].id;
  state.starting = true;
  state.startError = null;
  updateRunButton();
  let data;
  try {
    data = await getJSON("/api/run", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch (e) {
    // no success message: the reason the analysis could not start, in the same place
    const msg = e instanceof TypeError ? "GazePlay could not be reached - is the GazePlay window still running?" : e.message;
    state.starting = false;
    state.startError = msg;
    updateRunButton();
    showStartDialog(null, msg);
    return;
  }
  state.starting = false;
  const mine = myRuns();
  mine[data.run_id] = { notified: false };
  saveMyRuns(mine);
  state.active.ids.add(data.run_id);
  $("#runName").value = "";
  updateRunButton();
  showStartDialog(data.run);
  pollActive();
}

/* ------------------------------------------------------------------ start popup
   Shown once the server has confirmed that the analysis started or was queued (or, instead, why it
   could not start). Closing it only hides it: the analysis keeps running in the background. */
function initStartDialog() {
  const d = $("#startDialog");
  $("#startDialogClose").addEventListener("click", () => d.close());
  $("#startDialogFollow").addEventListener("click", () => d.close());   // the link opens the run page
  d.addEventListener("click", e => {                                    // click on the backdrop
    if (e.target !== d) return;
    const r = d.getBoundingClientRect();
    if (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom) d.close();
  });
}

function showStartDialog(run, error = null) {
  const d = $("#startDialog");
  const ok = !!run && !error;
  d.classList.toggle("is-error", !ok);
  $("#startDialogIcon").className = `sb-ico ${ok ? "ok" : "err"}`;
  $("#startDialogIcon").textContent = ok ? "✓" : "!";
  const follow = $("#startDialogFollow");
  follow.hidden = !ok;
  if (ok) {
    const queued = run.status === "queued";
    const pos = run.progress && run.progress.queue_position;
    const who = run.name ? `"${run.name}"` : "The analysis";
    $("#startDialogTitle").textContent = `${who} ${queued ? "is queued" : "has started"}.`;
    $("#startDialogMsg").replaceChildren(
      el("p", { text: queued
        ? `It waits for a free slot${pos ? ` (number ${pos} in the queue)` : ""} and then runs in the background.`
        : "It runs in the background." }),
      el("p", { text: "You can start another analysis now (replace the files on this page), or follow this one. Closing this window does not stop the analysis." }),
      ...(idUnderName(run) ? [el("p", { class: "sd-id" }, "Analysis ID ", el("code", { text: idUnderName(run) }))] : []));
    follow.href = `#/runs/${run.id}`;
  } else {
    $("#startDialogTitle").textContent = "The analysis could not be started";
    $("#startDialogMsg").replaceChildren(el("p", { class: "sd-error", text: error || "Unknown error." }),
      el("p", { text: "Nothing was started. Fix the problem above and click Run analysis again." }));
  }
  if (d.open) d.close();
  if (typeof d.showModal === "function") d.showModal(); else d.setAttribute("open", "");
  (ok ? follow : $("#startDialogClose")).focus();
}

/* Keeps the Library badge current, refreshes what is on screen, and announces runs started from
   this tab once they finish. The Excel report is not downloaded: it is already in the run's folder. */
async function pollActive() {
  clearTimeout(state.active.timer);
  let d = null;
  try { d = await getJSON("/api/runs?status=active&page_size=200"); } catch { /* server busy or closed */ }
  if (d) {
    const now = new Set(d.runs.map(r => r.id));
    const finished = [...state.active.ids].filter(id => !now.has(id));
    state.active.ids = now;
    const badge = $("#activeBadge");
    badge.hidden = !d.total;
    badge.textContent = d.total ? `${d.total} active` : "";
    if (finished.length) {
      if (state.view === "library") loadLibrary();
      if (state.view === "run" && finished.includes(state.run.id)) loadRun();
    }
    // checked against the stored list, so a run that ends while the page reloads is still announced
    for (const [id, m] of Object.entries(myRuns())) {
      if (!m.notified && !now.has(id)) announceRun(id);
    }
  }
  state.active.timer = setTimeout(pollActive, state.active.ids.size ? 2500 : 6000);
}

/* ------------------------------------------------------------------ finished-run notifications
   Stacked in the bottom right corner. No timer: each one stays until its × is clicked. */
async function announceRun(id) {
  let r;
  try { r = await getJSON(`/api/runs/${id}`); } catch { return; }   // try again on the next poll
  if (r.status !== "completed" && r.status !== "failed") return;
  const mine = myRuns();
  if (!mine[id] || mine[id].notified) return;                       // already announced or deleted
  mine[id].notified = true;
  saveMyRuns(mine);
  if (/cancelled by the user/i.test(r.error || "")) return;
  saveNotices([...notices(), { id, name: r.display_name || id, ok: r.status === "completed" }]);
  renderNotices();
  const box = $("#notices");
  box.scrollTop = box.scrollHeight;
}

function notices() {
  try { return JSON.parse(sessionStorage.getItem(NOTICE_KEY) || "[]"); } catch { return []; }
}
function saveNotices(list) { sessionStorage.setItem(NOTICE_KEY, JSON.stringify(list)); }
function dismissNotices(ids) {
  saveNotices(notices().filter(n => !ids.includes(n.id)));
  renderNotices();
}

function renderNotices() {
  $("#notices").replaceChildren(...notices().map(n =>
    el("div", { class: "notice" },
      el("span", { class: `sb-ico ${n.ok ? "ok" : "err"}`, "aria-hidden": "true", text: n.ok ? "✓" : "!" }),
      el("div", { class: "notice-text" },
        el("strong", { text: n.ok ? "Analysis finished" : "Analysis failed" }),
        el("span", { text: n.name }),
        el("a", { href: `#/runs/${n.id}`, text: n.ok ? "View results" : "See why" })),
      el("button", { type: "button", class: "notice-x", "aria-label": `Close notification for ${n.name}`,
        title: "Close", text: "×", onclick: () => dismissNotices([n.id]) }))));
}

/* ------------------------------------------------------------------ library */
function initLibrary() {
  const ms = $("#filterMonth");
  MONTHS.forEach((m, i) => ms.append(el("option", { value: String(i + 1), text: m })));
  ms.addEventListener("change", () => { state.lib.month = ms.value; state.lib.page = 1; loadLibrary(); });
  $("#filterYear").addEventListener("change", e => { state.lib.year = e.target.value; state.lib.page = 1; loadLibrary(); });
  $("#clearFilters").addEventListener("click", () => {
    state.lib.month = ""; state.lib.year = ""; state.lib.page = 1;
    loadLibrary();
  });
  $("#pagePrev").addEventListener("click", () => { if (state.lib.page > 1) { state.lib.page--; loadLibrary(); } });
  $("#pageNext").addEventListener("click", () => { state.lib.page++; loadLibrary(); });
  $("#deleteSelected").addEventListener("click", () => {
    const runs = state.lib.shown.filter(r => state.lib.selected.has(r.id));
    if (runs.length) deleteRuns(runs).then(ok => { if (ok) loadLibrary(); });
  });
}
function stopLibraryPoll() { clearTimeout(state.lib.timer); state.lib.timer = null; }

async function loadLibrary() {
  stopLibraryPoll();
  const L = state.lib;
  const q = new URLSearchParams({ page: L.page, page_size: L.pageSize });
  if (L.month) q.set("month", L.month);
  if (L.year) q.set("year", L.year);
  const token = ++L.token;
  let d;
  try { d = await getJSON(`/api/runs?${q}`); } catch (e) {
    $("#libCount").textContent = e.message;
    return;
  }
  if (token !== L.token || state.view !== "library") return;
  const pages = Math.max(1, Math.ceil(d.total / L.pageSize));
  if (L.page > pages) { L.page = pages; loadLibrary(); return; }
  renderLibrary(d);
  if (d.runs.some(r => r.status === "queued" || r.status === "running")) L.timer = setTimeout(loadLibrary, 2000);
}

function renderLibrary(d) {
  const L = state.lib;
  // filter controls always show the filters actually applied
  $("#filterMonth").value = L.month;
  const ys = $("#filterYear");
  const years = d.years.map(String);
  if (L.year && !years.includes(L.year)) years.push(L.year);
  if (years.join() !== L.years.join()) {
    ys.replaceChildren(el("option", { value: "", text: "All years" }), ...years.map(y => el("option", { value: y, text: y })));
    L.years = years;
  }
  ys.value = L.year;
  $("#clearFilters").disabled = !L.month && !L.year;
  const filt = [L.month ? MONTHS[Number(L.month) - 1] : "", L.year].filter(Boolean).join(" ");
  $("#libCount").textContent = `${d.total} ${d.total === 1 ? "analysis" : "analyses"}${filt ? ` created in ${filt}` : " in total"}`;
  const pages = Math.max(1, Math.ceil(d.total / L.pageSize));
  $("#pageInfo").textContent = `Page ${L.page} of ${pages}`;
  $("#pagePrev").disabled = L.page <= 1;
  $("#pageNext").disabled = L.page >= pages;
  $(".pager").hidden = pages <= 1;

  // selection: only analyses on this page that are not running can be selected (and deleted)
  const deletable = d.runs.filter(r => r.status !== "running");
  L.shown = d.runs;
  for (const id of [...L.selected]) if (!deletable.some(r => r.id === id)) L.selected.delete(id);
  const all = el("input", { type: "checkbox", class: "sel-all", "aria-label": "Select all analyses on this page",
    title: "Select all on this page" });
  all.checked = deletable.length > 0 && L.selected.size === deletable.length;
  all.indeterminate = L.selected.size > 0 && !all.checked;
  all.disabled = !deletable.length;
  all.addEventListener("change", () => {
    L.selected = new Set(all.checked ? deletable.map(r => r.id) : []);
    renderLibrary(d);
  });
  const thead = el("thead", {}, el("tr", {},
    el("th", { class: "sel" }, all),
    el("th", { text: "Name / ID" }), el("th", { text: "Created" }), el("th", { text: "Status" }), el("th", { text: "Input files" }),
    el("th", { class: "actions", "aria-label": "Actions" })));
  const tbody = el("tbody");
  for (const r of d.runs) {
    const p = r.progress || {};
    const statusCell = el("td", {}, statusBadge(r.status));
    if (r.status === "running") statusCell.append(el("span", { class: "st-detail", text: `${Math.round(100 * (p.overall || 0))}%` }));
    else if (r.status === "queued" && p.queue_position) statusCell.append(el("span", { class: "st-detail", text: `#${p.queue_position} in queue` }));
    else if (r.status === "failed" && r.error) statusCell.title = r.error;
    const inputs = r.inputs || {};
    const running = r.status === "running";
    const box = el("input", { type: "checkbox", class: "sel-run", "aria-label": `Select ${r.display_name}`,
      title: running ? "A running analysis can't be deleted - cancel it first" : "Select" });
    box.checked = L.selected.has(r.id);
    box.disabled = running;
    box.addEventListener("change", () => {
      if (box.checked) L.selected.add(r.id); else L.selected.delete(r.id);
      renderLibrary(d);
    });
    const tr = el("tr", { "data-id": r.id, class: L.selected.has(r.id) ? "selected" : "" },
      el("td", { class: "sel" }, box),
      el("td", {}, el("a", { class: "run-link", href: `#/runs/${r.id}`, text: r.display_name }),
        idUnderName(r) ? el("div", { class: "sub-id", text: idUnderName(r) }) : null),
      el("td", { class: "nowrap", text: fmtDateTime(r.created_at) }),
      statusCell,
      el("td", { class: "inputs-cell", text: [inputs.pov_video, inputs.room_video, inputs.room2_video, inputs.gaze_data].filter(Boolean).join(" · ") }),
      el("td", { class: "actions" },
        iconButton("rename", `Rename ${r.display_name}`, "Rename", () => renameRun(r).then(ok => { if (ok) loadLibrary(); })),
        iconButton("delete", `Delete ${r.display_name}`, running ? "Running - cancel it first, then delete it" : "Delete",
          () => deleteRuns([r]).then(ok => { if (ok) loadLibrary(); }), running)));
    tr.addEventListener("click", e => { if (!e.target.closest("a, button, input, td.sel")) location.hash = `#/runs/${r.id}`; });
    tbody.append(tr);
  }
  const del = $("#deleteSelected");
  del.hidden = L.selected.size === 0;
  del.textContent = `Delete selected (${L.selected.size})`;
  if (!d.runs.length) {
    tbody.append(el("tr", {}, el("td", { colspan: 6, class: "empty",
      text: L.month || L.year ? "No analyses were created in this period. Clear the filters to see all of them."
        : "No analyses yet. Start one under New analysis." })));
  }
  $("#libTable").replaceChildren(thead, tbody);
}

/* ------------------------------------------------------------------ rename / delete */
const ICONS = {
  rename: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M4 20h4L19 9l-4-4L4 16v4z"/><path d="M13.5 6.5l4 4"/></svg>',
  delete: '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 7h14M10 7V4h4v3M7 7l1 13h8l1-13"/></svg>',
};
function iconButton(icon, label, title, onclick, disabled = false) {
  const b = el("button", { type: "button", class: `icon-btn row-btn ${icon}`, "aria-label": label, title });
  b.innerHTML = ICONS[icon];
  b.disabled = disabled;
  b.addEventListener("click", e => { e.stopPropagation(); onclick(); });
  return b;
}

/* A question in a popup. With `input` it has a text box; `onOk(value)` runs when the user confirms
   and may throw: its message is shown and the popup stays open. Without `onOk` it is a message with
   an OK button. Resolves to onOk's result (true by default), or null when cancelled / closed. */
function ask({ title, message = [], input = null, okText = "OK", danger = false, onOk = null }) {
  const d = $("#askDialog"), form = $("#askForm"), inp = $("#askInput"), ok = $("#askOk");
  const cancel = $("#askCancel"), err = $("#askError");
  if (d.open) d.close();
  $("#askTitle").textContent = title;
  $("#askMsg").replaceChildren(...[].concat(message).map(m => (typeof m === "string" ? el("p", { text: m }) : m)));
  inp.hidden = input === null;
  inp.value = input === null ? "" : input;
  err.hidden = true;
  ok.textContent = okText;
  ok.classList.toggle("danger-fill", danger);
  ok.disabled = false;
  cancel.hidden = !onOk;
  return new Promise(resolve => {
    let settled = false;
    const finish = value => {
      if (settled) return;
      settled = true;
      form.onsubmit = null; cancel.onclick = null; d.onclose = null;
      if (d.open) d.close();
      resolve(value);
    };
    form.onsubmit = async e => {
      e.preventDefault();
      if (!onOk) { finish(true); return; }
      ok.disabled = true;
      err.hidden = true;
      try {
        const v = await onOk(inp.value);
        finish(v === undefined ? true : v);
      } catch (ex) {
        err.textContent = ex.message;
        err.hidden = false;
        ok.disabled = false;
        if (!inp.hidden) inp.focus();
      }
    };
    cancel.onclick = () => finish(null);
    d.onclose = () => finish(null);              // Esc
    d.showModal();
    if (inp.hidden) ok.focus(); else { inp.focus(); inp.select(); }
  });
}

function renameRun(run) {
  return ask({
    title: "Rename analysis",
    message: run.name ? [] : [`It has no name yet; its ID is ${run.id}.`],
    input: run.name || "", okText: "Save",
    onOk: async value => {
      if (!value.trim()) throw new Error("Type a name.");
      await getJSON(`/api/runs/${run.id}`, { method: "PATCH", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ name: value.trim() }) });
      return true;
    },
  });
}

/* Delete one or several analyses (not running ones) after a confirmation. Resolves to true when
   something was deleted. */
async function deleteRuns(runs, beforeDelete = null) {
  runs = runs.filter(r => r.status !== "running");
  if (!runs.length) return false;
  const one = runs.length === 1;
  const names = runs.slice(0, 6).map(r => el("li", { text: r.display_name }));
  if (runs.length > 6) names.push(el("li", { text: `and ${runs.length - 6} more` }));
  const queued = runs.filter(r => r.status === "queued").length;
  const result = await ask({
    title: one ? `Delete "${runs[0].display_name}"?` : `Delete ${runs.length} analyses?`,
    message: [
      ...(one ? [] : [el("ul", { class: "ask-list" }, ...names)]),
      `${one ? "Its" : "Their"} input files (videos and gaze data) and all ${one ? "its" : "their"} results are deleted from this computer. This can't be undone.`,
      ...(queued ? [`${queued === 1 && one ? "It is" : `${queued} of them ${queued === 1 ? "is" : "are"}`} waiting in the queue and will not start.`] : []),
    ],
    okText: one ? "Delete" : `Delete ${runs.length}`, danger: true,
    onOk: async () => {
      if (beforeDelete) beforeDelete();
      return getJSON("/api/runs/delete", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ids: runs.map(r => r.id) }) });
    },
  });
  if (!result) return false;
  const mine = myRuns();
  for (const id of result.deleted) { delete mine[id]; state.active.ids.delete(id); state.lib.selected.delete(id); }
  saveMyRuns(mine);
  dismissNotices(result.deleted);
  if (result.deleted.includes(state.run.id)) state.run = { id: null, data: null, timer: null, filesSig: "", resultFor: null, token: 0 };
  const notes = [...result.skipped.map(s => `${(runs.find(r => r.id === s.id) || {}).display_name || s.id}: ${s.error}`),
    ...result.warnings];
  if (notes.length) {
    await ask({ title: result.deleted.length ? `Deleted ${result.deleted.length} of ${runs.length}` : "Nothing was deleted",
      message: notes });
  }
  pollActive();
  return result.deleted.length > 0;
}

async function deleteThisRun() {
  const d = state.run.data;
  if (!d || d.status === "running") return;
  let released = false;
  const release = () => {          // let go of the videos first, so their files can be removed
    released = true;
    stopRunPoll();
    for (const v of [$("#reviewVideo"), ...$$("#origVideos video")]) { v.pause(); v.removeAttribute("src"); v.load(); }
  };
  if (await deleteRuns([d], release)) {
    state.run = { id: null, data: null, timer: null, filesSig: "", resultFor: null, token: 0 };
    location.hash = "#/library";
  } else if (released && state.run.data === d) {   // not deleted after all: show the videos again
    state.run.filesSig = "";
    state.run.resultFor = null;
    loadRun();
  }
}

/* ------------------------------------------------------------------ one run */
function stopRunPoll() { clearTimeout(state.run.timer); state.run.timer = null; }

function openRun(id) {
  showView("run");
  if (state.run.id !== id) {
    state.run = { id, data: null, timer: null, filesSig: "", resultFor: null, token: 0 };
    $("#runTitle").textContent = "Loading...";
    $("#runMeta").replaceChildren();
    $("#savedTo").textContent = "";
    for (const s of ["#runProgress", "#runError", "#resultsBlock"]) $(s).hidden = true;
    $("#origVideos").replaceChildren();
    $("#runFiles").replaceChildren();
    $("#dlExcel").hidden = true;
    $("#dlVideo").hidden = true;
    $("#cancelBtn").hidden = true;
    buildStageList();
  }
  loadRun();
}

async function loadRun() {
  stopRunPoll();
  const R = state.run, id = R.id;
  const token = ++R.token;
  let d;
  try { d = await getJSON(`/api/runs/${id}`); } catch (e) {
    if (token !== R.token) return;
    $("#runTitle").textContent = "Analysis not found";
    $("#runMeta").textContent = e.message;
    return;
  }
  if (token !== R.token || state.view !== "run" || R.id !== id) return;
  R.data = d;
  renderRunHeader(d);
  const sig = d.files.map(f => f.id).join(",");
  if (sig !== R.filesSig) {
    R.filesSig = sig;
    renderRunFiles(d);
    renderVideoSegments(d);
  }
  const active = d.status === "queued" || d.status === "running";
  $("#runProgress").hidden = !active;
  $("#runError").hidden = d.status !== "failed";
  $("#resultsBlock").hidden = d.status !== "completed" || !d.result;
  if (active) {
    renderProgress(d);
    R.timer = setTimeout(loadRun, 1000);
  } else if (d.status === "completed" && d.result && R.resultFor !== id) {
    R.resultFor = id;
    showResults(d.result);
  } else if (d.status === "failed") {
    $("#errMessage").textContent = d.error || "Unknown error.";
    const log = d.files.find(f => f.kind === "log");
    $("#errLog").textContent = "";
    if (log) fetch(log.inline_url).then(r => r.text()).then(t => { if (state.run.id === id) $("#errLog").textContent = t; }).catch(() => {});
  }
}

function renderRunHeader(d) {
  $("#runTitle").textContent = d.display_name;
  const meta = $("#runMeta");
  const bits = [statusBadge(d.status), el("span", { text: `Created ${fmtDateTime(d.created_at)}` })];
  if (d.finished_at && d.started_at) {
    const s = (new Date(d.finished_at) - new Date(d.started_at)) / 1000;
    if (isFinite(s) && s >= 0) bits.push(el("span", { text: `processing time ${fmtSec(s)}` }));
  }
  if (d.objects && d.objects.length) bits.push(el("span", { text: `objects: ${d.objects.join(", ")}` }));
  meta.replaceChildren(...bits.flatMap((b, i) => (i ? [el("span", { class: "dot-sep", text: "·" }), b] : [b])));
  const byKind = Object.fromEntries(d.files.map(f => [f.kind, f]));
  const xl = byKind.excel, rv = byKind.review_video;
  $("#dlExcel").hidden = !xl;
  if (xl) { $("#dlExcel").href = xl.url; $("#dlExcel").setAttribute("download", xl.name); }
  $("#dlVideo").hidden = !rv;
  if (rv) { $("#dlVideo").href = rv.url; $("#dlVideo").setAttribute("download", rv.name); }
  const active = d.status === "queued" || d.status === "running";
  const cancelling = active && d.progress && d.progress.cancelling;
  $("#deleteBtn").disabled = d.status === "running";
  $("#deleteBtn").title = d.status === "running" ? "A running analysis can't be deleted - cancel it first" : "Delete this analysis and its files";
  $("#cancelBtn").hidden = !active;
  $("#cancelBtn").disabled = !!cancelling;
  $("#cancelBtn").textContent = cancelling ? "Cancelling..." : "Cancel analysis";
  $("#savedTo").textContent = d.folder ? `Stored in: ${d.folder}` : "";
}

function renderRunFiles(d) {
  const row = f => el("div", { class: "file-line" },
    el("div", { class: "file-meta" },
      el("div", { class: "file-label", text: f.label }),
      el("div", { class: "file-name", text: f.name, title: f.name })),
    el("span", { class: "file-size", text: f.size ? fmtBytes(f.size) : "" }),
    el("a", { class: "btn-secondary small-btn", href: f.url, download: f.name, text: "Download" }));
  const group = (title, files, empty) => el("div", { class: "file-group" },
    el("div", { class: "sb-title", text: title }),
    ...(files.length ? files.map(row) : [el("p", { class: "muted small", text: empty })]));
  const inputs = d.files.filter(f => f.role === "input");
  const outputs = d.files.filter(f => f.role === "output");
  $("#runFiles").replaceChildren(
    group("Inputs", inputs, "No input files were stored."),
    group("Outputs", outputs, d.status === "completed" ? "No output files." : "The outputs appear here when the analysis has finished."));
}

function renderVideoSegments(d) {
  const box = $("#origVideos");
  const byKind = Object.fromEntries(d.files.map(f => [f.kind, f]));
  const sync = d.sync_used || {};
  const ranges = {
    pov_video: [sync.ego_start, sync.ego_end],
    room_video: [sync.room_start, sync.room_end],
    room2_video: sync.room2 ? [sync.room2.room_start, sync.room2.room_end] : null,
  };
  const segmentUrl = (url, range) => {
    if (!range || !range.every(Number.isFinite) || range[1] <= range[0]) return url;
    return `${url}#t=${Math.max(0, range[0]).toFixed(3)},${range[1].toFixed(3)}`;
  };
  const kinds = [["pov_video", "pov_preview", "POV / eye-tracking video", "ego"], ["room_video", "room_preview", "Room video", "room"]];
  if (byKind.room2_video) kinds.push(["room2_video", "room2_preview", "Room video 2", "room2"]);
  box.classList.toggle("three", kinds.length === 3);
  const cells = kinds.map(([k, pk, title, cls]) => {
    const f = byKind[k];
    const tag = { ego: "POV", room: "ROOM", room2: "ROOM 2" }[cls];
    const cell = el("div", { class: "orig-cell" }, el("div", { class: "orig-title" }, el("span", { class: `vtag-inline ${cls}`, text: tag }), el("span", { text: f ? f.name : title })));
    if (!f) { cell.append(el("p", { class: "muted small", text: "Not stored." })); return cell; }
    const video = el("video", { controls: "", preload: "metadata", playsinline: "" });
    const msg = el("p", { class: "muted small", hidden: "" });
    let triedPreview = false;
    const range = ranges[k];
    video.addEventListener("error", () => {
      if (byKind[pk] && !triedPreview) { triedPreview = true; video.src = segmentUrl(byKind[pk].inline_url, range); return; }
      video.hidden = true;
      msg.hidden = false;
      msg.replaceChildren("This video format can't be played in the browser. ", el("a", { href: f.url, download: f.name, text: "Download it" }), " to watch it.");
    });
    video.src = segmentUrl(f.inline_url, range);
    cell.append(video, msg);
    return cell;
  });
  box.replaceChildren(...cells);
}

function buildStageList() {
  const list = $("#stageList");
  list.replaceChildren(...(state.config.stages || []).map(s =>
    el("li", { "data-id": s.id }, el("span", { class: "dot" }), el("span", { text: s.label }), el("span", { class: "sub" }))));
}

function renderProgress(d) {
  const s = d.progress || {};
  const queued = d.status === "queued";
  const p = Math.max(0, Math.min(100, Math.round(100 * (s.overall || 0))));
  $("#progTitle").textContent = queued ? "Waiting in the queue..." : "Analysing this session...";
  $("#progBar").style.width = `${p}%`;
  const progressBar = $("#progBar").parentElement;
  progressBar.setAttribute("aria-valuenow", String(p));
  progressBar.setAttribute("aria-valuetext", queued ? "Waiting in the queue" : `${p}% complete`);
  $("#progPct").textContent = queued ? "" : `${p}%`;
  $("#progMessage").textContent = s.message || "";
  $("#progEta").textContent = queued ? "" : fmtEta(s.eta_s);
  const ids = (state.config.stages || []).map(x => x.id);
  const cur = ids.indexOf(s.stage);
  $$("#stageList li").forEach((li, i) => {
    li.classList.toggle("done", !queued && cur >= 0 && i < cur);
    li.classList.toggle("active", !queued && i === cur);
    const sub = $(".sub", li);
    sub.textContent = i === cur ? `${Math.round(100 * (s.stage_frac || 0))}%` : "";
  });
  const box = $("#logBox");
  const atBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 30;
  box.textContent = (s.logs || []).join("\n");
  if (atBottom) box.scrollTop = box.scrollHeight;
}

async function cancelRun() {
  const id = state.run.id;
  if (!id) return;
  $("#cancelBtn").disabled = true;
  $("#cancelBtn").textContent = "Cancelling...";
  await fetch(`/api/runs/${id}/cancel`, { method: "POST" }).catch(() => {});
  loadRun();
  pollActive();
}

async function openFolder() {
  const id = state.run.id;
  if (!id) return;
  const r = await (await fetch(`/api/runs/${id}/open-folder`, { method: "POST" })).json().catch(() => ({}));
  if (!r.ok && r.path) $("#savedTo").textContent = `Run folder: ${r.path}`;
}

/* ------------------------------------------------------------------ results */
function showResults(r) {
  state.result = r;
  const m = r.metrics;

  // warnings
  const w = $("#warnings");
  w.replaceChildren();
  if (r.warnings && r.warnings.length) {
    w.append(el("div", { class: "callout" }, el("b", { text: "Please check" }),
      el("ul", {}, ...r.warnings.map(x => el("li", { text: x })))));
  }
  const views = r.views || [];
  $("#reviewHelp").textContent = views.length > 1
    ? "Room cameras 1 and 2 (left) and eye-tracking camera (right) with the detected objects, hands and gaze point."
    : "Room camera (left) and eye-tracking camera (right) with the detected objects, hands and gaze point.";

  // stat tiles
  const sync = r.sync;
  const sgn = o => (o >= 0 ? "+" : "");
  const room2 = views.length > 1 ? views[1] : null;
  const extra = room2 ? ` (room 2: ${sgn(room2.offset_s)}${room2.offset_s.toFixed(sync.method === "segments" ? 3 : 2)} s)` : "";
  const syncTxt = (sync.method === "audio" ? `Videos synced from sound: ${sgn(sync.offset_s)}${sync.offset_s.toFixed(2)} s`
    : sync.method === "segments" ? `Confirmed sync: ${sgn(sync.offset_s)}${sync.offset_s.toFixed(3)} s`
    : sync.method === "manual" ? `Manual offset ${sync.offset_s.toFixed(2)} s` : "No sync offset applied") + extra;
  const hero = el("div", { class: "stat hero" },
    el("div", { class: "label", text: "Looking at the object being played with" }),
    el("div", { class: "value", text: pct(m.looking_at_played_pct) }),
    el("div", { class: "detail", text: m.looking_at_played_pct === null ? "No play with gaze data was found"
      : `of play time with gaze data (${fmtSec(m.looking_at_played_time_s)})` }),
    el("div", { class: "meter" }, el("div", { style: `width:${m.looking_at_played_pct || 0}%` })));
  const tile = (label, value, detail) => el("div", { class: "stat" },
    el("div", { class: "label", text: label }), el("div", { class: "value", text: value }), el("div", { class: "detail", text: detail }));
  $("#stats").replaceChildren(hero,
    tile("Time playing with objects", fmtSec(m.playing_time_s), `${pct(m.playing_pct)} of the session`),
    tile("Play bouts", String(m.play_bouts), m.play_bouts ? `mean ${fmtSec(m.mean_bout_s)} | ${pct(m.bouts_with_look_pct)} include a look` : "no play detected"),
    tile("Valid gaze data", pct(m.gaze_valid_pct), syncTxt));

  // video
  const video = $("#reviewVideo");
  if (r.downloads.video) {
    $("#videoCard").hidden = false;
    video.src = `${r.downloads.video}?inline=1`;
    video.ontimeupdate = () => movePlayhead(r.t_start + video.currentTime);
  } else {
    $("#videoCard").hidden = true;
    video.removeAttribute("src");
  }

  renderTimeline();
  renderObjectTable();
  renderBouts();
  renderPlaySections();
}

function colorFor(label) {
  const r = state.result;
  if (r.colors[label]) return r.colors[label];
  if (NON_OBJECT_FILL[label]) return NON_OBJECT_FILL[label];
  if (label && label.includes(" + ")) return r.colors[label.split(" + ")[0]] || "#8a97ab";
  return "#8a97ab";
}

function findSeg(segs, t) {
  let lo = 0, hi = segs.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (segs[mid].end <= t) lo = mid + 1;
    else if (segs[mid].start > t) hi = mid - 1;
    else return segs[mid];
  }
  return null;
}

const TL = { laneH: 34, gap: 8, top: 6, axisH: 24 };

function renderTimeline() {
  const r = state.result;
  if (!r) return;
  const scroll = $("#tlScroll");
  const svg = $("#timelineSvg");
  const viewW = scroll.clientWidth;
  if (!viewW) { state.tl = null; return; }   // hidden: drawn when it is shown
  const W = Math.max(300, viewW) * state.zoom;
  const H = TL.top + 3 * (TL.laneH + TL.gap) + TL.axisH;
  svg.setAttribute("width", W);
  svg.setAttribute("height", H);
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.replaceChildren();
  const t0 = r.t_start, t1 = r.t_end;
  const x = t => 1 + (t - t0) / (t1 - t0) * (W - 2);
  state.tl = { W, x, t0, t1, viewW };

  const defs = svgEl("defs");
  const pat = svgEl("pattern", { id: "hatch", width: 5, height: 5, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)" });
  pat.append(svgEl("rect", { width: 5, height: 5, fill: "#eef3f9" }), svgEl("rect", { width: 2, height: 5, fill: "#c3d1e3" }));
  defs.append(pat);
  svg.append(defs);

  const lanes = [
    { segs: r.segments.interaction, fill: s => colorFor(s.label) },
    { segs: r.segments.gaze, fill: s => colorFor(s.label) },
    { segs: r.segments.match, fill: s => MATCH_FILL[s.label] || null },
  ];
  lanes.forEach((lane, i) => {
    const y = TL.top + i * (TL.laneH + TL.gap);
    svg.append(svgEl("rect", { x: 0, y, width: W, height: TL.laneH, rx: 6, fill: "#f4f7fb" }));
    const g = svgEl("g");
    for (const s of lane.segs) {
      const f = lane.fill(s);
      if (!f) continue;
      const x1 = x(s.start), x2 = x(s.end), w = x2 - x1;
      const inset = w > 4 ? 1 : 0;  // 2px surface gap between neighbouring segments
      g.append(svgEl("rect", { x: x1 + inset, y, width: Math.max(0.8, w - 2 * inset), height: TL.laneH,
        rx: w > 8 ? 3 : 0, fill: f }));
    }
    svg.append(g);
  });

  // time axis
  const axisY = TL.top + 3 * (TL.laneH + TL.gap) - 2;
  const span = t1 - t0;
  const steps = [5, 10, 15, 30, 60, 120, 300, 600, 900, 1800];
  const step = steps.find(s => (s / span) * W >= 80) || 1800;
  const first = Math.ceil(t0 / step) * step;
  const axis = svgEl("g", { "font-size": 11, fill: "#6f7f98", "font-family": "inherit" });
  for (let t = first; t <= t1 + 1e-6; t += step) {
    const xx = x(t);
    axis.append(svgEl("line", { x1: xx, x2: xx, y1: axisY, y2: axisY + 5, stroke: "#c3d1e3" }));
    const label = svgEl("text", { x: xx, y: axisY + 17, "text-anchor": xx < 20 ? "start" : xx > W - 20 ? "end" : "middle" });
    label.textContent = fmtClock(t, 0);
    axis.append(label);
  }
  svg.append(axis);

  // crosshair + playhead
  const ch = svgEl("line", { id: "crosshair", y1: 0, y2: axisY, stroke: "#0b1b33", "stroke-width": 1, opacity: 0 });
  const ph = svgEl("line", { id: "playhead", y1: 0, y2: axisY, stroke: "#17181a", "stroke-width": 2, opacity: 0 });
  svg.append(ph, ch);

  svg.onpointermove = e => hoverTimeline(e);
  svg.onpointerleave = () => { $("#tooltip").hidden = true; ch.setAttribute("opacity", 0); };
  svg.onclick = e => {
    const t = timeAt(e);
    seekVideo(t);
  };
  renderLegend();
  const video = $("#reviewVideo");
  if (video.src) movePlayhead(r.t_start + (video.currentTime || 0));
}

function timeAt(e) {
  const { W, t0, t1 } = state.tl;
  const rect = $("#timelineSvg").getBoundingClientRect();
  const px = Math.min(Math.max(0, e.clientX - rect.left), W);
  return t0 + (px / W) * (t1 - t0);
}

function hoverTimeline(e) {
  const r = state.result;
  const t = timeAt(e);
  const ch = $("#crosshair");
  ch.setAttribute("x1", state.tl.x(t));
  ch.setAttribute("x2", state.tl.x(t));
  ch.setAttribute("opacity", 0.5);
  const si = findSeg(r.segments.interaction, t), sg = findSeg(r.segments.gaze, t), sm = findSeg(r.segments.match, t);
  const tip = $("#tooltip");
  const row = (name, seg) => {
    const col = seg ? colorFor(seg.label) : "#ccc";
    return el("div", { class: "row" },
      el("span", { class: "key", style: `background:${col.startsWith("url") ? "#c3d1e3" : col}` }),
      el("span", { class: "v", text: seg ? seg.label : "-" }),
      el("span", { class: "n", text: name }));
  };
  const match = sm ? sm.label : "n/a";
  const pill = el("span", { class: `pill ${match === "Yes" ? "yes" : match === "No" ? "no" : "na"}`,
    text: match === "Yes" ? "Looking at the played object" : match === "No" ? "Looking elsewhere" : "Not applicable" });
  tip.replaceChildren(el("div", { class: "t", text: fmtClock(t) }), row("playing with", si), row("looking at", sg),
    el("div", { style: "margin-top:8px" }, pill));
  tip.hidden = false;
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  let left = e.clientX + 14, top = e.clientY + 14;
  if (left + tw > window.innerWidth - 8) left = e.clientX - tw - 14;
  if (top + th > window.innerHeight - 8) top = e.clientY - th - 14;
  tip.style.left = `${left}px`;
  tip.style.top = `${top}px`;
}

function movePlayhead(t) {
  const ph = $("#playhead");
  if (!ph || !state.tl) return;
  const xx = state.tl.x(t);
  ph.setAttribute("x1", xx);
  ph.setAttribute("x2", xx);
  ph.setAttribute("opacity", 0.9);
  const scroll = $("#tlScroll");
  if (state.zoom > 1 && (xx < scroll.scrollLeft || xx > scroll.scrollLeft + scroll.clientWidth)) {
    scroll.scrollLeft = Math.max(0, xx - scroll.clientWidth / 3);
  }
}

function seekVideo(t) {
  const r = state.result, video = $("#reviewVideo");
  movePlayhead(t);
  if (!r.downloads.video) return;
  const target = Math.max(0, t - r.t_start);
  const go = () => { video.currentTime = target; };
  if (video.readyState >= 1) go(); else video.addEventListener("loadedmetadata", go, { once: true });
}

function renderLegend() {
  const r = state.result;
  const used = new Set();
  for (const s of [...r.segments.interaction, ...r.segments.gaze]) for (const p of s.label.split(" + ")) used.add(p);
  const item = (label, fill, hatch = false) => el("span", { class: "item" },
    el("span", { class: `sw${hatch ? " hatch" : ""}`, style: hatch ? "" : `background:${fill}` }), el("span", { text: label }));
  const items = Object.keys(r.colors).filter(k => used.has(k)).map(k => item(k, r.colors[k]));
  $("#legend").replaceChildren(...items, el("span", { class: "sep" }),
    item("No object (hands free / gaze elsewhere)", NEUTRAL), item("No data (hands hidden / no gaze / gaze outside camera view)", "", true),
    el("span", { class: "sep" }), item("Looking at the played object", MATCH_FILL.Yes), item("Looking elsewhere", MATCH_FILL.No));
}

function renderObjectTable() {
  const r = state.result;
  const rows = r.per_object.filter(o => o["Play Time (s)"] > 0 || o["Total Gaze Time (s)"] > 0);
  const max = Math.max(1, ...rows.map(o => o["Play Time (s)"]));
  const thead = el("thead", {}, el("tr", {},
    el("th", { text: "Object" }), el("th", { text: "Play time" }), el("th", { class: "num", text: "Played" }),
    el("th", { class: "num", text: "Looked while playing" }), el("th", { class: "num", text: "Total gaze" })));
  const tbody = el("tbody");
  for (const o of rows) {
    const play = o["Play Time (s)"], look = o["Looking-While-Playing Time (s)"];
    const lookPct = o["% of Play Time Looking at It"];
    tbody.append(el("tr", {},
      el("td", {}, el("span", { class: "objname" },
        el("span", { class: "sw", style: `background:${r.colors[o.Object] || "#8a97ab"}` }), el("span", { text: o.Object }))),
      el("td", {}, el("div", { class: "minibar", title: `${play.toFixed(1)} s played, ${look.toFixed(1)} s of it looking` },
        el("div", { class: "play", style: `width:${100 * play / max}%` }),
        el("div", { class: "look", style: `width:${100 * look / max}%` }))),
      el("td", { class: "num", text: fmtSec(play) }),
      el("td", { class: "num", text: fmtSec(look), title: lookPct === null ? "" : `${Math.round(lookPct)}% of the play time with gaze data` }),
      el("td", { class: "num", text: fmtSec(o["Total Gaze Time (s)"]) })));
  }
  if (!rows.length) tbody.append(el("tr", {}, el("td", { colspan: 5, text: "No objects were played with or looked at." })));
  $("#objTable").replaceChildren(thead, tbody);
  const key = (label, color) => el("span", { class: "item" }, el("span", { class: "sw", style: `background:${color}` }), el("span", { text: label }));
  $("#objLegend").replaceChildren(key("Play time", "#a5d8fb"), key("Looking at it while playing", "#0b57c9"));
}

function renderBouts() {
  const r = state.result;
  const thead = el("thead", {}, el("tr", {},
    ...["#", "Start", "Duration", "Played with", "Looking at it", "Looked?", "Also looked at"]
      .map((h, i) => el("th", { class: [0, 2, 4].includes(i) ? "num" : "", text: h }))));
  const tbody = el("tbody");
  for (const b of r.bouts) {
    const looked = b["Looked at It?"];
    const tr = el("tr", { title: "Click to jump the review video here" },
      el("td", { class: "num", text: b.Bout }),
      el("td", { text: b.Start.slice(0, 10) }),
      el("td", { class: "num", text: fmtSec(b["Duration (s)"]) }),
      el("td", {}, el("span", { class: "objname" },
        el("span", { class: "sw", style: `background:${colorFor(b["Object(s) Played With"])}` }),
        el("span", { text: b["Object(s) Played With"] }))),
      el("td", { class: "num", text: b["% Time Looking at It"] === null ? "-" : `${Math.round(b["% Time Looking at It"])}%` }),
      el("td", {}, el("span", { class: `pill ${looked === "Yes" ? "yes" : looked === "No" ? "no" : "na"}`, text: looked })),
      el("td", { text: b["Other Things Looked At"] || "" }));
    tr.addEventListener("click", () => {
      seekVideo(b["Start (s)"]);
      $("#videoCard").scrollIntoView({ behavior: "smooth", block: "center" });
    });
    tbody.append(tr);
  }
  if (!r.bouts.length) tbody.append(el("tr", {}, el("td", { colspan: 7, text: "No play bouts detected." })));
  $("#boutTable").replaceChildren(thead, tbody);
}

/* Play sections by object: one row group per object, spanning its play sections; each section
   spans the things the child looked at instead (with seconds) and its gaze in / out counts. */
function renderPlaySections() {
  const r = state.result;
  const data = r.play_sections || [];
  const thead = el("thead", {}, el("tr", {},
    el("th", { text: "Object" }), el("th", { text: "Play section" }), el("th", { text: "Also looked at" }),
    el("th", { class: "num", text: "Seconds" }), el("th", { class: "num", text: "Gaze in / out of the object" })));
  const tbody = el("tbody");
  const chip = label => el("span", { class: "objname" },
    el("span", { class: "sw", style: `background:${colorFor(label)}` }), el("span", { text: label }));
  for (const o of data) {
    const span = o.sections.reduce((n, s) => n + Math.max(1, s.looked_at.length), 0);
    o.sections.forEach((s, si) => {
      const n = Math.max(1, s.looked_at.length);
      for (let k = 0; k < n; k++) {
        const tr = el("tr", { class: [si === 0 && k === 0 ? "obj-first" : "", k === 0 ? "sec-first" : ""].join(" ").trim() });
        if (si === 0 && k === 0) tr.append(el("td", { class: "obj-cell", rowspan: span }, chip(o.object)));
        if (k === 0) {
          const cell = el("td", { class: "sec-cell", rowspan: n, title: "Click to jump the review video here" },
            el("div", { class: "sec-time", text: `${s.start.slice(0, 10)} – ${s.end.slice(0, 10)}` }),
            el("div", { class: "muted small", text: fmtSec(s.duration_s) + (s.with.length ? ` · together with ${s.with.join(", ")}` : "") }));
          cell.addEventListener("click", () => {
            seekVideo(s.start_s);
            $("#videoCard").scrollIntoView({ behavior: "smooth", block: "center" });
          });
          tr.append(cell);
        }
        const la = s.looked_at[k];
        const noGaze = !s.gaze_in && !s.gaze_out;
        tr.append(
          el("td", {}, la ? chip(la.label) : el("span", { class: "muted", text: noGaze ? "No gaze data" : "Nothing else" })),
          el("td", { class: "num", text: la ? fmtSec(la.seconds) : "" }));
        if (k === 0) tr.append(el("td", { class: "num io-cell", rowspan: n, text: noGaze ? "-" : `${s.gaze_in} in · ${s.gaze_out} out` }));
        tbody.append(tr);
      }
    });
  }
  if (!data.length) tbody.append(el("tr", {}, el("td", { colspan: 5, class: "empty", text: "No object was played with." })));
  $("#sectionTable").replaceChildren(thead, tbody);
}


init();
