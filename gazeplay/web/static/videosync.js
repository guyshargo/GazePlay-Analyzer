"use strict";
/* Video boxes, linked timelines and synchronisation.

   Videos: the POV / eye-tracking video ("ego"), the room video ("room") and an optional second room
   video ("room2", another camera angle). An analysis needs the POV video and at least one room video.

   Single source of truth (so the timelines can never disagree):
       offset of each room video   that room video's time = eye-tracking time + its offset
       egoStart, egoEnd            the analysed part on the eye-tracking clock
   The markers of every room video are always derived: start = egoStart + its offset, end = egoEnd +
   its offset. Moving a marker on any timeline therefore moves its partners on the other timelines.
   The analysed part has to lie inside every video.

   Workflow: the POV video and a room video uploaded -> automatic audio sync of that pair starts in
   the background (once per pair; each room video is synchronised with the POV video on its own) ->
   timelines become active -> user fine-tunes the markers, or aligns a room video by eye ("Move the
   videos separately", then "Use the current frames as the same moment") -> Confirm locks the
   settings (Edit unlocks them). Manual changes never restart the audio sync, and the analysis receives only the
   confirmed values. Adding, replacing or removing a video asks for a new confirmation; the other
   videos keep their offsets. */
(function () {
  const KINDS = ["ego", "room", "room2"];
  const ROOMS = ["room", "room2"];
  const NAMES = { ego: "eye-tracking video", room: "room video", room2: "room video 2" };
  const TAGS = { ego: "POV", room: "ROOM", room2: "ROOM 2" };
  const COLORS = { ego: "#2a78d6", room: "#1baf7a", room2: "#6250d6" };
  const MIN_LEN = 1.0;     // shortest analysable part (s)
  const N_THUMBS = 14;

  const newRoom = () => ({
    key: null,              // "egoId|roomId" of the pair the state below belongs to
    sync: "none",           // none (no video) | running (audio sync) | ready
    step: "", progress: 0,
    audio: null,            // {available, offset, confidence, message}
    offset: 0, poll: null,
  });

  const VS = {
    egoId: null,
    rooms: { room: newRoom(), room2: newRoom() },
    status: "waiting",      // overall: waiting (videos missing) | running (an audio sync) | ready
    egoStart: 0, egoEnd: 0,
    placed: false,          // markers placed (after the first room video was synchronised)
    fit: null,              // the range {lo, hi} the markers were last fitted to
    locked: false,          // true once confirmed (until Edit)
    confirmed: null,        // last confirmed settings, sent to the analysis
    confirmedFor: null,     // upload ids they belong to
    separate: false,        // "move the videos separately" (align by eye)
    dur: { ego: 0, room: 0, room2: 0 }, fps: { ego: 25, room: 25, room2: 25 },
    vids: {}, stages: {}, tls: {}, thumbs: {}, waves: {}, waveFor: {}, srcId: {},
    raf: null, errorMsg: { room: "", room2: "" },
  };

  /* ---------------------------------------------------------------- helpers */
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const r3 = v => Math.round(v * 1000) / 1000;
  const present = () => ROOMS.filter(v => state.files[v]);
  const readyRooms = () => ROOMS.filter(v => state.files[v] && VS.rooms[v].sync === "ready");
  const off = v => (v === "ego" ? 0 : VS.rooms[v].offset);
  const baseReady = () => !!state.files.ego && readyRooms().length > 0;   // timelines usable
  const viewReady = v => baseReady() && !!state.files[v] && (v === "ego" || VS.rooms[v].sync === "ready");
  const active = () => baseReady() && !VS.locked;                         // settings can be changed
  const segOf = v => [VS.egoStart + off(v), VS.egoEnd + off(v)];
  const toEgo = (v, t) => t - off(v);
  function computeStatus() {
    if (!state.files.ego || !present().length) return "waiting";
    return present().every(v => VS.rooms[v].sync === "ready") ? "ready" : "running";
  }
  function fmtTC(t) {
    const neg = t < 0;
    t = Math.round(Math.abs(t) * 100) / 100;
    const h = Math.floor(t / 3600), m = Math.floor((t % 3600) / 60), s = t - h * 3600 - m * 60;
    const ss = s.toFixed(2).padStart(5, "0");
    return (neg ? "-" : "") + (h ? `${h}:${String(m).padStart(2, "0")}:${ss}` : `${String(m).padStart(2, "0")}:${ss}`);
  }
  function parseTC(str) {
    str = String(str).trim().replace(",", ".");
    if (!str) return NaN;
    const parts = str.split(":").map(Number);
    if (parts.some(p => isNaN(p))) return NaN;
    return parts.reduce((acc, p) => acc * 60 + p, 0);
  }
  const fmtOff = o => `${o >= 0 ? "+" : "−"}${Math.abs(o).toFixed(3)}`;
  function fmtLen(s) {
    if (s < 60) return `${s.toFixed(1)} s`;
    const m = Math.floor(s / 60);
    return `${m} min ${(s - m * 60).toFixed(1)} s`;
  }
  /* Valid eye-tracking range: inside the POV video and every synchronised room video. `over` gives
     offsets to try instead of the current ones (and includes those rooms even before they are ready). */
  function bounds(over = {}) {
    let lo = 0, hi = VS.dur.ego;
    for (const v of new Set([...readyRooms(), ...Object.keys(over)])) {
      const o = v in over ? over[v] : off(v);
      lo = Math.max(lo, -o);
      hi = Math.min(hi, VS.dur[v] - o);
    }
    return { lo, hi };
  }
  const offsetIsValid = (v, o) => { const b = bounds({ [v]: o }); return b.hi - b.lo >= MIN_LEN; };
  const ids = () => Object.fromEntries(KINDS.map(k => [k, state.files[k] ? state.files[k].id : null]));
  const sameVideos = a => !!a && KINDS.every(k => a[k] === (state.files[k] ? state.files[k].id : null));

  /* ---------------------------------------------------------------- public API */
  const isConfirmed = () => !!VS.confirmed && VS.locked && computeStatus() === "ready" && sameVideos(VS.confirmedFor);
  window.VideoSync = {
    init, renderBox, onVideosChanged, isConfirmed,
    isSyncing: () => computeStatus() === "running",
    getConfirmed: () => (isConfirmed() ? JSON.parse(JSON.stringify(VS.confirmed)) : null),
    _state: VS,   // for tests / debugging
  };

  function init() {
    for (const v of KINDS) {
      buildStage(v);
      buildTimeline(v);
    }
    buildBar();
    let rt;
    window.addEventListener("resize", () => { clearTimeout(rt); rt = setTimeout(drawAll, 120); });
    document.addEventListener("keydown", onKey);
    render();
  }

  /* ---------------------------------------------------------------- video boxes */
  function buildStage(v) {
    const zone = $(`.drop[data-kind=${v}]`);
    const video = el("video", { preload: "auto", playsinline: "" });
    video.muted = v !== "ego";             // avoid an echo when the videos play together
    const stage = el("div", { class: "vstage", hidden: "" },
      video,
      el("span", { class: `vtag ${v}`, text: TAGS[v] }),
      el("span", { class: "vbadge" }),
      el("div", { class: "vmsg", hidden: "" }),
      el("div", { class: "vbar" },
        el("span", { class: "vname" }), el("span", { class: "vinfo" }),
        el("button", { type: "button", class: "vbtn vmute", title: "Sound on / off", "aria-label": "Sound on / off",
          onclick: e => { e.stopPropagation(); video.muted = !video.muted; renderStage(v); } }),
        el("button", { type: "button", class: "vbtn vremove", title: `Remove the ${NAMES[v]}`, "aria-label": `Remove the ${NAMES[v]}`,
          text: "×", onclick: e => { e.stopPropagation(); pauseAll(); removeFile(v); } })));
    zone.append(stage);
    VS.vids[v] = video;
    VS.stages[v] = stage;
    video.addEventListener("error", () => unsupported(v));
    video.addEventListener("loadedmetadata", () => { if (!video.videoWidth) unsupported(v); renderStage(v); });
    for (const ev of ["seeked", "timeupdate", "play", "pause"]) video.addEventListener(ev, () => { renderStage(v); renderTimeline(v); renderBar(); });
  }

  function renderBox(v) {
    if (!VS.stages[v]) return;
    const zone = $(`.drop[data-kind=${v}]`);
    const f = state.files[v];
    const stage = VS.stages[v];
    const video = VS.vids[v];
    zone.classList.toggle("has-video", !!f);
    $(".vdrop-empty", zone).hidden = !!f;
    stage.hidden = !f;
    if (!f) {
      if (VS.srcId[v]) { video.pause(); video.removeAttribute("src"); video.load(); VS.srcId[v] = null; }
      return;
    }
    if (VS.srcId[v] !== f.id) {
      VS.srcId[v] = f.id;
      video.dataset.proxy = "";
      showMsg(v, null);
      video.src = `/api/media/${f.id}`;
      video.load();
      $(".vname", stage).textContent = f.name;
      $(".vname", stage).title = f.name;
      $(".vinfo", stage).textContent = f.summary;
      VS.thumbs[v] = null;
      VS.waves[v] = null;
      VS.waveFor[v] = null;
      const img = new Image();
      img.onload = () => { if (VS.srcId[v] === f.id) { VS.thumbs[v] = img; drawStrip(v); } };
      img.src = `/api/thumbs/${f.id}?n=${N_THUMBS}`;
    }
    renderStage(v);
  }

  function unsupported(v) {
    const video = VS.vids[v], f = state.files[v];
    if (!f) return;
    if (video.dataset.proxy === "1") {
      showMsg(v, "This video can't be shown in the browser, even after conversion. Synchronisation still works from the sound.");
      return;
    }
    video.dataset.proxy = "1";
    const id = f.id;
    showMsg(v, "This video format can't be played in the browser. Preparing a preview copy...");
    fetch(`/api/proxy/${id}`, { method: "POST" }).then(() => {
      const timer = setInterval(async () => {
        if (!state.files[v] || state.files[v].id !== id) { clearInterval(timer); return; }
        const st = await (await fetch(`/api/proxy/${id}`)).json();
        if (st.state === "running") showMsg(v, `Preparing a preview copy for the browser... ${Math.round(100 * (st.progress || 0))}%`);
        else {
          clearInterval(timer);
          if (st.state === "done") { showMsg(v, null); video.src = `/api/media/${id}?proxy=1`; video.load(); }
          else showMsg(v, "Could not prepare a browser preview of this video. Synchronisation still works from the sound.");
        }
      }, 1000);
    });
  }
  function showMsg(v, text) {
    const m = $(".vmsg", VS.stages[v]);
    m.hidden = !text;
    m.textContent = text || "";
  }

  function renderStage(v) {
    const stage = VS.stages[v], video = VS.vids[v];
    if (!stage || stage.hidden) return;
    const mute = $(".vmute", stage);
    if (mute.dataset.state !== String(video.muted)) {
      mute.innerHTML = video.muted
        ? '<svg viewBox="0 0 24 24"><path d="M4 9h4l5-4v14l-5-4H4z"/><path d="M16.5 9.5l5 5m0-5l-5 5" stroke="currentColor" stroke-width="1.8"/></svg>'
        : '<svg viewBox="0 0 24 24"><path d="M4 9h4l5-4v14l-5-4H4z"/><path d="M16 8.5a5 5 0 010 7M18.5 6a8.5 8.5 0 010 12" stroke="currentColor" stroke-width="1.8" fill="none"/></svg>';
      mute.dataset.state = String(video.muted);
    }
    const badge = $(".vbadge", stage);
    const t = video.currentTime || 0;
    if (!viewReady(v)) { badge.textContent = fmtTC(t); badge.className = "vbadge"; return; }
    const [s, e] = segOf(v);
    const fr = 1 / VS.fps[v];
    // where the linked position wants this video to be (may be outside this video)
    const linked = v !== "ego" && !VS.separate;
    const want = linked ? VS.vids.ego.currentTime + off(v) : t;
    if (linked && (want < -fr || want > VS.dur[v] + fr)) {
      badge.textContent = `${NAMES[v].toUpperCase()} ${want < 0 ? "NOT STARTED YET" : "ENDED"}`;
      badge.className = "vbadge out";
    } else if (Math.abs(t - s) < fr * 0.6) { badge.textContent = `START  ${fmtTC(t)}`; badge.className = "vbadge mark"; }
    else if (Math.abs(t - e) < fr * 0.6) { badge.textContent = `END  ${fmtTC(t)}`; badge.className = "vbadge mark"; }
    else { badge.textContent = fmtTC(t); badge.className = t < s || t > e ? "vbadge dim" : "vbadge"; }
  }

  /* ---------------------------------------------------------------- timelines */
  function buildTimeline(v) {
    const wrap = $(`.tlwrap[data-v=${v}]`);
    const tl = el("div", { class: "tl is-disabled", "data-v": v, style: `--vc:${COLORS[v]}` },
      el("div", { class: "tl-track" },
        el("canvas", { class: "tl-film" }), el("canvas", { class: "tl-wave" }),
        el("div", { class: "tl-shade l" }), el("div", { class: "tl-shade r" }), el("div", { class: "tl-range" }),
        el("div", { class: "tl-mark s", tabindex: "0", role: "slider", "aria-label": `Analysis start in the ${NAMES[v]}`,
          title: "Analysis start - drag to move (the other videos' markers follow)" }, el("span", { class: "tl-flag", text: "START" })),
        el("div", { class: "tl-mark e", tabindex: "0", role: "slider", "aria-label": `Analysis end in the ${NAMES[v]}`,
          title: "Analysis end - drag to move (the other videos' markers follow)" }, el("span", { class: "tl-flag", text: "END" })),
        el("div", { class: "tl-head" }),
        el("div", { class: "tl-ph" }, el("span", { class: "spin" }), el("span", { class: "tl-ph-text" }))),
      el("div", { class: "tl-ticks" }),
      el("div", { class: "tl-read" },
        el("label", {}, el("span", { class: "rl", text: "Start" }), el("input", { class: "tc", "data-pt": "start", spellcheck: "false", "aria-label": `Start time in the ${NAMES[v]}` })),
        el("label", {}, el("span", { class: "rl", text: "End" }), el("input", { class: "tc", "data-pt": "end", spellcheck: "false", "aria-label": `End time in the ${NAMES[v]}` })),
        el("span", { class: "tl-now" }, "Position ", el("b", { text: "-" }))));
    wrap.replaceChildren(tl);
    VS.tls[v] = tl;

    const track = $(".tl-track", tl);
    const timeAtX = x => { const r = track.getBoundingClientRect(); return clamp((x - r.left) / r.width, 0, 1) * VS.dur[v]; };
    track.addEventListener("pointerdown", e => {
      if (!viewReady(v)) return;
      const mark = e.target.closest(".tl-mark");
      const which = mark ? (mark.classList.contains("s") ? "start" : "end") : null;
      if (which && VS.locked) return;          // markers are locked after Confirm
      e.preventDefault();
      track.setPointerCapture(e.pointerId);
      pauseAll();
      const move = ev => {
        const t = timeAtX(ev.clientX);
        if (which) { setMarker(which, toEgo(v, t)); showMoment(which === "start" ? VS.egoStart : VS.egoEnd); }
        else seekFrom(v, t);
        render();
      };
      move(e);
      const up = () => {
        track.removeEventListener("pointermove", move);
        track.removeEventListener("pointerup", up);
        track.removeEventListener("pointercancel", up);
        render();
      };
      track.addEventListener("pointermove", move);
      track.addEventListener("pointerup", up);
      track.addEventListener("pointercancel", up);
    });
    $$(".tl-mark", tl).forEach(m => m.addEventListener("keydown", e => {
      if (!active() || !viewReady(v) || (e.key !== "ArrowLeft" && e.key !== "ArrowRight")) return;
      e.preventDefault(); e.stopPropagation();
      const which = m.classList.contains("s") ? "start" : "end";
      const step = (e.shiftKey ? 1 : 1 / VS.fps.ego) * (e.key === "ArrowLeft" ? -1 : 1);
      setMarker(which, (which === "start" ? VS.egoStart : VS.egoEnd) + step);
      showMoment(which === "start" ? VS.egoStart : VS.egoEnd);
      render();
    }));
    $$("input.tc", tl).forEach(inp => {
      const commit = () => {
        const t = parseTC(inp.value);
        if (!isNaN(t) && active() && viewReady(v)) {
          setMarker(inp.dataset.pt, toEgo(v, t));
          showMoment(inp.dataset.pt === "start" ? VS.egoStart : VS.egoEnd);
        }
        render();
      };
      inp.addEventListener("change", commit);
      inp.addEventListener("keydown", e => { if (e.key === "Enter") { e.preventDefault(); inp.blur(); } e.stopPropagation(); });
    });
  }

  function placeholderText(v) {
    const running = v === "ego" ? !baseReady() && present().some(r => VS.rooms[r].sync === "running")
      : !!state.files[v] && VS.rooms[v].sync === "running";
    if (running) return ["Synchronising from the sound tracks...", true];
    if (!state.files[v]) return [v === "room2" ? "Optional: add a second room video" : `Add the ${NAMES[v]}`, false];
    if (v === "ego") return ["Waiting for a room video", false];
    return ["Waiting for the eye-tracking video", false];
  }

  function renderTimeline(v) {
    const tl = VS.tls[v];
    if (!tl) return;
    const ready = viewReady(v);
    tl.classList.toggle("is-disabled", !ready);
    tl.classList.toggle("is-locked", ready && VS.locked);
    const ph = $(".tl-ph", tl);
    ph.hidden = ready;
    const [text, busy] = placeholderText(v);
    ph.classList.toggle("busy", !ready && busy);
    $(".tl-ph-text", ph).textContent = text;
    const inputs = $$("input.tc", tl);
    inputs.forEach(i => { i.disabled = !active() || !ready; });
    if (!ready) {
      inputs.forEach(i => { i.value = ""; });
      $(".tl-now b", tl).textContent = "-";
      return;
    }
    const dur = VS.dur[v] || 1;
    const [s, e] = segOf(v);
    const pc = t => (100 * clamp(t, 0, dur)) / dur;
    $(".tl-shade.l", tl).style.width = `${pc(s)}%`;
    $(".tl-shade.r", tl).style.width = `${100 - pc(e)}%`;
    const range = $(".tl-range", tl);
    range.style.left = `${pc(s)}%`;
    range.style.width = `${pc(e) - pc(s)}%`;
    $(".tl-mark.s", tl).style.left = `${pc(s)}%`;
    $(".tl-mark.e", tl).style.left = `${pc(e)}%`;
    $$(".tl-mark", tl).forEach(m => { m.tabIndex = active() ? 0 : -1; m.setAttribute("aria-disabled", String(!active())); });
    const t = VS.vids[v].currentTime || 0;
    $(".tl-head", tl).style.left = `${pc(t)}%`;
    $(".tl-now b", tl).textContent = fmtTC(t);
    for (const inp of inputs) if (document.activeElement !== inp) inp.value = fmtTC(inp.dataset.pt === "start" ? s : e);
  }

  function drawStrip(v) {
    const tl = VS.tls[v];
    if (!tl) return;
    const dpr = window.devicePixelRatio || 1;
    const film = $(".tl-film", tl), wave = $(".tl-wave", tl);
    for (const c of [film, wave]) {
      c.width = Math.max(1, Math.round(c.clientWidth * dpr));
      c.height = Math.max(1, Math.round(c.clientHeight * dpr));
    }
    const fc = film.getContext("2d");
    fc.clearRect(0, 0, film.width, film.height);
    const img = VS.thumbs[v];
    if (img) {
      const n = N_THUMBS, tw = img.width / n, th = img.height, cw = film.width / n, ch = film.height;
      for (let i = 0; i < n; i++) {
        const scale = Math.max(ch / th, cw / tw);
        const sw = cw / scale, sh = ch / scale;
        fc.drawImage(img, i * tw + (tw - sw) / 2, (th - sh) / 2, sw, sh, i * cw, 0, cw - dpr, ch);
      }
    }
    const wc = wave.getContext("2d");
    wc.clearRect(0, 0, wave.width, wave.height);
    const w = VS.waves[v];
    if (w && w.has_audio && w.peaks.length) {
      const mid = wave.height / 2, total = VS.dur[v] || w.duration, per = w.duration / w.peaks.length;
      wc.fillStyle = COLORS[v];
      for (let x = 0; x < wave.width; x++) {
        const t0 = (x / wave.width) * total, t1 = ((x + 1) / wave.width) * total;
        let pk = 0;
        for (let i = Math.floor(t0 / per); i <= Math.min(w.peaks.length - 1, Math.floor(t1 / per)); i++) pk = Math.max(pk, w.peaks[i] || 0);
        const h = Math.max(1, pk * (mid - 2));
        wc.fillRect(x, mid - h, 1, 2 * h);
      }
    } else if (w) {
      wc.fillStyle = "#85837d";
      wc.font = `${11 * dpr}px system-ui, sans-serif`;
      wc.fillText("no sound track", 8 * dpr, wave.height / 2 + 4 * dpr);
    }
    drawTicks(v);
  }
  function drawTicks(v) {
    const box = $(".tl-ticks", VS.tls[v]);
    const W = box.clientWidth, dur = VS.dur[v];
    if (!W || !dur || !viewReady(v)) { box.replaceChildren(); return; }
    const steps = [1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800];
    const step = steps.find(s => (s / dur) * W >= 64) || 3600;
    const out = [];
    for (let t = 0; t <= dur + 1e-6; t += step) {
      const x = (t / dur) * W;
      if (x < 16 || x > W - 16) continue;
      out.push(el("span", { style: `left:${x}px`, text: fmtTC(t).replace(/\.00$/, "") }));
    }
    box.replaceChildren(...out);
  }
  function drawAll() { KINDS.forEach(drawStrip); }
  function loadWave(v) {
    const f = state.files[v];
    if (!f || VS.waveFor[v] === f.id) return;
    VS.waveFor[v] = f.id;
    fetch(`/api/waveform/${f.id}`).then(r => r.json()).then(d => {
      if (state.files[v] && state.files[v].id === f.id) { VS.waves[v] = d; drawStrip(v); }
    }).catch(() => { VS.waveFor[v] = null; });
  }

  /* ---------------------------------------------------------------- the sync model */
  function setMarker(which, egoT) {
    const b = bounds();
    egoT = r3(egoT);   // exact (ms) - typed times stay exactly as typed
    if (which === "start") VS.egoStart = clamp(egoT, b.lo, VS.egoEnd - MIN_LEN);
    else VS.egoEnd = clamp(egoT, VS.egoStart + MIN_LEN, b.hi);
  }

  /* Fit the markers to the current valid range: the first time the whole range; afterwards markers
     sitting at the very start / end of the previous range stay there ("analyse everything"), the
     others stay where they are (inside the new range). */
  function refit() {
    const nb = bounds(), ob = VS.fit;
    if (!VS.placed || !ob) {
      VS.egoStart = nb.lo;
      VS.egoEnd = nb.hi;
      VS.placed = true;
    } else {
      const pinStart = VS.egoStart <= ob.lo + 1e-3, pinEnd = VS.egoEnd >= ob.hi - 1e-3;
      let s = pinStart ? nb.lo : clamp(VS.egoStart, nb.lo, nb.hi - MIN_LEN);
      let e = pinEnd ? nb.hi : clamp(VS.egoEnd, s + MIN_LEN, nb.hi);
      if (e - s < MIN_LEN) { s = nb.lo; e = nb.hi; }
      VS.egoStart = s;
      VS.egoEnd = e;
    }
    VS.fit = nb;
  }

  function setOffset(v, o) {
    o = r3(o);
    if (!isFinite(o) || !offsetIsValid(v, o)) {
      VS.errorMsg[v] = `An offset of ${isFinite(o) ? fmtOff(o) + " s" : "that value"} leaves less than ${MIN_LEN} s of overlap between the videos.`;
      renderBar();
      return false;
    }
    VS.errorMsg[v] = "";
    VS.rooms[v].offset = o;
    refit();
    followRooms();
    render();
    return true;
  }

  /* ---------------------------------------------------------------- automatic audio sync */
  function onVideosChanged() {
    const egoId = state.files.ego ? state.files.ego.id : null;
    let changed = false;
    if (egoId !== VS.egoId) {
      // a different eye-tracking video: forget everything that belonged to the old one
      VS.egoId = egoId;
      VS.placed = false;
      VS.fit = null;
      changed = true;
    }
    if (state.files.ego) {
      VS.dur.ego = state.files.ego.info.duration_s;
      VS.fps.ego = state.files.ego.info.fps || 25;
    }
    for (const v of ROOMS) {
      const f = state.files[v];
      const key = egoId && f ? `${egoId}|${f.id}` : null;
      const R = VS.rooms[v];
      if (key === R.key) continue;
      // a different (or no) pair for this room video: forget what belonged to the old pair
      clearInterval(R.poll);
      Object.assign(R, newRoom(), { key });
      VS.errorMsg[v] = "";
      changed = true;
      if (f) {
        VS.dur[v] = f.info.duration_s;
        VS.fps[v] = f.info.fps || 25;
      }
      if (key) {
        R.sync = "running";
        startAudioSync(v, key);   // the ONLY place the automatic sync is started
      }
    }
    if (changed) {
      pauseAll();
      VS.confirmed = null;       // the set of videos changed: confirm again
      VS.confirmedFor = null;
      VS.locked = false;
      VS.separate = false;
      if (!readyRooms().length) { VS.placed = false; VS.fit = null; }
      else refit();              // a room video was removed: the other videos keep their settings
    }
    KINDS.forEach(renderBox);
    render();
  }

  async function startAudioSync(v, key) {
    const R = VS.rooms[v];
    R.step = "Starting...";
    R.progress = 0.02;
    try {
      const r = await fetch("/api/sync/start", { method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ego: state.files.ego.id, room: state.files[v].id }) });
      if (!r.ok) throw new Error((await r.json()).error || "could not start");
    } catch (err) {
      if (key === R.key) finishAudioSync(v, key, { available: false, offset_s: 0, confidence: "none",
        message: `Automatic synchronisation could not start (${err.message}). The offset starts at 0 s - align the videos by eye.` });
      return;
    }
    if (key !== R.key) return;
    clearInterval(R.poll);
    const timer = setInterval(async () => {
      if (key !== R.key) { clearInterval(timer); return; }
      let j;
      try { j = await (await fetch(`/api/sync/status?key=${encodeURIComponent(key)}`)).json(); } catch { return; }
      if (key !== R.key) return;
      R.step = j.step || "";
      R.progress = j.progress || 0;
      if (j.state === "done") { clearInterval(timer); finishAudioSync(v, key, j); }
      else renderBar();
    }, 400);
    R.poll = timer;
    render();
  }

  function finishAudioSync(v, key, j) {
    // only the job of the current pair, and only while it is still running, may set the offset:
    // a late or repeated result can never overwrite the user's adjustments
    const R = VS.rooms[v];
    if (key !== R.key || R.sync !== "running") return;
    R.audio = { available: !!j.available, offset: r3(j.offset_s || 0), confidence: j.confidence || "none",
      message: j.message || "" };
    let o = R.audio.available ? R.audio.offset : 0;
    if (!offsetIsValid(v, o)) {
      const suggested = o;
      o = offsetIsValid(v, 0) ? 0 : r3(-bounds().lo);   // else: start together with the other videos' range
      R.audio.message = `The sound tracks suggested ${fmtOff(suggested)} s, which leaves no overlap between the videos; the offset starts at ${fmtOff(o)} s instead.`;
      R.audio.available = false;
    }
    const first = !VS.placed;
    R.offset = o;
    R.sync = "ready";
    refit();
    loadWave("ego");
    loadWave(v);
    if (first) showMoment(VS.egoStart);
    else followRooms();
    render();
    requestAnimationFrame(drawAll);
  }

  /* ---------------------------------------------------------------- playback (linked) */
  function setT(v, t) {
    const video = VS.vids[v];
    if (!video || !state.files[v]) return;
    video.currentTime = clamp(t, 0, Math.max(0, VS.dur[v] - 0.01));
  }
  function showMoment(egoT) { setT("ego", egoT); readyRooms().forEach(v => setT(v, egoT + off(v))); }   // the same moment everywhere
  function seekFrom(v, t) { if (VS.separate) setT(v, t); else showMoment(toEgo(v, t)); }
  function followRooms() { if (!VS.separate) readyRooms().forEach(v => setT(v, (VS.vids.ego.currentTime || 0) + off(v))); }
  function pauseAll() {
    KINDS.forEach(v => { const x = VS.vids[v]; if (x) { x.pause(); x.playbackRate = 1; } });
  }
  function isPlaying() { return KINDS.some(v => VS.vids[v] && !VS.vids[v].paused); }
  function playBoth() {
    if (isPlaying()) { pauseAll(); render(); return; }
    followRooms();
    ["ego", ...readyRooms()].forEach(v => { const p = VS.vids[v].play(); if (p && p.catch) p.catch(() => {}); });
    loop();
  }
  function stepFrames(n) {
    pauseAll();
    if (VS.separate) ["ego", ...readyRooms()].forEach(v => setT(v, VS.vids[v].currentTime + n / VS.fps[v]));
    else showMoment(VS.vids.ego.currentTime + n / VS.fps.ego);
  }
  function loop() {
    if (VS.raf) return;
    const tick = () => {
      const ego = VS.vids.ego;
      if (!VS.separate && !ego.paused) {
        // keep every room video locked to the eye-tracking video + its offset
        for (const v of readyRooms()) {
          const room = VS.vids[v];
          if (room.paused) continue;
          const drift = room.currentTime - (ego.currentTime + off(v));
          if (Math.abs(drift) > 0.3) { room.currentTime = ego.currentTime + off(v); room.playbackRate = 1; }
          else if (Math.abs(drift) > 0.015) room.playbackRate = clamp(1 - drift * 2.5, 0.85, 1.15);
          else if (room.playbackRate !== 1) room.playbackRate = 1;
        }
      }
      KINDS.forEach(v => { renderTimeline(v); renderStage(v); });
      if (isPlaying()) VS.raf = requestAnimationFrame(tick);
      else { VS.raf = null; render(); }
    };
    VS.raf = requestAnimationFrame(tick);
  }

  /* ---------------------------------------------------------------- sync bar */
  function matchButton(v) {
    const sfx = v === "room" ? "" : "2";
    return el("button", { id: `matchBtn${sfx}`, type: "button", class: "btn-secondary small-btn",
      title: `Set the offset of the ${NAMES[v]} so that the frames now shown are the same moment`,
      text: "Use the current frames as the same moment",
      onclick: () => {
        if (!active() || !viewReady(v)) return;
        const o = VS.vids[v].currentTime - VS.vids.ego.currentTime;
        if (setOffset(v, o)) { VS.separate = false; followRooms(); render(); }
      } });
  }

  function buildBar() {
    const bar = $("#syncBar");
    const btn = (id, text, cls, title, onclick) => el("button", { id, type: "button", class: cls, title, text, onclick });
    bar.replaceChildren(
      el("div", { class: "sb-status", id: "sbStatus" }),
      el("div", { class: "sb-grid" },
        el("div", { class: "sb-cell" },
          el("div", { class: "sb-title", text: "Check the alignment" }),
          el("div", { class: "transport" },
            btn("tpStart", "⏮", "tp", "Go to the start marker (all videos)", () => { pauseAll(); showMoment(VS.egoStart); render(); }),
            btn("tpBack", "◂", "tp", "One frame back", () => { stepFrames(-1); render(); }),
            btn("tpPlay", "▶ Play both", "tp play", "Play the videos together", () => { playBoth(); render(); }),
            btn("tpFwd", "▸", "tp", "One frame forward", () => { stepFrames(1); render(); }),
            btn("tpEnd", "⏭", "tp", "Go to the end marker (all videos)", () => { pauseAll(); showMoment(VS.egoEnd - 1 / VS.fps.ego); render(); })),
          el("label", { class: "check sep-row" }, el("input", { type: "checkbox", id: "separateChk" }),
            el("span", { id: "separateText", text: " Move the two videos separately (align by eye)" })),
          ...ROOMS.map(matchButton),
          el("div", { class: "sb-help", id: "alignHelp" })),
        el("div", { class: "sb-cell sb-confirm" },
          el("div", { class: "sb-title", text: "Synchronisation settings" }),
          el("div", { class: "sb-summary", id: "sbSummary" }),
          el("div", { class: "confirm-row" },
            btn("confirmSyncBtn", "✓ Confirm synchronisation", "btn-primary", "Lock these settings for the analysis", confirmSync),
            btn("editSyncBtn", "✎ Edit", "btn-secondary", "Unlock the synchronisation to change it", editSync),
            btn("cancelEditBtn", "Cancel changes", "btn-ghost", "Go back to the last confirmed settings", cancelEdit)))));
    $("#separateChk").addEventListener("change", e => {
      VS.separate = e.target.checked && active();
      VS.errorMsg = { room: "", room2: "" };
      if (!VS.separate) followRooms();
      render();
    });
  }

  function confirmSync() {
    if (!active() || computeStatus() !== "ready" || VS.egoEnd - VS.egoStart < MIN_LEN) return;
    pauseAll();
    VS.separate = false;
    const c = { confirmed: true, ego_start: r3(VS.egoStart), ego_end: r3(VS.egoEnd) };
    for (const v of present()) {
      const R = VS.rooms[v];
      const block = {
        offset: r3(R.offset),
        room_start: r3(VS.egoStart + R.offset), room_end: r3(VS.egoEnd + R.offset),
        audio_offset: R.audio && R.audio.available ? R.audio.offset : null,
        audio_confidence: R.audio ? R.audio.confidence : null,
      };
      if (v === "room") Object.assign(c, block);
      else c.room2 = block;
    }
    VS.confirmed = c;
    VS.confirmedFor = ids();
    VS.locked = true;
    render();
  }
  function editSync() {
    if (!baseReady()) return;
    VS.locked = false;   // the last confirmed values stay as the starting point (and for "Cancel changes")
    render();
  }
  function cancelEdit() {
    if (!VS.confirmed || !sameVideos(VS.confirmedFor)) return;
    const c = VS.confirmed;
    if (state.files.room) VS.rooms.room.offset = c.offset;
    if (state.files.room2 && c.room2) VS.rooms.room2.offset = c.room2.offset;
    VS.egoStart = c.ego_start;
    VS.egoEnd = c.ego_end;
    VS.fit = bounds();
    VS.separate = false;
    VS.locked = true;
    VS.errorMsg = { room: "", room2: "" };
    showMoment(VS.egoStart);
    render();
  }

  function audioSentence(v) {
    const a = VS.rooms[v].audio || {};
    const o = a.offset;
    const camera = v === "room" ? "the room camera" : "room camera 2";
    return Math.abs(o) < 0.0005 ? `${v === "room" ? "the videos start" : "room video 2 and the glasses start"} at the same moment`
      : `${camera} started ${Math.abs(o).toFixed(3)} s ${o > 0 ? "before" : "after"} the glasses`;
  }

  function renderStatus() {
    const st = $("#sbStatus");
    const kids = [];
    const status = computeStatus();
    const running = present().filter(v => VS.rooms[v].sync === "running");
    const two = present().length > 1;
    if (status === "waiting") {
      kids.push(
        el("div", {}, el("b", { text: "Add the POV video and at least one room video to start the automatic synchronisation." }),
          el("span", { text: "The timelines become active once the videos are synchronised. A second room video is optional." })));
    } else if (running.length) {
      const prog = running.reduce((a, v) => a + VS.rooms[v].progress, 0) / running.length;
      const what = baseReady() ? `Synchronising ${running[0] === "room" ? "the room video" : "room video 2"} from its sound track...`
        : "Synchronising the videos from their sound tracks...";
      kids.push(el("span", { class: "spin big" }),
        el("div", { class: "grow" }, el("b", { text: what }),
          el("span", { text: VS.rooms[running[0]].step }),
          el("div", { class: "sb-progress" }, el("div", { style: `width:${Math.round(100 * Math.max(0.05, prog))}%` }))));
    } else if (VS.locked) {
      const offs = present().map(v => two ? `${NAMES[v]} ${fmtOff(VS.rooms[v].offset)} s` : `offset ${fmtOff(VS.rooms[v].offset)} s`);
      kids.push(el("span", { class: "sb-ico ok", text: "✓" }),
        el("div", {}, el("b", { text: `Synchronisation confirmed: ${offs.join(", ")}` }),
          el("span", { text: "These settings will be used for the analysis. Click Edit to change them." })));
    } else {
      const rooms = present();
      const failed = rooms.filter(v => !(VS.rooms[v].audio || {}).available);
      const low = rooms.filter(v => (VS.rooms[v].audio || {}).available && VS.rooms[v].audio.confidence === "low");
      const warn = failed.length || low.length;
      const conf = v => el("span", { class: `conf ${VS.rooms[v].audio.confidence}`, text: `${VS.rooms[v].audio.confidence} confidence` });
      const body = el("div", {});
      if (!two && !failed.length) {
        const v = rooms[0];
        body.append(el("b", { text: `Audio sync complete: ${audioSentence(v)}.` }),
          el("span", {}, conf(v), low.length ? " The sound tracks did not match clearly - check carefully with the markers and Play both."
            : " Check it with the markers and Play both, fine-tune if needed, then confirm."));
      } else if (!two) {
        body.append(el("b", { text: "Automatic synchronisation was not possible." }), el("span", { text: VS.rooms[rooms[0]].audio.message || "" }));
      } else {
        body.append(el("b", { text: failed.length === 2 ? "Automatic synchronisation was not possible." : "Audio sync complete for the room videos." }));
        for (const v of rooms) {
          const a = VS.rooms[v].audio;
          body.append(el("span", { class: "sb-line" }, el("span", { class: `vtag-inline ${v}`, text: TAGS[v] }), " ",
            ...(a.available ? [`${audioSentence(v)} `, conf(v)] : [a.message || "No usable sound track."])));
        }
        body.append(el("span", { class: "sb-line", text: warn ? "Check carefully with the markers and Play both, set any offset by hand if needed, then confirm."
          : "Check them with the markers and Play both, fine-tune if needed, then confirm." }));
      }
      kids.push(el("span", { class: `sb-ico ${warn ? "warn" : "ok"}`, text: warn ? "!" : "✓" }), body);
    }
    st.replaceChildren(...kids);
  }

  function renderBar() {
    const bar = $("#syncBar");
    if (!bar || !$("#sbStatus")) return;
    const status = computeStatus();
    const ready = baseReady();
    // "partial": one room video is synchronised (its controls work) while another one still is
    bar.dataset.state = status === "ready" ? (VS.locked ? "confirmed" : "ready")
      : status === "running" && ready ? "partial" : status;
    renderStatus();

    const help = $("#alignHelp");
    help.replaceChildren();
    for (const v of ROOMS) {
      const sfx = v === "room" ? "" : "2";
      const vr = viewReady(v);
      const can = active() && vr;
      const mb = $(`#matchBtn${sfx}`);
      mb.hidden = !VS.separate || !vr;
      mb.disabled = !can;
      mb.textContent = "Use the current frames as the same moment" + (readyRooms().length > 1 ? ` (${NAMES[v]})` : "");
      if (VS.errorMsg[v] && can) help.append(el("div", { class: "err-inline", text: VS.errorMsg[v] }));
    }
    for (const id of ["tpStart", "tpBack", "tpPlay", "tpFwd", "tpEnd"]) $(`#${id}`).disabled = !ready;
    $("#tpPlay").textContent = isPlaying() ? "❚❚ Pause" : (readyRooms().length > 1 ? "▶ Play all" : "▶ Play both");
    const sep = $("#separateChk");
    sep.checked = VS.separate;
    sep.disabled = !active();
    $("#separateText").textContent = readyRooms().length > 1 ? " Move the videos separately (align by eye)"
      : " Move the two videos separately (align by eye)";

    const sum = $("#sbSummary");
    if (ready) {
      const len = VS.egoEnd - VS.egoStart;
      const lines = [el("div", {}, "Analysed part: ", el("b", { text: fmtLen(len) })),
        el("div", { class: "seg-line" }, el("span", { class: "dot ego" }), `POV ${fmtTC(VS.egoStart)} → ${fmtTC(VS.egoEnd)}`)];
      for (const v of present()) {
        const label = v === "room" ? "Room" : "Room 2";
        lines.push(el("div", { class: "seg-line" }, el("span", { class: `dot ${v}` }),
          viewReady(v) ? `${label} ${fmtTC(VS.egoStart + off(v))} → ${fmtTC(VS.egoEnd + off(v))}` : `${label}: synchronising...`));
      }
      sum.replaceChildren(...lines);
    } else sum.replaceChildren(el("span", { class: "muted", text: "Available after the automatic synchronisation." }));
    $("#confirmSyncBtn").hidden = VS.locked;
    $("#confirmSyncBtn").disabled = !active() || status !== "ready" || VS.egoEnd - VS.egoStart < MIN_LEN;
    $("#editSyncBtn").hidden = !VS.locked;
    $("#cancelEditBtn").hidden = VS.locked || !VS.confirmed || !ready || !sameVideos(VS.confirmedFor);
  }

  function render() {
    VS.status = computeStatus();
    KINDS.forEach(v => { renderTimeline(v); renderStage(v); });
    renderBar();
    if (typeof updateRunButton === "function") updateRunButton();
  }

  function onKey(e) {
    if (!baseReady() || $("#setupView").hidden) return;
    if (e.target.matches && e.target.matches("input, textarea, select, button, [role=slider]")) return;
    const inSync = e.target.closest && (e.target.closest(".vgrid") || e.target.closest("#syncBar"));
    if (!inSync && document.activeElement !== document.body) return;
    if (e.key === " " && inSync) { e.preventDefault(); playBoth(); render(); }
    else if ((e.key === "ArrowLeft" || e.key === "ArrowRight") && inSync) {
      e.preventDefault();
      if (e.shiftKey) { pauseAll(); showMoment(VS.vids.ego.currentTime + (e.key === "ArrowLeft" ? -1 : 1)); }
      else stepFrames(e.key === "ArrowLeft" ? -1 : 1);
      render();
    }
  }
})();
