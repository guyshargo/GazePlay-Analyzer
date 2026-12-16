"use strict";
/*
 * The synchronisation timelines draw their thumbnails and audio waveforms into canvases.
 * When the setup page is hidden (for example while viewing the Library), canvas clientWidth
 * becomes zero. A draw during that period can leave a one-pixel canvas stretched across the
 * timeline. Ask VideoSync's existing resize handler to redraw after the setup page is visible
 * again, and when the browser window/tab regains focus.
 */
(() => {
  const setup = document.getElementById("setupView");
  if (!setup) return;

  let redrawPending = false;
  function redrawWhenVisible() {
    if (setup.hidden || document.hidden || redrawPending) return;
    redrawPending = true;
    requestAnimationFrame(() => {
      redrawPending = false;
      if (!setup.hidden && !document.hidden) {
        // videosync.js debounces this event and redraws the canvas strips at their real size.
        window.dispatchEvent(new Event("resize"));
      }
    });
  }

  // Covers navigation between New analysis and Library (the section's `hidden` attribute changes).
  const pageObserver = new MutationObserver(redrawWhenVisible);
  pageObserver.observe(setup, { attributes: true, attributeFilter: ["hidden"] });

  // Covers browser layout changes that make the timeline tracks visible again.
  if ("ResizeObserver" in window) {
    const sizeObserver = new ResizeObserver(entries => {
      if (!setup.hidden && entries.some(entry => entry.contentRect.width > 0)) {
        redrawWhenVisible();
      }
    });
    setup.querySelectorAll(".tl-track").forEach(track => sizeObserver.observe(track));
  }

  // Covers switching to another browser tab or application window and returning.
  window.addEventListener("focus", redrawWhenVisible);
  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) redrawWhenVisible();
  });
})();
