/* Depth behaviours (all optional, all respect reduced-motion):
 *  1. small cards tip toward the pointer          (.how > div, .card, .head, .node)
 *  2. the hero deck of cards follows the pointer   (.stack)
 *  3. panels rise out of the page on scroll         (section.reveal -> .in)
 * Delegated listeners, so cards that panels re-render keep working. */
(function () {
  "use strict";
  const reduce = matchMedia("(prefers-reduced-motion: reduce)").matches, fine = matchMedia("(pointer: fine)").matches;
  document.documentElement.classList.add("js");

  if (!reduce && "IntersectionObserver" in window) {
    const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: 0.05 });
    addEventListener("DOMContentLoaded", () => document.querySelectorAll("main > section").forEach(s => { s.classList.add("reveal"); io.observe(s); }));
  }
  if (reduce || !fine) return;

  const SEL = ".how > div, .card, .head, .node", MAX = 6;
  let cur = null;
  const reset = el => { if (el) { el.style.removeProperty("--rx"); el.style.removeProperty("--ry"); } };
  document.addEventListener("pointermove", e => {
    const el = e.target.closest && e.target.closest(SEL);
    if (cur && cur !== el) reset(cur);
    cur = el;
    if (el) {
      const r = el.getBoundingClientRect(), px = (e.clientX - r.left) / r.width - 0.5, py = (e.clientY - r.top) / r.height - 0.5;
      el.style.setProperty("--ry", (px * 2 * MAX).toFixed(2) + "deg");
      el.style.setProperty("--rx", (-py * 2 * MAX).toFixed(2) + "deg");
    }
    const stack = document.querySelector(".stack");              // hero deck: turns with the pointer across the whole window
    if (stack) {
      stack.style.setProperty("--hy", (-22 + (e.clientX / innerWidth - 0.5) * 36).toFixed(1) + "deg");
      stack.style.setProperty("--hx", (10 - (e.clientY / innerHeight - 0.5) * 24).toFixed(1) + "deg");
    }
  }, { passive: true });
  document.addEventListener("pointerleave", () => { reset(cur); cur = null; }, true);
})();
