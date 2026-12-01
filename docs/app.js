/* Page shell: loads results.json, exposes a shared context to the panels, runs the panels.
 *
 * HOW TO ADD YOUR PANEL (Reina: b3, b6 · Divya: b4, b5):
 *   Edit only your own file in docs/panels/. It must call:
 *       Panels.register("b3", function (el, ctx) { ...draw into el... });
 *   `el` is your <section> element. `ctx` gives you:
 *       ctx.data            raw results.json            ctx.Core   maths (quantile, selective, rcCurve, ...)
 *       ctx.classes         class names                 ctx.y      true labels (10000)
 *       ctx.state           {coverage, sn, view, selected}   (shared sliders)
 *       ctx.derive(c, sn)   -> {sn:{...}, sr:{...}} metrics at coverage c using SelectiveNet key `sn`
 *       ctx.errSR, ctx.errSN[sn]   0/1 error arrays over the whole test set
 *       ctx.set({...})      change shared state;  ctx.on(fn)  be called after every change
 *       ctx.hover(k) / ctx.onHover(fn)   the image index (position in ctx.sample) under the pointer, or null; state.selected = pinned image
 *       ctx.C               colours (match the CSS variables)
 */
(function () {
  "use strict";
  const Core = window.Core;
  const Panels = { list: [], register(id, fn) { this.list.push({ id, fn }); } };
  window.Panels = Panels;

  const C = { sr: "#338ced", sn: "#e76624", bad: "#dc3c3d", ink: "#efefef", ink2: "#9c9c9c", grid: "#303030", axis: "#474747" };

  // Real results if exported (docs/data), else the synthetic mock (docs/data-mock, git-ignored) with a MOCK banner.
  const load = p => fetch(p).then(r => { if (!r.ok) throw new Error(p + " " + r.status); return r.json(); });
  load("data/results.json").catch(() => load("data-mock/results.json")).then(boot).catch(err => {
    document.getElementById("loading").innerHTML =
      "Could not load <code>data/results.json</code> or <code>data-mock/results.json</code>. Run <code>python -m selectivenet.export_web</code> (or <code>--mock</code>) " +
      "and serve this folder with <code>python -m http.server -d docs</code> (opening the file directly won't work).<br><small>" + err + "</small>";
  });

  function boot(data) {
    document.getElementById("loading").remove();
    if (data.mock) document.getElementById("mock").hidden = false;

    const keys = Object.keys(data.selectivenet).sort();
    const y = Uint8Array.from(data.y);
    const errOf = pred => Uint8Array.from(pred, (p, i) => p !== y[i] ? 1 : 0);
    const errSR = errOf(data.baseline.test_pred);
    const errSN = {}; keys.forEach(k => errSN[k] = errOf(data.selectivenet[k].test_pred));

    const state = { coverage: 0.8, sn: "auto", view: "sn", selected: null, hover: null };
    const listeners = [], hoverListeners = [], cache = new Map();

    function snKey(c) {            // 'auto' = SelectiveNet trained for the target coverage nearest to c
      if (state.sn !== "auto") return state.sn;
      return keys.reduce((a, b) => Math.abs(+b - c) < Math.abs(+a - c) ? b : a);
    }
    function derive(c, sn) {
      sn = sn || snKey(c);
      const id = c.toFixed(4) + "|" + sn;
      if (!cache.has(id)) {
        const S = data.selectivenet[sn], tauSN = Core.calibrate(S.val_g, c), tauSR = Core.calibrate(data.baseline.val_sr, c);
        cache.set(id, {
          key: sn, tauSN, tauSR,
          sn: Core.selective(S.test_g, errSN[sn], tauSN),
          sr: Core.selective(data.baseline.test_sr, errSR, tauSR),
        });
      }
      return cache.get(id);
    }
    const ctx = {
      data, Core, C, classes: data.classes, y, sample: data.sample, keys, state, errSR, errSN, derive, snKey,
      set(patch) { Object.assign(state, patch); listeners.forEach(f => f(state)); },
      on(f) { listeners.push(f); },
      hover(k) { state.hover = k; hoverListeners.forEach(f => f(state)); },   // light-weight: only hover listeners run (no full redraw)
      onHover(f) { hoverListeners.push(f); },
    };
    Panels.ctx = ctx;
    const sprite = new Image(); sprite.src = data.sprite.file;
    ctx.sprite = sprite;
    sprite.onload = () => { Panels.list.forEach(p => run(p, ctx)); };
  }

  function run(p, ctx) {
    const el = document.getElementById(p.id);
    if (!el) return;
    try { p.fn(el, ctx); } catch (e) { el.insertAdjacentHTML("beforeend", `<p class="err">Panel ${p.id} failed: ${e.message}</p>`); console.error(e); }
  }
})();
