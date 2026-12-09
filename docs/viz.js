/* Shared helpers for panels.  OWNER: Sruthilaya.
 *   Viz.chart(canvas, opts)   crisp line chart with axes, legend, vertical marker, dots and a hover read-out
 *   Viz.thumb(ctx, k, px)     a small canvas with image k of the display sample
 *   Viz.compare(ctx)          the head-to-head numbers (SR vs SelectiveNet vs SR-on-SelectiveNet's-f), computed once and shared
 *   Viz.verdict(kind, text, ctx)   the "holds / doesn't hold / can't tell" chip
 * Every number here comes from ctx.Core (docs/core.js), which tests/test_web_matches_python.py checks against the Python metrics. */
(function (root) {
  "use strict";
  const Viz = {};
  Viz.pct = (x, d = 1) => (100 * x).toFixed(d) + "%";
  // risk among answered images; meaningless when almost nothing is answered
  Viz.riskOf = (risk, cov) => cov < 0.01 ? "– (answers almost nothing)" : Viz.pct(risk);

  Viz.thumb = function (ctx, k, px) {
    const c = document.createElement("canvas"), S = ctx.data.sprite;
    c.width = c.height = px; c.className = "thumb-c";
    const g = c.getContext("2d"); g.imageSmoothingEnabled = false;
    g.drawImage(ctx.sprite, (k % S.cols) * S.tile, Math.floor(k / S.cols) * S.tile, S.tile, S.tile, 0, 0, px, px);
    return c;
  };

  /** opts: {series:[{x,y,color,width,alpha,dash,label}], xlim, ylim, xlabel, ylabel, vline, points:[{x,y,color}], height, yfmt, xfmt} */
  Viz.chart = function (cv, o) {
    const dpr = window.devicePixelRatio || 1, W = cv.clientWidth || 600, H = o.height || 260;
    cv.width = Math.round(W * dpr); cv.height = Math.round(H * dpr); cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const m = { l: 48, r: 14, t: 14, b: 36 }, pw = W - m.l - m.r, ph = H - m.t - m.b;
    const [x0, x1] = o.xlim, [y0, y1] = o.ylim, X = v => m.l + (v - x0) / (x1 - x0) * pw, Y = v => m.t + ph - (v - y0) / (y1 - y0) * ph;
    const yfmt = o.yfmt || (v => v), xfmt = o.xfmt || (v => v);
    g.font = "11px ui-monospace, Consolas, monospace"; g.textBaseline = "middle";
    g.strokeStyle = "#303030"; g.fillStyle = "#9c9c9c"; g.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {                                     // recessive grid + ticks
      const yv = y0 + (y1 - y0) * i / 4, xv = x0 + (x1 - x0) * i / 4;
      g.beginPath(); g.moveTo(m.l, Y(yv)); g.lineTo(m.l + pw, Y(yv)); g.stroke();
      g.textAlign = "right"; g.fillText(yfmt(yv), m.l - 6, Y(yv));
      g.textAlign = "center"; g.fillText(xfmt(xv), X(xv), m.t + ph + 14);
    }
    g.strokeStyle = "#474747"; g.beginPath(); g.moveTo(m.l, m.t + ph); g.lineTo(m.l + pw, m.t + ph); g.stroke();
    g.textAlign = "center"; g.fillText(o.xlabel || "", m.l + pw / 2, H - 6);
    if (o.ylabel) { g.save(); g.translate(11, m.t + ph / 2); g.rotate(-Math.PI / 2); g.fillText(o.ylabel, 0, 0); g.restore(); }
    g.save(); g.beginPath(); g.rect(m.l, m.t, pw, ph); g.clip();
    for (const s of o.series) {
      const step = Math.max(1, Math.floor(s.x.length / 500));
      g.globalAlpha = s.alpha == null ? 1 : s.alpha; g.strokeStyle = s.color; g.lineWidth = s.width || 2; g.setLineDash(s.dash || []);
      g.beginPath();
      for (let i = 0, first = true; i < s.x.length; i += step) {
        if (s.x[i] < x0 || s.x[i] > x1 || !isFinite(s.y[i])) continue;
        first ? g.moveTo(X(s.x[i]), Y(s.y[i])) : g.lineTo(X(s.x[i]), Y(s.y[i])); first = false;
      }
      g.stroke();
    }
    g.restore(); g.globalAlpha = 1; g.setLineDash([]);
    if (o.vline != null) { g.strokeStyle = "#9c9c9c"; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(X(o.vline), m.t); g.lineTo(X(o.vline), m.t + ph); g.stroke(); g.setLineDash([]); }
    for (const p of o.points || []) { g.fillStyle = p.color; g.strokeStyle = "#191919"; g.lineWidth = 2; g.beginPath(); g.arc(X(p.x), Y(p.y), 5, 0, 7); g.fill(); g.stroke(); }
    let lx = m.l + 10;                                                  // legend, top-left inside the plot
    for (const s of o.series) { if (!s.label) continue; g.globalAlpha = 1; g.fillStyle = s.color; g.fillRect(lx, m.t + 6, 14, 3); g.fillStyle = "#cfcfcf"; g.textAlign = "left"; g.fillText(s.label, lx + 20, m.t + 8); lx += 28 + g.measureText(s.label).width; }

    // hover read-out: nearest x on the first series
    const wrap = cv.parentElement; let tip = wrap.querySelector(".ctip");
    if (!tip) { tip = document.createElement("div"); tip.className = "ctip"; tip.hidden = true; wrap.appendChild(tip); }
    cv.onpointermove = e => {
      const r = cv.getBoundingClientRect(), xv = x0 + ((e.clientX - r.left) - m.l) / pw * (x1 - x0);
      if (xv < x0 || xv > x1) { tip.hidden = true; return; }
      const rows = o.series.filter(s => s.label).map(s => {
        let lo = 0, hi = s.x.length - 1; while (lo < hi) { const mid = (lo + hi) >> 1; if (s.x[mid] < xv) lo = mid + 1; else hi = mid; }
        return `<i style="background:${s.color}"></i>${s.label}: <b>${yfmt(s.y[lo])}</b>`;
      });
      tip.hidden = false; tip.innerHTML = `${o.xlabel || "x"} ${xfmt(xv)}<br>${rows.join("<br>")}`;
      tip.style.left = Math.min(e.clientX - r.left + 12, r.width - 190) + "px"; tip.style.top = (e.clientY - r.top + 12) + "px";
    };
    cv.onpointerleave = () => { tip.hidden = true; };
    return { X, Y };
  };

  /** Head-to-head at each trained coverage c, thresholds calibrated on the calibration images (same recipe as evaluate.comparison_table). */
  Viz.compare = function (ctx) {
    if (ctx._cmp) return ctx._cmp;
    const { data, Core } = ctx;
    ctx._cmp = ctx.keys.map(key => {
      const c = +key, S = data.selectivenet[key], B = data.baseline, eSN = ctx.errSN[key];
      const sn = Core.selective(S.test_g, eSN, Core.calibrate(S.val_g, c));
      const sr = Core.selective(B.test_sr, ctx.errSR, Core.calibrate(B.val_sr, c));
      const sf = Core.selective(S.test_sr, eSN, Core.calibrate(S.val_sr, c));            // confidence rejection on SelectiveNet's own predictor
      return { key, c, sn, sr, sf,
        ciSR: Core.bootstrapDiff(ctx.errSR, sr.accept, eSN, sn.accept, 200, 1),         // risk(SR) - risk(SN): positive = SelectiveNet better
        ciSF: Core.bootstrapDiff(eSN, sf.accept, eSN, sn.accept, 200, 2) };             // risk(SR on SN f) - risk(SN g): positive = the g head helps
    });
    return ctx._cmp;
  };

  /** Which way does a 95% interval for (other - SelectiveNet) point? +1 SelectiveNet better, -1 worse, 0 cannot tell. */
  Viz.sign = ci => ci[0] > 0 ? 1 : ci[1] < 0 ? -1 : 0;

  /** Verdict (rule-based) on shift.json: at the worst severity of each corruption, does SelectiveNet refuse more AND err less than confidence? */
  Viz.shiftVerdict = function (S) {
    const rs = S.kinds.map(k => { const c = S.curves[k], n = c.levels.length - 1; return { k, dcov: c.cov_SR[n] - c.cov_SN[n], dr: c.risk_SR[n] - c.risk_SN[n] }; });
    const good = rs.filter(r => r.dcov > 0.03 && r.dr > 0), bad = rs.filter(r => r.dr < -0.01), n = rs.length, ctx = { data: S };
    return good.length === n ? Viz.verdict("yes", "At the worst severity SelectiveNet refuses more than confidence rejection and keeps a lower error rate, for every corruption.", ctx)
      : bad.length === n ? Viz.verdict("no", "SelectiveNet’s kept answers are worse than confidence rejection’s at the worst severity, for every corruption.", ctx)
      : Viz.verdict("maybe", `Mixed: SelectiveNet steps back more and errs less for ${good.length} of ${n} corruptions (${good.map(r => r.k).join(", ") || "none"}). Thresholds fixed on clean data; one seed.`, ctx);
  };

  Viz.verdict = function (kind, text, ctx) {
    const lab = { yes: "✓ Holds here", no: "✗ Doesn't hold here", maybe: "? Can't tell" }[kind];
    return `<div class="verdict v-${kind}"><b>${lab}</b> ${text}${ctx && ctx.data.mock ? ' <em>· mock data</em>' : ""}</div>`;
  };

  /** Wrap every table inside `root` in a closed <details>, so the page shows the verdict and the reader opens the numbers only if wanted. */
  Viz.foldTables = function (root, label) {
    root.querySelectorAll("table.tbl").forEach(t => {
      const host = t.closest(".tablewrap") || t;
      if (host.parentNode.matches("details.fold")) return;
      const d = document.createElement("details"), s = document.createElement("summary");
      d.className = "fold"; s.textContent = label || "Show the table";
      host.parentNode.insertBefore(d, host); d.appendChild(s); d.appendChild(host);
    });
  };

  root.Viz = Viz;
})(window);
