/* B3: Is it better?  Risk–coverage curves + head-to-head table.  OWNER: Reina. First draft by Sruthilaya on Reina's behalf: Reina reviews and edits.
 * Numbers come from ctx.Core (same maths as selectivenet/metrics.py + evaluate.comparison_table; tests/test_web_matches_python.py checks them). */
Panels.register("b3", function (el, ctx) {
  const { C, data, Core, state } = ctx, pct = Viz.pct;
  el.innerHTML = `
    <div class="label">IS IT BETTER?</div>
    <h2>Same coverage, who is wrong less often?</h2>
    <div class="chartwrap"><canvas id="b3-chart"></canvas></div>
    <div id="b3-verdict"></div>
    <div class="tablewrap"><table class="tbl" id="b3-table"></table></div>`;
  Viz.foldTables(el, "Show the numbers behind the curves");

  const curves = {};                                                    // risk–coverage curves, computed once
  const curve = (id, scores, err) => curves[id] || (curves[id] = Core.rcCurve(scores, err));

  function draw() {
    const cov = state.coverage, near = ctx.snKey(cov);
    const sr = curve("sr", data.baseline.test_sr, ctx.errSR);
    const series = [{ x: sr.cov, y: sr.risk, color: C.sr, label: "Confidence only", width: 2.4 }];
    const points = [];
    for (const key of ctx.keys) {
      const cu = curve("sn" + key, data.selectivenet[key].test_g, ctx.errSN[key]), sel = key === near;
      series.push({ x: cu.cov, y: cu.risk, color: C.sn, width: sel ? 2.4 : 1.2, alpha: sel ? 1 : 0.35, label: sel ? `SelectiveNet (trained c=${key})` : null });
    }
    ctx.keys.forEach(k => { const r = Viz.compare(ctx).find(x => x.key === k); points.push({ x: r.sn.coverage, y: r.sn.risk, color: C.sn }); });
    Viz.chart(el.querySelector("#b3-chart"), { series, points, xlim: [0.5, 1], ylim: [0, Math.max(0.12, sr.risk[sr.risk.length - 1] * 1.15)], vline: cov,
      xlabel: "coverage", ylabel: "risk (error among answered)", xfmt: v => Math.round(v * 100) + "%", yfmt: v => (100 * v).toFixed(0) + "%", height: 280 });
  }

  function table() {
    const rows = Viz.compare(ctx), ci = c => `[${(100 * c[0]).toFixed(2)}, ${(100 * c[1]).toFixed(2)}]`;
    el.querySelector("#b3-table").innerHTML = `
      <tr><th>coverage</th><th class="sr">Confidence only</th><th class="sn">SelectiveNet</th><th>gain (pts)</th><th>95% interval</th><th title="confidence rejection on SelectiveNet's own predictor">conf. on SN's f</th></tr>` +
      rows.map(r => {
        const s = Viz.sign(r.ciSR), d = 100 * (r.sr.risk - r.sn.risk);
        return `<tr><td>${Math.round(r.c * 100)}%</td><td>${pct(r.sr.risk, 2)}</td><td><b>${pct(r.sn.risk, 2)}</b></td>
          <td class="${s > 0 ? "good" : s < 0 ? "bad" : ""}">${d >= 0 ? "+" : ""}${d.toFixed(2)}</td><td>${ci(r.ciSR)}</td><td>${pct(r.sf.risk, 2)}</td></tr>`;
      }).join("");
    const signs = rows.map(r => Viz.sign(r.ciSR)), n = rows.length, better = signs.filter(s => s > 0).length, worse = signs.filter(s => s < 0).length;
    const kind = better === n ? "yes" : worse === n ? "no" : "maybe";
    const txt = better === n ? `SelectiveNet has lower risk at all ${n} coverages (95% intervals exclude 0).`
      : worse === n ? `Confidence rejection has lower risk at all ${n} coverages.`
      : `SelectiveNet is clearly better at ${better} of ${n} coverages, clearly worse at ${worse}; the rest are within noise.`;
    el.querySelector("#b3-verdict").innerHTML = Viz.verdict(kind, txt + " One training seed; intervals reflect test-set noise only.", ctx);
  }

  ctx.on(draw); table(); draw();
  addEventListener("resize", () => draw());
});
