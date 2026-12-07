/* B6D: Critic block, Divya: is it the head or the features? one model per coverage? can you trust the scores?   OWNER: Divya.
 * First draft by Sruthilaya on Divya's behalf: Divya reviews, edits the questions and the verdict rules.
 * Evidence is computed live from the saved results; verdicts are rule-based (see each rule in the code). */
Panels.register("b6d", function (el, ctx) {
  const { C, data, Core } = ctx, pct = Viz.pct;
  el.innerHTML = `
    <div class="label">06b · CRITIC: DIVYA</div>
    <h3>Is it the head or the features? One model per coverage? Can you trust the scores?</h3>
    <div class="q" id="c4"></div><div class="q" id="c5"></div><div class="q" id="c7"></div>`;

  // ---- C4: abstain head vs better features ------------------------------------------------------------------------------
  (function c4() {
    const q = el.querySelector("#c4"), rows = Viz.compare(ctx), mx = Math.max(...rows.flatMap(r => [r.sr.risk, r.sf.risk, r.sn.risk]));
    const bar = (v, color, name) => `<div class="pb"><span>${name}</span><div><i style="width:${100 * v / mx}%;background:${color}"></i></div><em>${pct(v, 2)}</em></div>`;
    const signs = rows.map(r => Viz.sign(r.ciSF)), n = rows.length, up = signs.filter(s => s > 0).length, down = signs.filter(s => s < 0).length;
    const kind = up === n ? "yes" : up === 0 ? "no" : "maybe";
    const txt = up === n ? "Its selection head beats plain confidence on its own predictor at every coverage (95% intervals exclude 0)."
      : up === 0 ? `Confidence on SelectiveNet’s own predictor does ${down ? "as well or better" : "about as well"} at every coverage: the gain looks like the predictor, not the head.`
      : `The head clearly helps at ${up} of ${n} coverages; at the others it is within noise.`;
    q.innerHTML = `<div class="qh"><b>C4</b> “Is the gain from the abstain head, or just better features?”</div>
      <div class="qb"><p class="ev">Risk at the same coverage. The middle bar uses <em>confidence</em> but on SelectiveNet’s own predictor, which separates the head from the features.
        <a href="https://arxiv.org/abs/2206.09034" target="_blank" rel="noopener">Feng et al. 2023 ↗</a> argue the latter explains such gains.</p>
      ${rows.map(r => `<div class="grp"><b>${Math.round(r.c * 100)}% coverage</b>${bar(r.sr.risk, C.sr, "confidence, baseline")}${bar(r.sf.risk, "#6d8fb8", "confidence, SelectiveNet's f")}${bar(r.sn.risk, C.sn, "SelectiveNet's g head")}</div>`).join("")}
      ${Viz.verdict(kind, txt + " One training seed.", ctx)}</div>`;
  })();

  // ---- C5: one model per coverage ---------------------------------------------------------------------------------------
  (function c5() {
    const q = el.querySelector("#c5"), keys = ctx.keys, cols = keys.map(Number), B = data.baseline;
    const cell = (S, err, scoreT, scoreV, c) => Core.selective(S[scoreT], err, Core.calibrate(S[scoreV], c)).risk;
    const M = keys.map(tk => cols.map(c => cell(data.selectivenet[tk], ctx.errSN[tk], "test_g", "val_g", c)));
    const base = cols.map(c => Core.selective(B.test_sr, ctx.errSR, Core.calibrate(B.val_sr, c)).risk);
    const best = cols.map((_, j) => M.reduce((bi, row, i) => row[j] < M[bi][j] ? i : bi, 0));
    const diag = keys.filter((_, i) => best[i] === i).length;                      // rows == columns: i-th row trained for i-th coverage
    const kind = diag === keys.length ? "yes" : diag === 0 ? "no" : "maybe";
    const txt = diag === keys.length ? "Each model is best at the coverage it was trained for." : diag === 0 ? "No model is best at its own coverage: training for a specific coverage did not pay off here."
      : `Only ${diag} of ${keys.length} models are best at their own coverage.`;
    q.innerHTML = `<div class="qh"><b>C5</b> “It needs a separate model for every coverage. Is that worth it?”</div>
      <div class="qb"><p class="ev">Risk when a model trained for one coverage is used at another (rows = trained for, columns = used at). The baseline is one model for every column.</p>
      <table class="tbl"><tr><th></th>${cols.map(c => `<th>used at ${Math.round(c * 100)}%</th>`).join("")}</tr>` +
      keys.map((k, i) => `<tr><td>SelectiveNet trained for ${Math.round(k * 100)}%</td>${M[i].map((v, j) => `<td class="${best[j] === i ? "good" : ""}">${pct(v, 2)}</td>`).join("")}</tr>`).join("") +
      `<tr class="sr"><td>Confidence only (one model)</td>${base.map(v => `<td>${pct(v, 2)}</td>`).join("")}</tr></table>${Viz.verdict(kind, txt, ctx)}</div>`;
  })();

  // ---- C7: can you trust the scores / does the penalty hit its target -----------------------------------------------------
  (function c7() {
    const q = el.querySelector("#c7"), eps = Math.sqrt(Math.log(2 / 0.05) / (2 * data.selectivenet[ctx.keys[0]].val_g.length));
    const rows = ctx.keys.map(k => {
      const c = +k, S = data.selectivenet[k], raw = S.test_g.reduce((a, v) => a + (v >= 0 ? 1 : 0), 0) / S.test_g.length;
      const cal = Core.selective(S.test_g, ctx.errSN[k], Core.calibrate(S.val_g, c)).coverage;
      return { c, raw, cal };
    });
    const worst = Math.max(...rows.map(r => Math.abs(r.raw - r.c))), kind = worst <= 0.02 ? "yes" : worst > 0.05 ? "no" : "maybe";
    const txt = kind === "yes" ? "The paper’s rule (answer if g ≥ 0.5) lands within 2 points of the target at every coverage."
      : `The paper’s rule (answer if g ≥ 0.5) misses the target by up to ${(100 * worst).toFixed(1)} points, so we calibrate a threshold on held-out images instead.`;
    q.innerHTML = `<div class="qh"><b>C7</b> “Can you trust the scores? Does the penalty really give the coverage you asked for?”</div>
      <div class="qb"><p class="ev">Coverage actually reached on the test set. Calibrated coverage is guaranteed within ±${(100 * eps).toFixed(1)} points (95%).</p>
      <table class="tbl"><tr><th>target</th><th>g ≥ 0.5 (paper’s rule)</th><th>calibrated threshold</th></tr>` +
      rows.map(r => `<tr><td>${Math.round(r.c * 100)}%</td><td class="${Math.abs(r.raw - r.c) > 0.02 ? "bad" : "good"}">${pct(r.raw)}</td><td>${pct(r.cal)}</td></tr>`).join("") +
      `</table>${Viz.verdict(kind, txt, ctx)}</div>`;
  })();
});
