/* B6D: Critic block, Divya: is it the head or the features? one model per coverage? can you trust the scores?   OWNER: Divya.
 * First draft by Sruthilaya; reviewed/edited by Divya (C5 verdict now includes the baseline, C7 adds the
 * "ranking, not probability" check, coverage-bound wording softened).
 * Evidence is computed live from the saved results; verdicts are rule-based (see each rule in the code). */
Panels.register("b6d", function (el, ctx) {
  const { C, data, Core } = ctx, pct = Viz.pct;
  el.innerHTML = `
    <div class="label">CRITIC: DIVYA</div>
    <h3>Is it the head or the features? One model per coverage? Can you trust the scores?</h3>
    <div class="q" id="c4"></div><div class="q" id="c5"></div><div class="q" id="c7"></div>`;

  // ---- C4: abstain head vs better features ------------------------------------------------------------------------------
  // ciSF = risk(confidence on SN's f) - risk(SN's g): positive = the g head helps (see Viz.compare).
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
  // Worth it only if (a) each SelectiveNet is best at its own coverage AND (b) it beats the single baseline there.
  (function c5() {
    const q = el.querySelector("#c5"), keys = ctx.keys, cols = keys.map(Number), B = data.baseline, n = keys.length;
    const cell = (S, err, scoreT, scoreV, c) => Core.selective(S[scoreT], err, Core.calibrate(S[scoreV], c)).risk;
    const M = keys.map(tk => cols.map(c => cell(data.selectivenet[tk], ctx.errSN[tk], "test_g", "val_g", c)));
    const base = cols.map(c => Core.selective(B.test_sr, ctx.errSR, Core.calibrate(B.val_sr, c)).risk);
    const best = cols.map((_, j) => M.reduce((bi, row, i) => row[j] < M[bi][j] ? i : bi, 0));
    const diag = keys.filter((_, i) => best[i] === i).length;                      // rows == columns: i-th row trained for i-th coverage
    const beats = cols.filter((_, j) => M[j][j] < base[j]).length;                 // own-coverage model vs one baseline model
    const kind = diag === n && beats === n ? "yes" : beats === 0 ? "no" : "maybe";
    const own = diag === n ? "Each SelectiveNet is best at the coverage it was trained for"
      : diag === 0 ? "No SelectiveNet is best at its own coverage" : `Only ${diag} of ${n} SelectiveNets are best at their own coverage`;
    const vsBase = beats === n ? "and each beats the single confidence model there, so training per coverage pays off."
      : beats === 0 ? "and the single confidence model is as good or better at every coverage, so one model per coverage is not worth it here."
      : `and only ${beats} of ${n} beat the single confidence model at their own coverage.`;
    q.innerHTML = `<div class="qh"><b>C5</b> “It needs a separate model for every coverage. Is that worth it?”</div>
      <div class="qb"><p class="ev">Risk when a model trained for one coverage is used at another (rows = trained for, columns = used at). The baseline is one model for every column.</p>
      <table class="tbl"><tr><th></th>${cols.map(c => `<th>used at ${Math.round(c * 100)}%</th>`).join("")}</tr>` +
      keys.map((k, i) => `<tr><td>SelectiveNet trained for ${Math.round(k * 100)}%</td>${M[i].map((v, j) => `<td class="${best[j] === i ? "good" : ""}">${pct(v, 2)}</td>`).join("")}</tr>`).join("") +
      `<tr class="sr"><td>Confidence only (one model)</td>${base.map(v => `<td>${pct(v, 2)}</td>`).join("")}</tr></table>
      ${Viz.verdict(kind, `${own}, ${vsBase} Differences may be within noise: one training seed, no intervals here.`, ctx)}</div>`;
  })();

  // ---- C7: can you trust the scores? (a) coverage hits its target, (b) scores rank but are not probabilities -----------
  (function c7() {
    const q = el.querySelector("#c7"), nVal = data.selectivenet[ctx.keys[0]].val_g.length;
    const eps = Math.sqrt(Math.log(2 / 0.05) / (2 * nVal));
    const rows = ctx.keys.map(k => {
      const c = +k, S = data.selectivenet[k], raw = S.test_g.reduce((a, v) => a + (v >= 0 ? 1 : 0), 0) / S.test_g.length;
      const cal = Core.selective(S.test_g, ctx.errSN[k], Core.calibrate(S.val_g, c)).coverage;
      return { c, raw, cal };
    });
    const worst = Math.max(...rows.map(r => Math.abs(r.raw - r.c))), kind = worst <= 0.02 ? "yes" : worst > 0.05 ? "no" : "maybe";
    const txt = kind === "yes" ? "The paper’s rule (answer if g ≥ 0.5) lands within 2 points of the target at every coverage."
      : `The paper’s rule (answer if g ≥ 0.5) misses the target by up to ${(100 * worst).toFixed(1)} points, so we calibrate a threshold on held-out images instead.`;

    // (b) reliability: within each score range, is the share of correct answers close to the average score?
    const kMax = ctx.keys.reduce((a, k) => (+k > +a ? k : a)), sig = v => 1 / (1 + Math.exp(-v));
    const edges = [0, 0.5, 0.8, 0.95, 0.99, 1.0001];
    const reliab = (score, err) => {
      const bins = edges.slice(0, -1).map(() => ({ n: 0, s: 0, ok: 0 }));
      for (let i = 0; i < score.length; i++) {
        const v = score[i]; let b = 0;
        while (b < bins.length - 1 && v >= edges[b + 1]) b++;
        bins[b].n++; bins[b].s += v; bins[b].ok += 1 - err[i];
      }
      const gap = bins.reduce((a, x) => x.n >= 100 ? Math.max(a, Math.abs(x.ok / x.n - x.s / x.n)) : a, 0);   // worst score range with >=100 images
      return { bins, gap };
    };
    const RG = reliab(Array.from(data.selectivenet[kMax].test_g, sig), ctx.errSN[kMax]);
    const RS = reliab(data.baseline.test_sr, ctx.errSR);
    const gap = Math.max(RG.gap, RS.gap), kind2 = gap <= 0.02 ? "yes" : gap > 0.05 ? "no" : "maybe";
    const txt2 = kind2 === "yes" ? `Read as probabilities the scores are roughly right (worst score range off by ${(100 * gap).toFixed(1)} points).`
      : kind2 === "maybe" ? `Close but not exact: in the worst score range the share of correct answers is off by ${(100 * gap).toFixed(1)} points. Safer to use the scores only for ranking.`
      : `Don’t read the scores as probabilities: in the worst score range the share of correct answers is off by ${(100 * gap).toFixed(1)} points. They are only good for ranking images.`;
    const cellB = x => x.n ? `<td>${x.n}</td><td>${pct(x.s / x.n)}</td><td>${pct(x.ok / x.n)}</td>` : `<td>0</td><td>–</td><td>–</td>`;
    const lab = i => `${edges[i]}–${Math.min(1, edges[i + 1])}`;

    q.innerHTML = `<div class="qh"><b>C7</b> “Can you trust the scores? Does the penalty really give the coverage you asked for?”</div>
      <div class="qb"><p class="ev">Coverage actually reached on the test set. Calibrated coverage should land within ±${(100 * eps).toFixed(1)} points of the target
        (95% confidence, assuming test images resemble the ${nVal.toLocaleString()} calibration images).</p>
      <table class="tbl"><tr><th>target</th><th>g ≥ 0.5 (paper’s rule)</th><th>calibrated threshold</th></tr>` +
      rows.map(r => `<tr><td>${Math.round(r.c * 100)}%</td><td class="${Math.abs(r.raw - r.c) > 0.02 ? "bad" : "good"}">${pct(r.raw)}</td><td>${pct(r.cal)}</td></tr>`).join("") +
      `</table>${Viz.verdict(kind, txt, ctx)}
      <p class="ev">Are the scores probabilities? If a score of 0.9 meant “90% likely right”, the last two columns would match.
        SelectiveNet trained for ${Math.round(kMax * 100)}%, its g as sigmoid; baseline, its max softmax.</p>
      <table class="tbl"><tr><th rowspan="2">score range</th><th colspan="3">SelectiveNet g</th><th colspan="3">baseline confidence</th></tr>
        <tr><th>images</th><th>avg score</th><th>actually right</th><th>images</th><th>avg score</th><th>actually right</th></tr>` +
      RG.bins.map((x, i) => `<tr><td>${lab(i)}</td>${cellB(x)}${cellB(RS.bins[i])}</tr>`).join("") +
      `</table>${Viz.verdict(kind2, txt2, ctx)}</div>`;
  })();
  Viz.foldTables(el, "Show the table");
});
