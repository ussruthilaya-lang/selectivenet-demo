/* B6R: Critic block, Reina: why abstain? why this paper? what does refusing cost?   OWNER: Reina.
 * First draft by Sruthilaya on Reina's behalf: Reina reviews, edits the wording of each question and verdict rule.
 * Each question = the skeptic's argument -> live evidence from the saved results -> a verdict computed BY RULE from that evidence
 * (so it cannot be written before the data exists, and it changes if the data changes). */
Panels.register("b6r", function (el, ctx) {
  const { C, data, Core, state } = ctx, pct = Viz.pct;
  el.innerHTML = `
    <div class="label">06a · CRITIC: REINA</div>
    <h3>Why abstain? Why this paper? What does refusing cost?</h3>
    <div class="q" id="c1"></div><div class="q" id="c2"></div><div class="q" id="c6"></div>`;

  // ---- C1 ---------------------------------------------------------------------------------------------------------------
  (function c1() {
    const q = el.querySelector("#c1"), B = data.baseline, N = ctx.y.length;
    const wrong = []; let high = 0, nWrong = 0;
    for (let i = 0; i < N; i++) if (ctx.errSR[i]) { nWrong++; if (B.test_sr[i] >= 0.95) high++; }
    data.sample.forEach((i, k) => { if (ctx.errSR[i]) wrong.push([B.test_sr[i], k]); });
    wrong.sort((a, b) => b[0] - a[0]);
    const full = nWrong / N;
    q.innerHTML = `<div class="qh"><b>C1</b> “More training fixes the errors. Why must a model ever say no?”</div>
      <div class="qb"><p class="ev">Answering everything, the baseline is wrong on <b>${pct(full)}</b> of images. The images it is <em>most sure</em> about but gets wrong:</p>
      <div class="thumbs" id="c1t"></div></div>`;
    const t = q.querySelector("#c1t");
    wrong.slice(0, 8).forEach(([conf, k]) => { const f = document.createElement("figure"); f.append(Viz.thumb(ctx, k, 56)); f.insertAdjacentHTML("beforeend", `<figcaption>${(100 * conf).toFixed(0)}%<br><small>${ctx.classes[data.y[data.sample[k]]]} → ${ctx.classes[B.test_pred[data.sample[k]]]}</small></figcaption>`); t.append(f); });
    q.insertAdjacentHTML("beforeend", `<div class="qb"><p class="ev"><b>${high.toLocaleString()}</b> of its ${nWrong.toLocaleString()} mistakes carry ≥95% confidence, so a confidence threshold cannot catch them.</p>` +
      Viz.verdict("maybe", "Mistakes persist even at high confidence in this model, but we trained one length only, so whether more training removes them is untested.", ctx) + `</div>`);
  })();

  // ---- C2 ---------------------------------------------------------------------------------------------------------------
  function c2() {
    const q = el.querySelector("#c2"), d = ctx.derive(state.coverage), key = d.key;
    const only = (a, b, errA) => { let n = 0, bad = 0; for (let i = 0; i < a.length; i++) if (a[i] && !b[i]) { n++; bad += errA[i]; } return { n, p: n ? bad / n : 0 }; };
    const sn = only(d.sn.accept, d.sr.accept, ctx.errSN[key]), sr = only(d.sr.accept, d.sn.accept, ctx.errSR);
    const pool = (sn.p * sn.n + sr.p * sr.n) / Math.max(1, sn.n + sr.n), se = Math.sqrt(Math.max(1e-12, pool * (1 - pool) * (1 / Math.max(1, sn.n) + 1 / Math.max(1, sr.n))));
    const z = (sr.p - sn.p) / se, mx = Math.max(sn.p, sr.p, 0.01);
    const kind = sn.n < 30 || sr.n < 30 ? "maybe" : z > 1.96 ? "yes" : z < -1.96 ? "no" : "maybe";
    const txt = sn.n < 30 || sr.n < 30 ? "Too few images where they disagree."
      : kind === "yes" ? "On images where they disagree, SelectiveNet’s extra answers are right more often."
      : kind === "no" ? "On images where they disagree, confidence rejection’s extra answers are right more often."
      : "On images where they disagree, neither method’s extra answers are clearly better.";
    q.innerHTML = `<div class="qh"><b>C2</b> “Just treat low confidence as a no. Why do we need this paper?”</div>
      <div class="qb"><p class="ev">At ${Math.round(state.coverage * 100)}% coverage the two methods disagree on some images. Error rate of the answers only one of them gives:</p>
        <div class="pb"><span>only SelectiveNet answers <small>(${sn.n.toLocaleString()})</small></span><div><i style="width:${100 * sn.p / mx}%;background:${C.sn}"></i></div><em>${pct(sn.p)}</em></div>
        <div class="pb"><span>only confidence answers <small>(${sr.n.toLocaleString()})</small></span><div><i style="width:${100 * sr.p / mx}%;background:${C.sr}"></i></div><em>${pct(sr.p)}</em></div>
        ${Viz.verdict(kind, txt + " (The two models also differ in their predictors.)", ctx)}</div>`;
  }

  // ---- C6 ---------------------------------------------------------------------------------------------------------------
  let w = 10;
  function c6() {
    const q = el.querySelector("#c6"), key = ctx.snKey(state.coverage);
    const cu = Viz._cu || (Viz._cu = {});
    const sr = cu.sr || (cu.sr = Core.rcCurve(data.baseline.test_sr, ctx.errSR)), sn = cu["sn" + key] || (cu["sn" + key] = Core.rcCurve(data.selectivenet[key].test_g, ctx.errSN[key]));
    const xs = [], ySR = [], ySN = []; let best = { sr: [0, 1], sn: [0, 1] };
    const cost = (curve, c) => c * Core.riskAt(curve, c) * w + (1 - c);        // per image: wrong answer costs w, a hand-off costs 1, answers that are right cost 0
    for (let c = 0.3; c <= 1.0001; c += 0.01) {
      xs.push(c); const a = cost(sr, c), b = cost(sn, c); ySR.push(a); ySN.push(b);
      if (a < best.sr[1]) best.sr = [c, a]; if (b < best.sn[1]) best.sn = [c, b];
    }
    const all = { sr: cost(sr, 1), sn: cost(sn, 1) };
    if (!q.querySelector("canvas")) q.innerHTML = `<div class="qh"><b>C6</b> “Refusing isn’t free. Who handles the refused images?”</div>
      <div class="qb"><div class="controls"><label>A wrong answer costs <output id="c6o"></output> × a hand-off <input id="c6s" type="range" min="0" max="100" value="50"></label></div>
      <div class="chartwrap"><canvas id="c6c"></canvas></div><p class="ev" id="c6t"></p><div id="c6v"></div></div>`;
    q.querySelector("#c6o").textContent = w < 10 ? w.toFixed(1) : Math.round(w);
    Viz.chart(q.querySelector("#c6c"), { series: [{ x: xs, y: ySR, color: C.sr, label: "Confidence only" }, { x: xs, y: ySN, color: C.sn, label: `SelectiveNet (c=${key})` }],
      points: [{ x: best.sr[0], y: best.sr[1], color: C.sr }, { x: best.sn[0], y: best.sn[1], color: C.sn }],
      xlim: [0.3, 1], ylim: [0, Math.max(...ySR, ...ySN) * 1.05], xlabel: "coverage (what the model answers)", ylabel: "cost per image", height: 220,
      xfmt: v => Math.round(v * 100) + "%", yfmt: v => v.toFixed(2) });
    q.querySelector("#c6t").innerHTML = `Cheapest coverage — confidence only: <b>${Math.round(best.sr[0] * 100)}%</b> (cost ${best.sr[1].toFixed(2)}) · SelectiveNet: <b>${Math.round(best.sn[0] * 100)}%</b> (cost ${best.sn[1].toFixed(2)}) · answering everything costs ${all.sr.toFixed(2)} / ${all.sn.toFixed(2)}.`;
    const gap = best.sr[1] - best.sn[1], ans = best.sn[0] >= 0.995 && best.sr[0] >= 0.995;
    q.querySelector("#c6v").innerHTML = ans ? Viz.verdict("maybe", "At this cost ratio a mistake is cheap enough that answering everything is best: abstaining does not pay.", ctx)
      : Viz.verdict(Math.abs(gap) < 0.005 ? "maybe" : gap > 0 ? "yes" : "no",
        Math.abs(gap) < 0.005 ? "Both methods are about equally cheap at this cost ratio." : gap > 0 ? "SelectiveNet reaches a lower total cost at this cost ratio." : "Confidence rejection reaches a lower total cost at this cost ratio.", ctx);
    const s = q.querySelector("#c6s"); s.oninput = () => { w = Math.pow(10, s.value / 50); c6(); };
  }

  ctx.on(() => { c2(); c6(); }); c2(); c6();
});
