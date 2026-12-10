/* Tab 4, "Results": three pictures and a conclusion, nothing else. OWNER: Sruthilaya.
 * 1) same coverage, who is wrong less (our measured runs, from the loaded results); 2) five independent comparisons at 90% (data/study.json);
 * 3) the same SelectiveNet scored with g and with its own confidence at 80% (data/study.json). Every number is computed, none typed. */
Panels.register("b4r", function (el, ctx) {
  const C = ctx.C, p1 = x => (100 * x).toFixed(2), rows = Viz.compare(ctx).filter(r => [0.7, 0.8, 0.9].includes(r.c));
  const mx = Math.max(...rows.flatMap(r => [r.sr.risk, r.sn.risk]));
  const bars = rows.map(r => `<div class="r-grp"><div class="r-pair">
      <div class="r-b"><b>${p1(r.sr.risk)}</b><i style="height:${(130 * r.sr.risk / mx).toFixed(0)}px;background:${C.sr}"></i></div>
      <div class="r-b"><b>${p1(r.sn.risk)}</b><i style="height:${(130 * r.sn.risk / mx).toFixed(0)}px;background:${C.sn}"></i></div></div>
      <span>${Math.round(100 * r.c)}% coverage</span><em class="${r.sn.risk - r.sr.risk >= 0.005 ? "bad-t" : ""}">${r.sn.risk > r.sr.risk ? "+" : ""}${p1(r.sn.risk - r.sr.risk)} pts</em></div>`).join("");
  el.innerHTML = `
    <div class="label">RESULTS</div>
    <h2>Same coverage: who is wrong less often?</h2>
    <div class="r-cards">
      <div class="r-card"><h3>1 · Confidence wins</h3>
        <div class="r-key"><i style="background:${C.sr}"></i>confidence <i style="background:${C.sn}"></i>SelectiveNet</div>
        <div class="r-bars">${bars}</div><small>% of answered images that are wrong (lower is better). The paper reports SelectiveNet ahead.</small></div>
      <div class="r-card"><h3>2 · Not a fluke</h3><p class="r-q">Could the gap be luck of one training run? We retrained with new random starts, by different people, and for longer.</p><div id="r-pairs"></div>
        <small>Each dot: how many more wrong answers per 100 SelectiveNet makes than confidence, at 90% coverage; the line is the 95% interval. Right of 0 means SelectiveNet is worse. All five are right of 0.</small></div>
      <div class="r-card"><h3>3 · The weak part is g</h3><div id="r-head"></div>
        <small>Same trained SelectiveNet at 80% coverage, ranked by g or by its own confidence.</small></div>
    </div>
    <div class="r-concl"><b>Conclusion.</b> In our small CIFAR-10 setup, learning to abstain did not beat thresholding confidence at 80% and 90% coverage (no clear difference at 70%). Longer training and more runs did not change it. The classifier is fine; the learned selection head g is the weak part.
      <span>Where g does help: it notices blurred and misty images better than confidence (Extension tab).</span></div>`;
  fetch("data/study.json").then(r => r.json()).then(S => {
    const nm = l => l.startsWith("Sruthilaya, 300") ? "Trained 300 epochs (paper length)" : l.startsWith("Sruthilaya, seed") ? "New random start (seed " + l.match(/seed (\d)/)[1] + ")" : l.startsWith("Reina") ? "Reina’s run, same settings" : "Divya’s run, same settings";
    const lo = Math.min(0, ...S.pairs.map(q => -q.ci[1])), hi = Math.max(...S.pairs.map(q => -q.ci[0])) * 1.08, X = v => (100 * (v - lo) / (hi - lo)).toFixed(1);
    el.querySelector("#r-pairs").innerHTML = `<div class="r-dots">${S.pairs.map(q => `<div class="r-dot"><span>${nm(q.label)}</span>
      <div class="r-axis"><u style="left:${X(0)}%"></u><s style="left:${X(-q.ci[1])}%;width:${(X(-q.ci[0]) - X(-q.ci[1])).toFixed(1)}%"></s><i style="left:${X(-q.gap)}%"></i></div>
      <b>+${(-100 * q.gap).toFixed(2)}</b></div>`).join("")}</div><div class="r-zero"><span>white line = 0 (same) · further right = SelectiveNet worse</span></div>`;
    const h = S.head80; if (!h) return; const m = Math.max(h.baseline_conf, h.selectivenet_g, h.selectivenet_own_conf);
    const row = (t, v, col) => `<div class="r-h"><span>${t}</span><div><i style="width:${100 * v / m}%;background:${col}"></i></div><b>${p1(v)}%</b></div>`;
    el.querySelector("#r-head").innerHTML = row("Baseline, confidence", h.baseline_conf, C.sr) + row("SelectiveNet, ranked by g", h.selectivenet_g, C.sn) + row("SelectiveNet, ranked by its own confidence", h.selectivenet_own_conf, "#9a7cf0");
  });
});
