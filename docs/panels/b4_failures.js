/* B4: what messes it up.  OWNER: Sruthilaya (Demoer).
 * At the current coverage: per class, how often each method refuses and how often its answers are wrong; plus the most common confusions among answered mistakes. */
Panels.register("b4", function (el, ctx) {
  const { C, data, state } = ctx, pct = Viz.pct, nC = ctx.classes.length;
  el.innerHTML = `
    <div class="label">05 · WHAT MESSES IT UP</div>
    <h2>Where does it fail?</h2>
    <div class="fx"><div id="b4-classes"></div><div id="b4-pairs"></div></div>`;

  const short = n => ({ airplane: "plane", automobile: "car" }[n] || n);
  const bar = (v, max, color) => `<i style="width:${Math.min(100, 100 * v / max).toFixed(1)}%;background:${color}"></i>`;

  function draw() {
    const d = ctx.derive(state.coverage), key = d.key, y = ctx.y, N = y.length, SNp = data.selectivenet[key].test_pred, SRp = data.baseline.test_pred;
    const stat = (accept, err) => Array.from({ length: nC }, (_, c) => {
      let n = 0, ref = 0, ans = 0, bad = 0;
      for (let i = 0; i < N; i++) if (y[i] === c) { n++; if (accept[i]) { ans++; bad += err[i]; } else ref++; }
      return { refused: n ? ref / n : 0, risk: ans ? bad / ans : 0 };
    });
    const sn = stat(d.sn.accept, ctx.errSN[key]), sr = stat(d.sr.accept, ctx.errSR);
    const maxRef = Math.max(0.01, ...sn.map(s => s.refused), ...sr.map(s => s.refused)), maxRisk = Math.max(0.01, ...sn.map(s => s.risk), ...sr.map(s => s.risk));
    el.querySelector("#b4-classes").innerHTML = `
      <div class="fxh"><span>class</span><span>refused</span><span>wrong among answered</span></div>` +
      ctx.classes.map((nm, c) => `<div class="fxr"><span>${short(nm)}</span>
        <div class="fxb"><div title="SelectiveNet ${pct(sn[c].refused)}">${bar(sn[c].refused, maxRef, C.sn)}</div><div title="Confidence ${pct(sr[c].refused)}">${bar(sr[c].refused, maxRef, C.sr)}</div></div>
        <div class="fxb"><div title="SelectiveNet ${pct(sn[c].risk)}">${bar(sn[c].risk, maxRisk, C.sn)}</div><div title="Confidence ${pct(sr[c].risk)}">${bar(sr[c].risk, maxRisk, C.sr)}</div></div></div>`).join("") +
      `<div class="legend"><i style="background:${C.sn}"></i> SelectiveNet &nbsp; <i style="background:${C.sr}"></i> confidence only &nbsp; · at ${Math.round(state.coverage * 100)}% coverage</div>`;

    const use = state.view === "sr" ? { acc: d.sr.accept, pred: SRp, err: ctx.errSR, name: "confidence only" } : { acc: d.sn.accept, pred: SNp, err: ctx.errSN[key], name: "SelectiveNet" };
    const pairs = new Map();
    for (let i = 0; i < N; i++) if (use.acc[i] && use.err[i]) { const k = y[i] * nC + use.pred[i]; pairs.set(k, (pairs.get(k) || 0) + 1); }
    const top = [...pairs.entries()].sort((a, b) => b[1] - a[1]).slice(0, 6), mx = top.length ? top[0][1] : 1;
    el.querySelector("#b4-pairs").innerHTML = `<div class="fxh"><span>most common mix-ups (${use.name}, answered but wrong)</span></div>` +
      top.map(([k, n]) => `<div class="fxr pr"><span>${short(ctx.classes[Math.floor(k / nC)])} → ${short(ctx.classes[k % nC])}</span><div class="fxb"><div>${bar(n, mx, "#9c9c9c")}</div></div><em>${n}</em></div>`).join("");
  }
  ctx.on(draw); draw();
});
