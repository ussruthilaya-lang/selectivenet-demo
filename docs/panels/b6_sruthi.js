/* B6S: Critic block, Sruthilaya: is the gain real? does it hold when images degrade? is our reproduction faithful?   OWNER: Sruthilaya. */
Panels.register("b6s", function (el, ctx) {
  const { data } = ctx;
  el.innerHTML = `
    <div class="label">06c · CRITIC: SRUTHILAYA</div>
    <h3>Is the gain real? Does it survive bad images? Is our reproduction faithful?</h3>
    <div class="q" id="c3"></div><div class="q" id="c8"></div><div class="q" id="c9"></div>`;

  // ---- C3: noise vs real gain: a forest plot of the gain with its 95% interval -------------------------------------------
  (function c3() {
    const q = el.querySelector("#c3"), rows = Viz.compare(ctx);
    const lim = Math.max(1, ...rows.map(r => 100 * Math.max(Math.abs(r.ciSR[0]), Math.abs(r.ciSR[1])))) * 1.15, W = 520, L = 110, pw = W - L - 20, X = v => L + (v + lim) / (2 * lim) * pw;
    const rowH = 34, H = rows.length * rowH + 34;
    let svg = `<svg viewBox="0 0 ${W} ${H}" class="forest" role="img" aria-label="gain of SelectiveNet over confidence rejection with 95% intervals">
      <line x1="${X(0)}" y1="6" x2="${X(0)}" y2="${H - 26}" stroke="#9c9c9c" stroke-dasharray="4 4"/>`;
    rows.forEach((r, i) => {
      const y = 22 + i * rowH, d = 100 * (r.sr.risk - r.sn.risk), s = Viz.sign(r.ciSR), col = s > 0 ? "#e76624" : s < 0 ? "#dc3c3d" : "#9c9c9c";
      svg += `<text x="${L - 10}" y="${y + 4}" text-anchor="end" fill="#cfcfcf" font-size="12">${Math.round(r.c * 100)}% coverage</text>
        <line x1="${X(100 * r.ciSR[0])}" y1="${y}" x2="${X(100 * r.ciSR[1])}" y2="${y}" stroke="${col}" stroke-width="3" stroke-linecap="round"/>
        <circle cx="${X(d)}" cy="${y}" r="5.5" fill="${col}" stroke="#191919" stroke-width="2"/>
        <text x="${X(d)}" y="${y - 10}" text-anchor="middle" fill="#efefef" font-size="11">${d >= 0 ? "+" : ""}${d.toFixed(2)}</text>`;
    });
    svg += `<text x="${X(-lim * 0.55)}" y="${H - 8}" text-anchor="middle" fill="#9c9c9c" font-size="11">← confidence better</text>
      <text x="${X(lim * 0.55)}" y="${H - 8}" text-anchor="middle" fill="#9c9c9c" font-size="11">SelectiveNet better →</text></svg>`;
    const signs = rows.map(r => Viz.sign(r.ciSR)), n = rows.length, up = signs.filter(s => s > 0).length;
    const down = signs.filter(s => s < 0).length;
    const kind = up === n ? "yes" : down === n ? "no" : "maybe";
    const txt = up === n ? "At every coverage the 95% interval excludes 0 in SelectiveNet’s favour (test-set noise only)."
      : down === n ? "At every coverage the 95% interval excludes 0 the other way: SelectiveNet’s risk is higher than confidence rejection’s."
      : `SelectiveNet is clearly better at ${up}, clearly worse at ${down}, and within noise at ${n - up - down} of ${n} coverages.`;
    q.innerHTML = `<div class="qh"><b>C3</b> “Is the improvement real, or noise?”</div>
      <div class="qb"><p class="ev">Risk of confidence rejection minus risk of SelectiveNet, in percentage points, with a 95% bootstrap interval over test images.</p>${svg}
      ${Viz.verdict(kind, txt + " Seed-to-seed variation is not measured: one training run each.", ctx)}</div>`;
  })();

  // ---- C8: from the corruption extension (data/shift.json) ----------------------------------------------------------------
  const c8 = el.querySelector("#c8");
  c8.innerHTML = `<div class="qh"><b>C8</b> “Does it still work when images get worse?”</div><div class="qb" id="c8b"></div>`;
  const get = u => fetch(u).then(r => { if (!r.ok) throw 0; return r.json(); });
  get("data/shift.json").catch(() => get("data-mock/shift.json")).then(S => {
    c8.querySelector("#c8b").innerHTML = `<p class="ev">Thresholds fixed on clean images; results at the worst severity of each corruption (panel 07):</p>
      <table class="tbl"><tr><th></th><th>answered: SelectiveNet</th><th>answered: confidence</th><th>wrong among answered: SelectiveNet</th><th>wrong among answered: confidence</th></tr>` +
      S.kinds.map(k => { const c = S.curves[k], n = c.levels.length - 1;
        return `<tr><td>${k}</td><td>${Viz.pct(c.cov_SN[n])}</td><td>${Viz.pct(c.cov_SR[n])}</td><td>${Viz.riskOf(c.risk_SN[n], c.cov_SN[n])}</td><td>${Viz.riskOf(c.risk_SR[n], c.cov_SR[n])}</td></tr>`; }).join("") + `</table>` + Viz.shiftVerdict(S);
  }, () => { c8.querySelector("#c8b").innerHTML = Viz.verdict("maybe", "Not tested yet: run python -m selectivenet.shift to produce the corruption results.", null); });

  // ---- C9: how faithful is the reproduction --------------------------------------------------------------------------------
  (function c9() {
    const ep = [...new Set(ctx.keys.map(k => (data.selectivenet[k].meta || {}).epochs))].filter(Boolean);
    const chip = (a, b, c) => `<div class="chip"><small>${a}</small><b>${b}</b><span>${c}</span></div>`;
    el.querySelector("#c9").innerHTML = `<div class="qh"><b>C9</b> “Is this a faithful reproduction of the paper?”</div>
      <div class="qb"><div class="chips">${chip("training length", ep.length ? ep.join("/") + " epochs" : "40 epochs", "paper: 300")}${chip("network", "small VGG-style", "paper: VGG-16")}
        ${chip("training runs", "1 seed each", "paper: repeated runs")}${chip("data", "CIFAR-10 only", "paper: 4 datasets")}</div>
        ${Viz.verdict("maybe", "Absolute error rates are higher than the paper’s, and these differences could change the size of the gap between methods.", null)}</div>`;
  })();
});
