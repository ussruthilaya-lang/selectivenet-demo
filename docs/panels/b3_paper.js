/* Tab 3: what the paper reports next to what we measured. OWNER: Sruthilaya.
 * PAPER numbers are copied from Table 2 of Geifman & El-Yaniv (ICML 2019), CIFAR-10, "selective risk (0-1% error)", checked against the PDF.
 * OURS are computed here from the loaded results. Never mix the two without the labels. */
Panels.register("b3p", function (el, ctx) {
  const PAPER = { 0.7: { sr: 0.42, sn: 0.32 }, 0.8: { sr: 1.05, sn: 0.86 }, 0.9: { sr: 2.89, sn: 2.43 } }, PAPER_FULL = 6.79;
  const rows = Viz.compare(ctx).filter(r => PAPER[r.c]), p = x => x.toFixed(2) + "%";
  const ourFull = 100 * ctx.errSR.reduce((a, b) => a + b, 0) / ctx.errSR.length;
  const rel = (sr, sn) => 100 * (sr - sn) / sr;
  const body = rows.map(r => {
    const P = PAPER[r.c], osr = 100 * r.sr.risk, osn = 100 * r.sn.risk;
    return `<tr><td>${Math.round(r.c * 100)}%</td><td>${p(P.sr)}</td><td>${p(P.sn)}</td><td class="${P.sn < P.sr ? "good" : "bad"}">${rel(P.sr, P.sn).toFixed(0)}% lower</td>
      <td>${p(osr)}</td><td>${p(osn)}</td><td class="${osn < osr ? "good" : "bad"}">${Math.abs(rel(osr, osn)).toFixed(0)}% ${osn < osr ? "lower" : "higher"}</td></tr>`; }).join("");
  const agree = rows.every(r => r.sn.risk < r.sr.risk);
  el.innerHTML = `
    <div class="label">THE PAPER’S RESULT</div>
    <h2>What the paper reports, and what we got</h2>
    <p class="lede">Mistakes among the answered images (selective risk), at the same coverage, on CIFAR-10. Lower is better.</p>
    <div class="tablewrap"><table class="tbl">
      <tr><th rowspan="2">coverage</th><th colspan="3" class="grp">Paper (Table 2)</th><th colspan="3" class="grp">Our reproduction</th></tr>
      <tr><th>confidence</th><th>SelectiveNet</th><th>SelectiveNet is</th><th>confidence</th><th>SelectiveNet</th><th>SelectiveNet is</th></tr>${body}</table></div>
    <p class="note">Paper: VGG-16, 300 epochs, ${PAPER_FULL}% error with no refusing. Ours: a smaller VGG-style network, 40 epochs, ${ourFull.toFixed(2)}% error with no refusing, a first training run (repeated, and trained longer, in the Extension tab). Paper values are quoted from the paper; ours are measured on the 10,000 CIFAR-10 test images.</p>
    ${Viz.verdict(agree ? "yes" : "no", agree ? "We reproduce the paper’s direction: SelectiveNet is better at every coverage shown." : "We do <em>not</em> reproduce the paper’s advantage: the paper has SelectiveNet lower at every coverage, ours has it higher. Training for the paper’s 300 epochs did not close the gap (see the Extension tab), so shorter training alone does not explain it.", ctx)}`;
});
