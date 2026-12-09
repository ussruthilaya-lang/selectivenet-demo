/* Tab 4, first panel: does "I don't know" survive damaged images, and what we tried to explain why SelectiveNet's selector loses.
 * OWNER: Sruthilaya. Every number comes from data/study.json, which `python -m selectivenet.export_study` computes from results/ (never typed here).
 * Comparison and decision rules were written before the runs, in STUDY_PROTOCOL.md. */
Panels.register("b5s", function (el, ctx) {
  const { C } = ctx, pct = Viz.pct, p2 = x => Viz.pct(x, 2);
  el.innerHTML = `<div class="label">EXTENSION</div><h2>Does “I don’t know” survive damaged images?</h2><div id="b5s-body"><p class="fine">Loading…</p></div>`;
  const body = el.querySelector("#b5s-body");
  fetch("data/study.json").then(r => { if (!r.ok) throw 0; return r.json(); }).then(run, () => {
    body.innerHTML = `<p class="fine">No study results yet. Run <code>python -m selectivenet.export_study</code>.</p>`;
  });

  function run(S) {
    const kinds = S.damage.kinds, A = S.damage.arms;
    const chip = (kind, head, text) => `<div class="verdict v-${kind}"><b>${head}</b> ${text}</div>`;      // names what the verdict is about
    const cell = (m, col) => `<td><b>${pct(m.risk)}</b> <small>answers ${Math.round(100 * m.coverage)}%</small><i class="mb" style="width:${Math.min(100, 100 * m.risk)}%;background:${col}"></i></td>`;
    const label = { noise: "noise", blur: "blur", occlusion: "occlusion (a grey patch)", mist: "mist (haze) · never seen in training" };
    const rows = kinds.map(k => `<tr><td>${label[k]}</td>${cell(A["clean-trained"].SR[k], C.sr)}${cell(A["clean-trained"].SN[k], C.sn)}${cell(A["corrupted-trained"].SR[k], C.sr)}${cell(A["corrupted-trained"].SN[k], C.sn)}</tr>`).join("");

    const mean = (arm, m) => kinds.reduce((a, k) => a + A[arm][m][k].risk, 0) / kinds.length;
    const better = kinds.filter(k => A["corrupted-trained"].SN[k].risk < A["corrupted-trained"].SR[k].risk).length;
    const fewer = kinds.filter(k => A["corrupted-trained"].SN[k].coverage < A["corrupted-trained"].SR[k].coverage).length;
    const v1 = chip(better === 0 ? "no" : better === kinds.length ? "yes" : "maybe", better === 0 ? "✗ SelectiveNet is not better" : better === kinds.length ? "✓ SelectiveNet is better" : "? Mixed",
      `Training on damaged images helps both models a lot (confidence ${pct(mean("clean-trained", "SR"))} → ${pct(mean("corrupted-trained", "SR"))}, SelectiveNet ${pct(mean("clean-trained", "SN"))} → ${pct(mean("corrupted-trained", "SN"))} mistakes among answered images, averaged over the damage types). ` +
      `But SelectiveNet makes fewer mistakes than confidence on ${better} of ${kinds.length} damage types, and answers fewer images on ${fewer} of ${kinds.length}. One training run per cell.`);

    const pr = S.pairs.map(q => {
      const d = -100 * q.gap, lo = -100 * q.ci[1], hi = -100 * q.ci[0];
      return `<tr><td>${q.label}</td><td>${p2(q.risk_sr)}</td><td>${p2(q.risk_sn)}</td><td class="${q.ci[1] < 0 ? "bad" : ""}">${d >= 0 ? "+" : ""}${d.toFixed(2)} <small>(${lo.toFixed(2)} to ${hi.toFixed(2)})</small></td></tr>`; }).join("");
    const worse = S.pairs.filter(q => q.ci[1] < 0).length, s1 = S.pairs.find(q => q.epochs === 40 && q.seed === 1), l300 = S.pairs.find(q => q.epochs === 300);
    const v2 = chip(worse === S.pairs.length ? "no" : worse === 0 ? "yes" : "maybe", worse === S.pairs.length ? "✗ SelectiveNet’s selector is worse" : worse === 0 ? "✓ SelectiveNet’s selector is better" : "? Mixed",
      `SelectiveNet’s learned selector is worse than confidence in ${worse} of ${S.pairs.length} pairs of runs (the 95% interval excludes zero). ` +
      (s1 && l300 ? `Training for ${l300.epochs} epochs, as the paper did, cut the mistakes of both (confidence ${p2(s1.risk_sr)} → ${p2(l300.risk_sr)}) but not the gap (${(-100 * s1.gap).toFixed(2)} → ${(-100 * l300.gap).toFixed(2)} points). So the short training is not the explanation.` : ""));

    const h = S.helper, rs = S.rescue, nz = S.noise;
    body.innerHTML = `
      <p class="lede">We damaged the test images and kept each method’s rule fixed from clean images. Mistakes among the answered images; lower is better. Averaged over five severities of each damage.</p>
      <h3>Trained on clean images vs trained on damaged images</h3>
      <div class="tablewrap"><table class="tbl study">
        <tr><th rowspan="2">damage</th><th colspan="2" class="grp">trained on clean images</th><th colspan="2" class="grp">trained on damaged images</th></tr>
        <tr><th>confidence</th><th>SelectiveNet</th><th>confidence</th><th>SelectiveNet</th></tr>${rows}</table></div>
      <p class="note">A model that answers almost nothing can look safe, so read the share answered too. Damaged-image training used noise, blur and occlusion only.</p>
      ${v1}
      <h3>Why does SelectiveNet’s selector lose?</h3>
      <p class="lede">Clean test images, 90% coverage. The right column is how many more mistakes per 100 answers SelectiveNet makes than confidence, with its 95% interval.</p>
      <div class="tablewrap"><table class="tbl study2">
        <tr><th>run</th><th>confidence</th><th>SelectiveNet</th><th>difference (points)</th></tr>${pr}</table></div>
      ${v2}
      <h3>Two more things we tried</h3>
      <ul class="tried">
        ${h.with != null && h.without != null ? `<li><b>Helper head off.</b> SelectiveNet’s mistakes among answered clean images: ${p2(h.with)} with the helper head, ${p2(h.without)} without (one run each; too small a difference to read much into).</li>` : ""}
        <li><b>Rescue rule</b> (answer a refused image when the baseline is confident and agrees on the class). Across ${rs.n} damaged conditions it made fewer mistakes than confidence alone in ${rs.beats_sr}, and than both in ${rs.beats_both}, when each answered the same number of images. It does not help.</li>
      </ul>
      ${nz ? `<div class="verdict v-maybe"><b>? A caution</b> At the worst noise level, SelectiveNet answered ${pct(nz.first_run.SN)} of the images in our first run (confidence: ${pct(nz.first_run.SR)}) but ${pct(nz.second_run.SN)} in the second (confidence: ${pct(nz.second_run.SR)}). Which method is more overconfident under noise changed from one training run to the next, so we do not claim an ordering.</div>` : ""}`;
  }
});
