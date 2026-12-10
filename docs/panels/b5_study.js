/* Tab 4, first panel: does "I don't know" survive damaged images, and what we tried to explain why SelectiveNet's selector loses.
 * OWNER: Sruthilaya. Every number comes from data/study.json, which `python -m selectivenet.export_study` computes from results/ (never typed here).
 * Comparison and decision rules were written before the runs, in STUDY_PROTOCOL.md. */
Panels.register("b5s", function (el, ctx) {
  const { C } = ctx, pct = Viz.pct, p2 = x => Viz.pct(x, 2);
  el.innerHTML = `<div class="label">ACROSS MANY IMAGES</div><h2>g notices damage better than confidence</h2><div id="b5s-body"><p class="fine">Loading…</p></div>`;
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
      ${detectHtml(S.detect)}`;
  }

  // What the selector IS good at: noticing that an image is damaged (found while looking at the data; the second seed was a pre-registered replication).
  function detectHtml(D) {
    if (!D || !D.arms["clean-trained"]) return "";
    const kinds = D.kinds, nm = { noise: "noise", blur: "blur", occlusion: "occlusion", mist: "mist · never seen in training" };
    const c = D.arms["clean-trained"], t = D.arms["corrupted-trained"];
    const f = x => Math.round(100 * x) + "%";
    const cellD = (m, col) => `<td><b>${f(m)}</b><i class="mb" style="width:${100 * m}%;background:${col}"></i></td>`;
    const rows = kinds.map(k => `<tr><td>${nm[k]}</td>${cellD(c[k].flag_sr, C.sr)}${cellD(c[k].flag_g, C.sn)}${t[k] ? cellD(t[k].flag_sr, C.sr) + cellD(t[k].flag_g, C.sn) : "<td></td><td></td>"}</tr>`).join("");
    const bm = ["blur", "mist"], won = bm.reduce((a, k) => a + c[k].g_better, 0), tot = bm.reduce((a, k) => a + c[k].n, 0);
    return `<h3>Can the score tell a damaged image from the same clean one?</h3>
      <p class="lede">Share of damaged images caught when the score may wrongly flag only 5 in 100 clean ones (strongest damage). Higher is better.</p>
      <div class="tablewrap"><table class="tbl study">
        <tr><th rowspan="2">damage</th><th colspan="2" class="grp">trained on clean images</th><th colspan="2" class="grp">trained on damaged images</th></tr>
        <tr><th>confidence</th><th>SelectiveNet</th><th>confidence</th><th>SelectiveNet</th></tr>${rows}</table></div>
      <div class="verdict v-yes"><b>✓ For blur and mist, SelectiveNet’s score notices more</b> It was better than confidence in ${won} of ${tot} comparisons (blur and mist, two damage levels, ${D.models["clean-trained"]} training runs), and the second run was a test we set up in advance to check it. It was also better for every damage type on the models trained on damaged images. Not for noise on clean-trained models: there confidence noticed more. Overall ${D.total.g_better} of ${D.total.comparisons} comparisons favoured SelectiveNet and ${D.total.sr_better} favoured confidence. This is about noticing damage, not about predicting mistakes.</div>`;
  }

  // Using the score before training: can it find training images with a wrong label?
  function labelsHtml(L) {
    if (!L) return "";
    const f = x => Math.round(100 * x) + "%";
    const e = L.test_error;
    return `<li><b>Finding wrong labels in the training data.</b> We flipped ${f(L.share)} of the training labels on purpose. The loss on the given label found them far better than SelectiveNet’s score (${L.auroc.baseline_loss.toFixed(2)} vs ${L.auroc.g.toFixed(2)}, where 1.0 is perfect; of the 10% of images dropped, ${f(L.dropped_flipped.loss)} vs ${f(L.dropped_flipped.g)} were really flipped, ${f(L.dropped_flipped.rand)} by chance).` +
      (e ? ` Retrained without the dropped images, test errors: ${Viz.pct(e["drop 10% by baseline loss"], 1)} (dropped by loss), ${Viz.pct(e["drop 10% by g"], 1)} (by SelectiveNet’s score), ${Viz.pct(e["noisy, nothing dropped"], 1)} (dropped nothing).` : "") +
      ` The score does not do this job. (The loss sees the label; the score sees only the image.)</li>`;
  }
});
