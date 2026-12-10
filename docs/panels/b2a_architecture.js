/* Tab 2, "The model": the architecture with every symbol named, and one real image followed through both methods.
 * Every number in the example comes from the loaded results (nothing typed by hand). OWNER: Sruthilaya (seeded earlier by Divya). */
Panels.register("b2a", function (el, ctx) {
  el.innerHTML = `
    <div class="label">THE MODEL</div>
    <h2>How an image goes through, and what is calculated</h2>
    <div class="m2">
      <div class="m2-l">
        <div class="m2-flow">
          <div class="m2-b in"><b>x</b><small>image<br>32×32×3</small></div><span>→</span>
          <div class="m2-b body"><b>body</b><small>6 conv layers<br>→ z: 512 numbers</small></div><span>→</span>
          <div class="m2-heads">
            <div class="m2-b f"><b>f(z) = p</b><small>10 class probabilities<br>confidence = largest p</small></div>
            <div class="m2-b g"><b>g(z) = s</b><small>score from 0 to 1<br>“answer this one?”</small></div>
            <div class="m2-b h"><b>h(z)</b><small>helper, used only<br>while training</small></div>
          </div>
        </div>
        <ul class="m2-key">
          <li><b>Coverage c</b>: the share of images we want answered (e.g. 0.8).</li>
          <li><b>Cutoff τ</b>: answer if the score is at least τ; τ is set so exactly c of images pass.</li>
          <li><b>Training:</b> selective risk (wrong answers, weighted by s) + a penalty if fewer than c are answered, mixed with the helper loss by α.</li>
          <li><b>Baseline:</b> the same body and f, with no g and no h. It uses the confidence as its score.</li>
        </ul>
        <p class="m2-why"><b>The paper’s argument:</b> confidence is a by-product, since f was never trained to decide whether to answer. g is trained for that decision, with the target coverage inside the loss.</p>
      </div>
      <div class="m2-r" id="m2-ex"></div>
    </div>`;

  // one real image where the two scores disagree (the first such image in the display sample), computed from the loaded results
  const d = ctx.derive(0.8), D = ctx.data, SN = D.selectivenet[d.key], B = D.baseline, box = el.querySelector("#m2-ex");
  const dis = D.sample.map((i, k) => k).filter(k => d.sr.accept[D.sample[k]] !== d.sn.accept[D.sample[k]]);
  const k = dis.find(k => d.sr.accept[D.sample[k]] && ctx.errSR[D.sample[k]]) ?? dis[0];
  if (k === undefined) { box.innerHTML = "<p class='note'>No example where the two scores disagree in this sample.</p>"; return; }
  const i = D.sample[k], P = B.probs[k], order = P.map((p, j) => j).sort((a, b) => P[b] - P[a]).slice(0, 3);
  const gv = 1 / (1 + Math.exp(-SN.test_g[i])), cut = 1 / (1 + Math.exp(-d.tauSN)), conf = B.test_sr[i], pred = ctx.classes[order[0]], truth = ctx.classes[D.y[i]];
  const verdict = a => `<b class="${a ? "bad-t" : "ok-t"}">${a ? "answers" : "refuses"}</b>`;
  box.innerHTML = `
    <div class="m2-ex-h">One real test image, at 80% coverage</div>
    <div class="m2-ex-top"><span id="m2-th"></span><div>True label: <b>${truth}</b>.<br><small>It is one of the few where the two scores disagree, picked to show the idea. It is not typical.</small></div></div>
    <div class="m2-ex-cols">
      <div class="m2-way sr"><b>Confidence (baseline)</b>
        <ol>
          <li>f gives probabilities: ${order.map(j => `${ctx.classes[j]} ${P[j].toFixed(2)}`).join(", ")}</li>
          <li>confidence = largest p = <b>${conf.toFixed(2)}</b></li>
          <li>cutoff τ = ${d.tauSR.toFixed(2)}, so it ${verdict(d.sr.accept[i])}: says <b>${pred}</b>${pred === truth ? "" : ", which is wrong"}</li>
        </ol></div>
      <div class="m2-way sn"><b>SelectiveNet</b>
        <ol>
          <li>g reads the same z and gives <b>s = ${gv.toFixed(2)}</b></li>
          <li>cutoff τ = ${cut.toFixed(2)}</li>
          <li>s ${gv >= cut ? "≥" : "<"} τ, so it ${verdict(d.sn.accept[i])}${d.sn.accept[i] ? "" : ": the mistake is avoided"}</li>
        </ol></div>
    </div>
    <p class="m2-fine">How often this happens overall is measured in <a href="#demo">The demo</a> tab.</p>`;
  box.querySelector("#m2-th").appendChild(Viz.thumb(ctx, k, 96));
});
