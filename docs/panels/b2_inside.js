/* B2: inside the model: what each head computed for one image.  OWNER: Divya (Paper internals). First version seeded by Sruthilaya; Divya extends it. */
Panels.register("b2", function (el, ctx) {
  const { C, data, state, Core } = ctx, S = data.sprite;
  const sortedVal = {};   // sorted calibration scores, for "more confident than x% of images"
  const pctile = (arr, v) => { let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < v) lo = m + 1; else hi = m; } return lo / arr.length; };
  const sorted = (id, a) => sortedVal[id] || (sortedVal[id] = Float64Array.from(a).sort());

  el.innerHTML = `
    <div class="label">02 · INSIDE THE MODEL</div>
    <h2>What did the model "think" about one image?</h2>
    <p class="lede">Click any image in the grid above (or press the button). SelectiveNet has <b>one shared body</b> that turns the image into a summary
      <code>z</code>, and <b>three heads</b>: <b>f</b> says <em>which class</em>, <b>g</b> says <em>should I answer?</em>, and <b>h</b> is a helper used only during training.
      The confidence-only baseline has no g: it just asks how sure f is.</p>
    <button class="btn" id="b2-rand">Pick a random hard image</button>
    <div id="b2-body"></div>`;

  const body = el.querySelector("#b2-body");
  function bars(probs, pred, truth, color) {
    return probs.map((p, j) => `<div class="bar"><span class="${j === truth ? "t" : ""}">${ctx.classes[j]}</span>
      <div><i style="width:${(100 * p).toFixed(1)}%;background:${color};opacity:${j === pred ? 1 : 0.4}"></i></div><em>${(100 * p).toFixed(0)}%</em></div>`).join("");
  }

  function render() {
    const k = state.selected;
    if (k === null) { body.innerHTML = `<p class="fine">No image selected yet.</p>`; return; }
    const i = data.sample[k], d = ctx.derive(state.coverage), key = d.key, SN = data.selectivenet[key], B = data.baseline;
    const truth = data.y[i], gl = SN.test_g[i], g = 1 / (1 + Math.exp(-gl));
    const pSN = SN.probs[k], pSR = B.probs[k];
    const predSN = SN.test_pred[i], predSR = B.test_pred[i], kappa = B.test_sr[i];
    const rankG = pctile(sorted("g" + key, SN.val_g), gl), rankK = pctile(sorted("k", B.val_sr), kappa);
    const aSN = d.sn.accept[i], aSR = d.sr.accept[i];
    const badge = (a, wrong) => `<span class="badge ${a ? (wrong ? "bad" : "ok") : "no"}">${a ? (wrong ? "ANSWERS · WRONG ✗" : "ANSWERS ✓") : (wrong ? "REFUSES · saved a mistake" : "REFUSES")}</span>`;
    const why = [];
    if (aSN !== aSR) why.push(`The two methods <b>disagree</b> on this image.`);
    if (aSN && ctx.errSN[key][i]) why.push(`SelectiveNet answers and is wrong: its g score (${g.toFixed(2)}) was above the threshold even though f picked the wrong class.`);
    if (!aSN && !ctx.errSN[key][i]) why.push(`SelectiveNet refuses a prediction that would have been right: the price of lower risk.`);

    body.innerHTML = `
      <div class="inspect">
        <div class="pic"><canvas id="b2-img" width="128" height="128"></canvas><div>true class<br><b>${ctx.classes[truth]}</b></div></div>
        <div class="flow">
          <div class="node">image<br><small>32×32 pixels</small></div><div class="arrow">→</div>
          <div class="node big">shared body<br><small>convolutions → summary <code>z</code> (512 numbers)</small></div><div class="arrow">→</div>
          <div class="heads">
            <div class="head f"><b>f · which class?</b><small>SelectiveNet's prediction</small>${bars(pSN, predSN, truth, C.sn)}</div>
            <div class="head g"><b>g · should I answer?</b>
              <div class="gauge"><i style="left:${(100 * rankG).toFixed(1)}%"></i><u style="left:${(100 * (1 - state.coverage)).toFixed(1)}%"></u></div>
              <small>score ${g.toFixed(3)} · higher than ${(100 * rankG).toFixed(0)}% of calibration images · line = answer/refuse cutoff at ${Math.round(state.coverage * 100)}% coverage</small>
              ${badge(aSN, ctx.errSN[key][i])}</div>
            <div class="head h"><b>h · helper</b><small>only used while training, to keep the body learning from every image. Dropped at test time.</small></div>
          </div>
        </div>
        <div class="flow base">
          <div class="head f"><b>Confidence-only baseline</b><small>same kind of body, no g head: the only signal is how sure it is (max probability)</small>${bars(pSR, predSR, truth, C.sr)}
            <div class="gauge"><i style="left:${(100 * rankK).toFixed(1)}%"></i><u style="left:${(100 * (1 - state.coverage)).toFixed(1)}%"></u></div>
            <small>confidence ${kappa.toFixed(3)} · higher than ${(100 * rankK).toFixed(0)}% of calibration images</small>${badge(aSR, ctx.errSR[i])}</div>
        </div>
        <p class="why">${why.join(" ") || "Both methods agree on this one."}</p>
      </div>`;
    const c2 = body.querySelector("#b2-img").getContext("2d"); c2.imageSmoothingEnabled = false;
    c2.drawImage(ctx.sprite, (k % S.cols) * S.tile, Math.floor(k / S.cols) * S.tile, S.tile, S.tile, 0, 0, 128, 128);
  }

  el.querySelector("#b2-rand").onclick = () => {   // an image the two methods disagree on, else any mistake
    const d = ctx.derive(state.coverage), pool = [];
    data.sample.forEach((i, k) => { if (d.sn.accept[i] !== d.sr.accept[i] || ctx.errSN[d.key][i] || ctx.errSR[i]) pool.push(k); });
    ctx.set({ selected: pool[Math.floor(Math.random() * pool.length)] });
  };
  ctx.on(render); render();
});
