/* B2: inside the model: the inspector that sits beside the grid.  OWNER: Divya (Paper internals). First version seeded by Sruthilaya; Divya extends it.
 * Hover any image in the grid to preview it; click to pin it. No scrolling, no page changes.
 * The element #b2 is created by b1_slider.js (it is the right-hand column of the first panel).
 * Extension (Divya, 2026-12-08): the loss line. For the current model, this image's loss l = -log f(true class) is compared with the
 * effective cutoff l* = r_hat + 2*lambda*phi_hat*max(0, c - phi_hat) from the SelectiveNet objective (Core.tugState, same maths as P7).
 * Below l* the gradient pushes g up (answer), above it pushes g down (refuse). Computed over the display sample. */
Panels.register("b2", function (el, ctx) {
  const { C, data, state, Core } = ctx, S = data.sprite;
  const LAMBDA = 32;                                    // matches selectivenet/config.py LAMBDA
  const sortedVal = {}, lossCache = {};
  const pctile = (arr, v) => { let lo = 0, hi = arr.length; while (lo < hi) { const m = (lo + hi) >> 1; if (arr[m] < v) lo = m + 1; else hi = m; } return lo / arr.length; };
  const sorted = (id, a) => sortedVal[id] || (sortedVal[id] = Float64Array.from(a).sort());
  const ce = p => -Math.log(Math.max(p, 1e-12));

  /** Per-image losses and the objective's cutoff l* for one SelectiveNet, over the display sample (cached per model). */
  function lossInfo(key) {
    if (lossCache[key]) return lossCache[key];
    const SN = data.selectivenet[key];
    const losses = Array.from(data.sample, (i, k) => ce(SN.probs[k][data.y[i]]));
    const z = Array.from(data.sample, i => SN.test_g[i]);
    return (lossCache[key] = { losses, st: Core.tugState(losses, z, +key, LAMBDA) });
  }

  el.innerHTML = `<div class="label">Inside the model</div><div id="b2-body"></div>`;
  const body = el.querySelector("#b2-body");

  const rows = (probs, truth, color) => {
    const top = probs.map((p, j) => [p, j]).sort((a, b) => b[0] - a[0]).slice(0, 3).map(x => x[1]);
    if (!top.includes(truth)) top.push(truth);
    return top.map((j, n) => `<div class="bar"><span class="${j === truth ? "t" : ""}">${ctx.classes[j]}</span>
      <div><i style="width:${(100 * probs[j]).toFixed(1)}%;background:${color};opacity:${n === 0 ? 1 : 0.45}"></i></div><em>${(100 * probs[j]).toFixed(0)}%</em></div>`).join("");
  };
  const badge = (answers, wrong) => `<span class="badge ${answers ? (wrong ? "bad" : "ok") : "no"}">${answers ? (wrong ? "answers · wrong ✗" : "answers ✓") : "refuses"}</span>`;

  function render() {
    const k = state.hover !== null ? state.hover : state.selected;
    if (k === null) { body.innerHTML = `<div class="empty">Hover an image</div>`; return; }
    const i = data.sample[k], d = ctx.derive(state.coverage), key = d.key, SN = data.selectivenet[key], B = data.baseline, truth = data.y[i];
    const gl = SN.test_g[i], g = 1 / (1 + Math.exp(-gl)), kappa = B.test_sr[i];
    const rankG = pctile(sorted("g" + key, SN.val_g), gl), rankK = pctile(sorted("k", B.val_sr), kappa);
    const aSN = d.sn.accept[i], aSR = d.sr.accept[i], cut = (100 * (1 - state.coverage)).toFixed(1);
    const pinned = state.hover === null || state.hover === state.selected;
    const L = lossInfo(key), li = L.losses[k], lstar = L.st.lstar, up = li < lstar;
    const why = `Loss l = −log f(true class). Cutoff l* = r̂ + 2λφ̂·max(0, c − φ̂) = ${L.st.r.toFixed(2)} + penalty, `
      + `for the model trained for ${Math.round(+key * 100)}% coverage (λ = ${LAMBDA}, φ̂ = ${(100 * L.st.phi).toFixed(0)}%).`;

    body.innerHTML = `
      <div class="pic"><canvas id="b2-img" width="96" height="96"></canvas>
        <div>true class<br><b>${ctx.classes[truth]}</b><br><small>${pinned && state.selected === k ? "pinned" : "preview"}</small></div></div>
      <div class="chain">image → body → <b>f</b> · <b>g</b> · <i>h</i></div>
      <div class="head f"><b>SelectiveNet</b>
        ${rows(SN.probs[k], truth, C.sn)}
        <div class="gauge"><i style="left:${(100 * rankG).toFixed(1)}%"></i><u style="left:${cut}%"></u></div>
        <small>g = ${g.toFixed(2)}</small> ${badge(aSN, ctx.errSN[key][i])}
        <div class="lossrow" title="${why}"><small>loss ℓ = ${li.toFixed(2)} · cutoff ℓ* = ${lstar.toFixed(2)}</small><br>
          <small>${up ? "↑ training pushes g up: loss below ℓ*" : "↓ training pushes g down: loss above ℓ*"}</small></div></div>
      <div class="head base"><b>Confidence only</b>
        ${rows(B.probs[k], truth, C.sr)}
        <div class="gauge"><i style="left:${(100 * rankK).toFixed(1)}%"></i><u style="left:${cut}%"></u></div>
        <small>confidence = ${kappa.toFixed(2)}</small> ${badge(aSR, ctx.errSR[i])}</div>
      <div class="key"><i class="k1"></i> this image <i class="k2"></i> answer / refuse cutoff</div>`;
    const c2 = body.querySelector("#b2-img").getContext("2d"); c2.imageSmoothingEnabled = false;
    c2.drawImage(ctx.sprite, (k % S.cols) * S.tile, Math.floor(k / S.cols) * S.tile, S.tile, S.tile, 0, 0, 96, 96);
  }

  ctx.on(render); ctx.onHover(render); render();
});
