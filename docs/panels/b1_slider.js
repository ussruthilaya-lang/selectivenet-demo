/* B1: the accept/reject slider.  OWNER: Sruthilaya */
Panels.register("b1", function (el, ctx) {
  const { C, data, state, Core } = ctx, S = data.sprite, N = data.sample.length;
  const COLS = S.cols, CELL = 20, ROWS = Math.ceil(N / COLS);

  el.innerHTML = `
    <div class="label">01 · THE DECISION</div>
    <h2>Which images does the model dare to answer?</h2>
    <p class="lede">Set how many images the model <b>must</b> answer (its <em>coverage</em>). The rest it refuses. Bright = answered, dim = refused.
      A <span class="bad">red ring</span> is an answer that is wrong. Fewer answers means fewer mistakes, so the real question is <b>which</b> images each method chooses.</p>
    <div class="controls">
      <label>Coverage <output id="b1-cov"></output><input id="b1-slider" type="range" min="50" max="100" value="80"></label>
      <div class="seg" id="b1-view">
        <button data-v="compare" class="on">Compare both</button>
        <button data-v="sn">SelectiveNet</button>
        <button data-v="sr">Confidence only</button>
      </div>
      <label>SelectiveNet model <select id="b1-model"><option value="auto">auto (nearest)</option>${ctx.keys.map(k => `<option value="${k}">trained for c=${k}</option>`).join("")}</select></label>
    </div>
    <div class="cards" id="b1-cards"></div>
    <div class="gridwrap"><canvas id="b1-canvas" width="${COLS * CELL}" height="${ROWS * CELL}"></canvas><div class="tip" id="b1-tip" hidden></div></div>
    <div class="legend" id="b1-legend"></div>
    <p class="fine">The grid shows ${N.toLocaleString()} random test images; every number above uses all ${data.y.length.toLocaleString()}. Thresholds are set on 5,000 separate calibration images so both methods hit the same coverage.</p>`;

  const cv = el.querySelector("#b1-canvas"), g2 = cv.getContext("2d"), tip = el.querySelector("#b1-tip");
  g2.imageSmoothingEnabled = false;

  function draw() {
    const c = state.coverage, d = ctx.derive(c), v = state.view;
    el.querySelector("#b1-cov").textContent = Math.round(c * 100) + "%";
    g2.clearRect(0, 0, cv.width, cv.height);
    for (let k = 0; k < N; k++) {
      const i = data.sample[k], x = (k % COLS) * CELL, y = Math.floor(k / COLS) * CELL;
      const aSN = d.sn.accept[i], aSR = d.sr.accept[i];
      const shown = v === "sn" ? aSN : v === "sr" ? aSR : (aSN || aSR);
      g2.globalAlpha = shown ? 1 : 0.14;
      g2.drawImage(ctx.sprite, (k % COLS) * S.tile, Math.floor(k / COLS) * S.tile, S.tile, S.tile, x + 1, y + 1, CELL - 2, CELL - 2);
      g2.globalAlpha = 1;
      let ring = null;
      if (v === "compare") ring = aSN && !aSR ? C.sn : aSR && !aSN ? C.sr : null;
      else if (shown && (v === "sn" ? ctx.errSN[d.key][i] : ctx.errSR[i])) ring = C.bad;
      if (ring) { g2.strokeStyle = ring; g2.lineWidth = 2; g2.strokeRect(x + 1, y + 1, CELL - 2, CELL - 2); }
      if (state.selected === k) { g2.strokeStyle = "#fff"; g2.lineWidth = 2; g2.strokeRect(x + 0.5, y + 0.5, CELL - 1, CELL - 1); }
    }
    const err = v === "sr" ? ctx.errSR : ctx.errSN[d.key], me = v === "sr" ? d.sr : d.sn;
    let total = 0, caught = 0; for (let i = 0; i < err.length; i++) if (err[i]) { total++; if (!me.accept[i]) caught++; }
    const pct = x => (100 * x).toFixed(1) + "%";
    el.querySelector("#b1-cards").innerHTML = `
      <div class="card sr"><span>Confidence only</span><b>${pct(d.sr.risk)}</b><small>error among answered · coverage ${pct(d.sr.coverage)}</small></div>
      <div class="card sn"><span>SelectiveNet (c=${d.key})</span><b>${pct(d.sn.risk)}</b><small>error among answered · coverage ${pct(d.sn.coverage)}</small></div>
      <div class="card"><span>Mistakes caught</span><b>${caught.toLocaleString()} of ${total.toLocaleString()}</b><small>${v === "sr" ? "confidence only" : "SelectiveNet"} refused these wrong answers</small></div>
      <div class="card"><span>Images the two disagree on</span><b>${(() => { let n = 0; for (let i = 0; i < d.sn.accept.length; i++) if (d.sn.accept[i] !== d.sr.accept[i]) n++; return n.toLocaleString(); })()}</b><small>accepted by exactly one method</small></div>`;
    el.querySelector("#b1-legend").innerHTML = v === "compare"
      ? `<i style="background:${C.sn}"></i> answered only by SelectiveNet &nbsp; <i style="background:${C.sr}"></i> answered only by confidence rejection &nbsp; <i class="plain"></i> answered by both &nbsp; <i class="dim"></i> refused by both`
      : `<i style="background:${C.bad}"></i> answered but wrong &nbsp; <i class="plain"></i> answered &nbsp; <i class="dim"></i> refused`;
  }

  const slider = el.querySelector("#b1-slider");
  slider.oninput = () => ctx.set({ coverage: slider.value / 100 });
  el.querySelector("#b1-model").onchange = e => ctx.set({ sn: e.target.value });
  el.querySelectorAll("#b1-view button").forEach(b => b.onclick = () => {
    el.querySelectorAll("#b1-view button").forEach(x => x.classList.toggle("on", x === b));
    ctx.set({ view: b.dataset.v });
  });

  function cellAt(e) {
    const r = cv.getBoundingClientRect(), sx = cv.width / r.width;
    const col = Math.floor((e.clientX - r.left) * sx / CELL), row = Math.floor((e.clientY - r.top) * sx / CELL), k = row * COLS + col;
    return col >= 0 && col < COLS && k >= 0 && k < N ? k : null;
  }
  cv.onmousemove = e => {
    const k = cellAt(e); if (k === null) { tip.hidden = true; return; }
    const i = data.sample[k], d = ctx.derive(state.coverage), S1 = data.selectivenet[d.key], nm = j => ctx.classes[j];
    tip.hidden = false;
    tip.style.left = (e.offsetX + 14) + "px"; tip.style.top = (e.offsetY + 14) + "px";
    tip.innerHTML = `true: <b>${nm(data.y[i])}</b><br>SelectiveNet: ${nm(S1.test_pred[i])} ${ctx.errSN[d.key][i] ? "✗" : "✓"} · ${d.sn.accept[i] ? "answers" : "refuses"}<br>
      Confidence: ${nm(data.baseline.test_pred[i])} ${ctx.errSR[i] ? "✗" : "✓"} · ${d.sr.accept[i] ? "answers" : "refuses"}`;
  };
  cv.onmouseleave = () => tip.hidden = true;
  cv.onclick = e => { const k = cellAt(e); if (k !== null) { ctx.set({ selected: k }); document.getElementById("b2").scrollIntoView({ behavior: "smooth", block: "center" }); } };

  ctx.on(draw); draw();
});
