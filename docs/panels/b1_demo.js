/* Tab 3, "The demo": a one-line intro, one worked example, then a small demo on ten images (left) with a detail view (right).
 * Every number is computed from the loaded results. The detail view is b2 (Divya's inspector), which follows the selected image. OWNER: Sruthilaya. */
Panels.register("b1", function (el, ctx) {
  const { data: D, state, C } = ctx, pc = x => (100 * x).toFixed(0) + "%";
  const sig = z => 1 / (1 + Math.exp(-z)), top = P => P.indexOf(Math.max(...P));

  // ---- pick ten images (at 80% coverage) that show the different cases; the first is the worked example ----
  const d0 = ctx.derive(0.8), key = d0.key, SN = D.selectivenet[key], B = D.baseline;
  const kinds = [
    k => d0.sr.accept[D.sample[k]] && ctx.errSR[D.sample[k]] && !d0.sn.accept[D.sample[k]],           // confidence answers wrongly, SelectiveNet refuses (the example)
    k => d0.sn.accept[D.sample[k]] && !d0.sr.accept[D.sample[k]] && !ctx.errSN[key][D.sample[k]],     // only SelectiveNet answers, rightly
    k => d0.sr.accept[D.sample[k]] && !d0.sn.accept[D.sample[k]] && !ctx.errSR[D.sample[k]],          // only confidence answers, rightly
    k => d0.sn.accept[D.sample[k]] && d0.sr.accept[D.sample[k]] && !ctx.errSR[D.sample[k]] && !ctx.errSN[key][D.sample[k]],
    k => d0.sn.accept[D.sample[k]] && d0.sr.accept[D.sample[k]] && !ctx.errSR[D.sample[k]] && !ctx.errSN[key][D.sample[k]],
    k => !d0.sn.accept[D.sample[k]] && !d0.sr.accept[D.sample[k]],                                     // both refuse
    k => d0.sn.accept[D.sample[k]] && d0.sr.accept[D.sample[k]] && ctx.errSR[D.sample[k]] && ctx.errSN[key][D.sample[k]], // both answer, both wrong
    k => d0.sn.accept[D.sample[k]] && !d0.sr.accept[D.sample[k]] && ctx.errSN[key][D.sample[k]],      // only SelectiveNet answers, wrongly
    k => d0.sn.accept[D.sample[k]] && d0.sr.accept[D.sample[k]] && !ctx.errSR[D.sample[k]] && !ctx.errSN[key][D.sample[k]],
    k => !d0.sn.accept[D.sample[k]] && !d0.sr.accept[D.sample[k]],
  ];
  const ks = [], used = new Set();
  kinds.forEach(f => { for (let k = 0; k < D.sample.length; k++) if (!used.has(k) && f(k)) { used.add(k); ks.push(k); break; } });
  for (let k = 0; ks.length < 10 && k < D.sample.length; k++) if (!used.has(k)) { used.add(k); ks.push(k); }
  const ex = ks[0];
  let mode = "both";

  el.innerHTML = `
    <div class="label">THE DEMO</div>
    <h2>Answer or refuse: who is right?</h2>
    <p class="d-about">Two models look at the same images. Each answers the ones it trusts and refuses the rest. We count who answers wrongly.</p>
    <div class="d-ex" id="d-ex"></div>
    <div class="d-row">
      <div class="d-left">
        <div class="d-bar">
          <div class="seg" id="d-mode"><button data-m="sn">SelectiveNet</button><button data-m="sr">Threshold only</button><button data-m="both" class="on">Both</button></div>
          <label>Coverage <output id="d-cov"></output><input id="d-slider" type="range" min="50" max="100" value="80"></label>
        </div>
        <div class="d-tiles" id="d-tiles"></div>
        <p class="fine" id="d-legend"></p>
      </div>
      <aside id="b2" class="inspector d-right"></aside>
    </div>`;

  // ---- the worked example ----
  const i = D.sample[ex], P = B.probs[ex], conf = B.test_sr[i], gv = sig(SN.test_g[i]), truth = ctx.classes[D.y[i]];
  const d = ctx.derive(0.8), cutC = d.tauSR, cutG = sig(d.tauSN), predC = ctx.classes[top(P)], predS = ctx.classes[top(SN.probs[ex])];
  const gauge = (v, cut, color) => `<div class="d-g"><i style="width:${(100 * v).toFixed(0)}%;background:${color}"></i><u style="left:${(100 * cut).toFixed(0)}%"></u></div>`;
  const ans = a => `<b class="${a ? "bad-t" : "ok-t"}">${a ? "answers" : "refuses"}</b>`;
  const exEl = el.querySelector("#d-ex");
  exEl.innerHTML = `
    <div class="d-ex-img"><span id="d-exth"></span><small>true class<br><b>${truth}</b></small></div>
    <div class="d-ex-c sr"><b>Classifier + threshold</b>
      <div>sees <b>${predC}</b>, confidence <b>${conf.toFixed(2)}</b></div>${gauge(conf, cutC, C.sr)}
      <div>cutoff ${cutC.toFixed(2)}: it ${ans(d.sr.accept[i])} → ${predC === truth ? "right" : `<b class="bad-t">wrong</b>`}</div></div>
    <div class="d-ex-c sn"><b>SelectiveNet</b>
      <div>sees <b>${predS}</b>, its own score g <b>${gv.toFixed(2)}</b></div>${gauge(gv, cutG, C.sn)}
      <div>cutoff ${cutG.toFixed(2)}: it ${ans(d.sn.accept[i])}${d.sn.accept[i] ? "" : " → the mistake is avoided"}</div></div>`;
  exEl.querySelector("#d-exth").appendChild(Viz.thumb(ctx, ex, 84));

  // ---- the ten-image demo ----
  const tiles = el.querySelector("#d-tiles"), slider = el.querySelector("#d-slider"), cov = el.querySelector("#d-cov");
  function draw() {
    const dd = ctx.derive(state.coverage); cov.textContent = pc(state.coverage); slider.value = Math.round(100 * state.coverage);
    tiles.innerHTML = "";
    ks.forEach(k => {
      const j = D.sample[k], aS = dd.sn.accept[j], aC = dd.sr.accept[j], eS = ctx.errSN[dd.key][j], eC = ctx.errSR[j];
      const t = document.createElement("button"); t.className = "d-tile" + (state.selected === k ? " sel" : "");
      const mark = (a, e) => a ? (e ? `<b class="bad-t">✗</b>` : `<b class="ok-t">✓</b>`) : `<i>refused</i>`;
      const one = mode === "sn" ? [aS, eS] : [aC, eC];
      if (mode !== "both" && !one[0]) t.classList.add("off");
      t.appendChild(Viz.thumb(ctx, k, 64));
      const cap = document.createElement("span");
      cap.innerHTML = mode === "both" ? `<div><small class="sr-t">thr</small> ${mark(aC, eC)}</div><div><small class="sn-t">sel</small> ${mark(aS, eS)}</div>` : `<div>${mark(...one)}</div>`;
      t.appendChild(cap); t.onclick = () => ctx.set({ selected: k });
      tiles.appendChild(t);
    });
    el.querySelector("#d-legend").innerHTML = `✓ answered and right · <span class="bad-t">✗</span> answered and wrong · refused = not answered. thr = threshold only (confidence), sel = SelectiveNet. Click an image to explain it on the right.<br>These ten were picked to show each case, not drawn at random. How often each method is wrong over all 10,000 test images is on the Results tab.`;
  }
  el.querySelectorAll("#d-mode button").forEach(b => b.onclick = () => { mode = b.dataset.m; el.querySelectorAll("#d-mode button").forEach(x => x.classList.toggle("on", x === b)); draw(); });
  slider.oninput = () => ctx.set({ coverage: slider.value / 100 });
  ctx.on(draw);
  ctx.set({ selected: ex });                                   // the right-hand view starts on the worked example
  draw();
});
