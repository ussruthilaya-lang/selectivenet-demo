/* B7: how it learns.  The "tug of war" from explainer.ipynb, live.  OWNER: Divya (Paper internals). First draft by Sruthilaya; reviewed/edited by Divya (y-axis 0-100%, full reset, what-to-notice line).
 * 20 toy images with FIXED losses. Each has a free selection value g = sigmoid(z). Gradient descent on  r_hat + lambda * max(0, c - coverage)^2.
 * The maths (Core.tugState / Core.tugStep) is the derivation in explainer.ipynb Step 3-4, verified against autograd-style finite differences. */
Panels.register("b7", function (el, ctx) {
  const { C, Core } = ctx, M = 20;
  const rnd = Core.rng(3);                                             // gamma(2, 0.4)-like losses, deterministic
  const losses = Array.from({ length: M }, () => 0.4 * (-Math.log(1 - rnd()) - Math.log(1 - rnd()))).sort((a, b) => a - b);   // easiest -> hardest
  let z, trace, steps, run = true, settled = false, last = Infinity;
  const st = { c: 0.7, lam: 32 };

  el.innerHTML = `
    <div class="label">HOW IT LEARNS</div>
    <h2>How the model learns which images to answer</h2>
    <p class="lede">This is the selection head <b>g</b> being trained, shown on <b>20 made-up images</b>. Each bar is one image, from the easiest on the left to the hardest on the right. The bar’s height is how much the model <em>wants to answer</em> it: <b>tall = answer, flat = refuse</b>. You choose how many images it should answer. Press <b>Restart</b> and watch: easy images rise, hard images sink, and the dashed line is the cutoff between them.</p>
    <ol class="try"><li>Move <b>Target coverage</b>: ask for more images and the cutoff moves right, so harder images get answered.</li><li>Set <b>Penalty λ</b> to 0: nothing forces it to answer enough images, and it collapses to answering almost none. That is why the loss has a penalty.</li></ol>
    <div class="controls">
      <label>Target coverage <output id="b7-cv"></output><input id="b7-c" type="range" min="40" max="95" value="70"></label>
      <label>Penalty λ <output id="b7-lv"></output><input id="b7-l" type="range" min="0" max="64" value="32"></label>
      <button class="btn" id="b7-play">Pause</button><button class="btn" id="b7-reset">Restart</button>
    </div>
    <div class="cards" id="b7-cards"></div>
    <div class="chartwrap"><canvas id="b7-bars" height="250"></canvas></div>
    <div class="chartwrap"><canvas id="b7-trace"></canvas></div>
    <p class="notice"><b>What to notice:</b> images whose loss is below the dashed line ℓ* get pushed toward answering, the rest toward refusing, until coverage reaches the target. Raise the target and ℓ* moves right, so harder images get answered. Set λ to 0 and nothing holds coverage up: the model refuses almost everything to look accurate.</p>
    <p class="fine">each bar = one image (easiest → hardest) · height = how much the model wants to answer it · ▲ pushed toward answer · ▼ pushed toward refuse · dashed = loss threshold ℓ*</p>`;

  const bars = el.querySelector("#b7-bars"), tr = el.querySelector("#b7-trace");
  function reset() { z = new Array(M).fill(0); trace = []; steps = 0; settled = false; last = Infinity; run = true; el.querySelector("#b7-play").textContent = "Pause"; }

  function draw() {
    const s = Core.tugState(losses, z, st.c, st.lam);
    el.querySelector("#b7-cv").textContent = Math.round(st.c * 100) + "%"; el.querySelector("#b7-lv").textContent = st.lam;
    el.querySelector("#b7-cards").innerHTML = `
      <div class="card"><span>Share answered</span><b>${(100 * s.phi).toFixed(1)}%</b><small>target ${Math.round(st.c * 100)}%</small></div>
      <div class="card"><span>Average loss of answered images</span><b>${s.r.toFixed(3)}</b><small>lower = fewer mistakes</small></div>
      <div class="card"><span>Cutoff ℓ* (dashed line)</span><b>${s.lstar.toFixed(3)}</b><small>images with loss below it are pushed to answer</small></div>
      <div class="card"><span>Images answered</span><b>${z.filter(v => v > 0).length} of ${M}</b><small>${settled ? "settled" : run ? "learning…" : "paused"}</small></div>`;

    const dpr = devicePixelRatio || 1, W = bars.clientWidth || 600, H = 250;
    bars.width = W * dpr; bars.height = H * dpr; bars.style.height = H + "px";
    const g = bars.getContext("2d"); g.setTransform(dpr, 0, 0, dpr, 0, 0);
    const l = 40, r = 12, t = 24, b = 40, pw = W - l - r, ph = H - t - b, bw = pw / M, maxL = Math.max(...losses) * 1.05;
    g.font = "11px ui-monospace, Consolas, monospace"; g.textBaseline = "middle";
    g.strokeStyle = "#303030"; g.fillStyle = "#9c9c9c"; g.textAlign = "right";
    for (let i = 0; i <= 4; i++) { const v = i / 4, y = t + ph - v * ph; g.beginPath(); g.moveTo(l, y); g.lineTo(l + pw, y); g.stroke(); g.fillText(v.toFixed(1), l - 6, y); }
    for (let k = 0; k < M; k++) {
      const x = l + k * bw + 3, w = bw - 6, h = s.g[k] * ph, up = losses[k] < s.lstar;
      g.fillStyle = up ? C.sn : "#5a5a5a"; g.globalAlpha = 0.35 + 0.65 * s.g[k];
      g.beginPath(); g.roundRect ? g.roundRect(x, t + ph - h, w, h, 3) : g.rect(x, t + ph - h, w, h); g.fill(); g.globalAlpha = 1;
      g.fillStyle = up ? C.sn : "#9c9c9c"; g.textAlign = "center"; g.fillText(up ? "▲" : "▼", x + w / 2, t - 10);
      g.fillStyle = "#9c9c9c"; g.fillText(losses[k].toFixed(1), x + w / 2, t + ph + 12);
    }
    g.textAlign = "center"; g.fillText("loss of each image", l + pw / 2, H - 8);
    let kStar = losses.findIndex(v => v >= s.lstar); if (kStar < 0) kStar = M;      // dashed line between images below / above l*
    const xs = l + kStar * bw; g.strokeStyle = "#efefef"; g.setLineDash([4, 4]); g.beginPath(); g.moveTo(xs, t); g.lineTo(xs, t + ph); g.stroke(); g.setLineDash([]);

    Viz.chart(tr, { series: [{ x: trace.map((_, i) => i), y: trace, color: C.sn, label: "coverage", width: 2 },
                              { x: [0, Math.max(steps, 1)], y: [st.c, st.c], color: "#9c9c9c", dash: [5, 5], label: "target", width: 1.2 }],
      xlim: [0, Math.max(steps, 60)], ylim: [0, 1], xlabel: "gradient step", ylabel: "coverage", height: 170,
      xfmt: v => Math.round(v), yfmt: v => (100 * v).toFixed(0) + "%" });
  }

  function frame() {
    if (run && !settled) {
      for (let i = 0; i < 12; i++) { z = Core.tugStep(losses, z, st.c, st.lam, 20); steps++; }
      const s = Core.tugState(losses, z, st.c, st.lam); trace.push(s.phi);
      if (Math.abs(s.loss - last) < 1e-9 && steps > 200) settled = true; last = s.loss;
      draw();
    }
    requestAnimationFrame(frame);
  }
  const restartOnChange = () => { st.c = el.querySelector("#b7-c").value / 100; st.lam = +el.querySelector("#b7-l").value; reset(); draw(); };
  el.querySelector("#b7-c").oninput = restartOnChange; el.querySelector("#b7-l").oninput = restartOnChange;
  el.querySelector("#b7-reset").onclick = () => { reset(); draw(); };
  el.querySelector("#b7-play").onclick = e => { run = !run; e.target.textContent = run ? "Pause" : "Play"; if (run) settled = false; draw(); };
  addEventListener("resize", draw);
  reset(); draw(); frame();
});
