/* B1: the accept/reject slider.  OWNER: Sruthilaya
 * 3D grid: answered images STAND UP as blocks (top face = image, side face = its edge colour, ground shadow);
 * refused images lie flat and faded on the floor. Drag to tilt the whole grid, double-click to reset.
 * Pure canvas 2D with a simple oblique projection, so no libraries. */
Panels.register("b1", function (el, ctx) {
  const { C, data, state } = ctx, S = data.sprite, N = data.sample.length;
  const PADX = 48, PADY = 56;
  const W = S.cols * 22 + 2 * PADX;                                       // canvas width is fixed; the cells grow when fewer images are shown
  let COLS = S.cols, CW = 22, FW = CW - 6;
  const FOCUS_IDS = ["cat", "dog"].map(n => ctx.classes.indexOf(n));       // "focus" only changes what is drawn and counted, never the models
  let vis = [], ROWS = 1, H = 100;                                         // visible images (positions in the sample), rows, canvas height
  const focused = () => state.focus === "catdog";
  const VIEW0 = { sq: 0.58, shear: 0.06 };                         // sq: how flat the floor looks (0.85 = top-down, 0.35 = low angle)
  const view = { ...VIEW0 };

  el.innerHTML = `
    <div class="label">THE DEMO</div>
    <h2>Who gets answered?</h2>
    <div class="split demo3">
      <div class="side" id="b1-side"><div id="b1-hl"></div></div>
      <div class="main">
        <div class="label">TRY IT YOURSELF</div>
        <div class="controls">
          <label>Coverage <output id="b1-cov"></output><input id="b1-slider" type="range" min="50" max="100" value="80"></label>
          <div class="seg" id="b1-view">
            <button data-v="compare">Compare</button>
            <button data-v="sn" class="on">SelectiveNet</button>
            <button data-v="sr">Confidence only</button>
          </div>
          <div class="seg" id="b1-focus" title="Show only cats and dogs, the hardest pair to tell apart">
            <button data-f="all" class="on">All classes</button>
            <button data-f="catdog">Cats &amp; dogs</button>
          </div>
          <label>Model <select id="b1-model"><option value="auto">auto</option>${ctx.keys.map(k => `<option value="${k}">c=${k}</option>`).join("")}</select></label>
        </div>
        <div class="cards" id="b1-cards"></div>
        <div class="gridwrap"><canvas id="b1-canvas" width="${W}" height="100"></canvas></div>
        <div class="legend" id="b1-legend"></div>
        <p class="fine">drag to tilt · hover to inspect · click to pin</p>
        <aside id="b2" class="inspector"></aside>
      </div>
    </div>`;

  const cv = el.querySelector("#b1-canvas"), g2 = cv.getContext("2d");
  g2.imageSmoothingEnabled = false;
  let rects = [];                                                  // screen rect of every image, for drawing and hit-testing

  function layout() {                                              // which images are shown, and the canvas size that fits them
    COLS = focused() ? 20 : S.cols; CW = focused() ? 44 : 22; FW = CW - 6;   // cats & dogs: half the columns, double-size tiles (same canvas width)
    vis = [];
    for (let k = 0; k < N; k++) if (!focused() || FOCUS_IDS.includes(ctx.y[data.sample[k]])) vis.push(k);
    ROWS = Math.max(1, Math.ceil(vis.length / COLS));
    const h = Math.round(ROWS * CW * 0.66 + 76);
    if (cv.height !== h) { cv.height = h; g2.imageSmoothingEnabled = false; }   // resizing resets the canvas state
    H = h;
  }

  function project(d, v) {
    const lift = 32 * (1 - 0.8 * view.sq), th = FW * view.sq, y0 = (H - (ROWS * CW * view.sq + lift)) / 2 + lift;   // centred vertically
    rects = new Array(vis.length);
    for (let p = 0; p < vis.length; p++) {
      const k = vis[p], col = p % COLS, row = Math.floor(p / COLS), i = data.sample[k], aSN = d.sn.accept[i], aSR = d.sr.accept[i];
      const up = v === "sn" ? aSN : v === "sr" ? aSR : (aSN || aSR);
      const x = PADX + col * CW + (row - ROWS / 2) * view.shear * CW * 0.6, y = y0 + row * CW * view.sq;
      rects[p] = { k, i, x, y, up, aSN, aSR, lift: up ? lift : 0, th };
    }
  }

  function draw() {
    const c = state.coverage, d = ctx.derive(c), v = state.view;
    el.querySelector("#b1-cov").textContent = Math.round(c * 100) + "%";
    layout();
    project(d, v);

    const floor = g2.createLinearGradient(0, 0, 0, H);
    floor.addColorStop(0, "#0b0b0b"); floor.addColorStop(1, "#171717");
    g2.fillStyle = floor; g2.fillRect(0, 0, W, H);

    const tileXY = k => [(k % S.cols) * S.tile, Math.floor(k / S.cols) * S.tile];   // position in the image sprite (always its own layout)
    for (const r of rects) {                                       // back row to front row, so front blocks hide the ones behind
      const [sx, sy] = tileXY(r.k);
      if (!r.up) {                                                 // refused: flat, faded, slightly smaller
        g2.globalAlpha = 0.28;
        g2.drawImage(ctx.sprite, sx, sy, S.tile, S.tile, r.x + 3, r.y + 2, FW - 6, r.th * 0.72);
        g2.globalAlpha = 1;
        continue;
      }
      g2.fillStyle = "rgba(0,0,0,.55)";                            // ground shadow, offset away from the "light"
      g2.fillRect(r.x + 4, r.y + 3, FW, r.th);
      g2.drawImage(ctx.sprite, sx, sy + S.tile - 1, S.tile, 1, r.x, r.y - r.lift + r.th, FW, r.lift);   // side face = the image's bottom edge
      g2.fillStyle = "rgba(0,0,0,.38)"; g2.fillRect(r.x, r.y - r.lift + r.th, FW, r.lift);
      g2.drawImage(ctx.sprite, sx, sy, S.tile, S.tile, r.x, r.y - r.lift, FW, r.th);                     // top face = the image
      let ring = null;
      if (v === "compare") ring = r.aSN && !r.aSR ? C.sn : r.aSR && !r.aSN ? C.sr : null;
      else if (v === "sn" ? ctx.errSN[d.key][r.i] : ctx.errSR[r.i]) ring = C.bad;
      if (ring) { g2.strokeStyle = ring; g2.lineWidth = 2; g2.strokeRect(r.x + 1, r.y - r.lift + 1, FW - 2, r.th - 2); }
    }
    const sel = state.selected === null ? undefined : rects.find(r => r.k === state.selected);
    if (sel) {
      const r = sel;
      g2.strokeStyle = "#fff"; g2.lineWidth = 2; g2.strokeRect(r.x - 1, r.y - r.lift - 1, FW + 2, r.th + r.lift + 2);
    }

    // the numbers cover exactly the images the focus selects (all 10,000 test images, or only the test cats and dogs), same thresholds
    const inF = i => !focused() || FOCUS_IDS.includes(ctx.y[i]), errSNk = ctx.errSN[d.key];
    const tally = (accept, err) => { let n = 0, a = 0, bad = 0; for (let i = 0; i < err.length; i++) if (inF(i)) { n++; if (accept[i]) { a++; bad += err[i]; } } return { cov: a / n, risk: a ? bad / a : NaN, n }; };
    const tSR = tally(d.sr.accept, ctx.errSR), tSN = tally(d.sn.accept, errSNk);
    const err = v === "sr" ? ctx.errSR : errSNk, me = v === "sr" ? d.sr : d.sn;
    let total = 0, caught = 0, differ = 0;
    for (let i = 0; i < err.length; i++) if (inF(i)) { if (err[i]) { total++; if (!me.accept[i]) caught++; } if (d.sn.accept[i] !== d.sr.accept[i]) differ++; }
    const pct = x => (100 * x).toFixed(1) + "%";
    el.querySelector("#b1-cards").innerHTML = `
      ${focused() ? `<p class="fine focusnote">Cats and dogs only: the ${tSR.n.toLocaleString()} test cats and dogs, same thresholds as before. This is the hardest pair in CIFAR-10, so mistakes are more common.</p>` : ""}
      <div class="card sr"><span>Confidence only</span><b>${pct(tSR.risk)}</b><small>risk · coverage ${pct(tSR.cov)}</small></div>
      <div class="card sn"><span>SelectiveNet (c=${d.key})</span><b>${pct(tSN.risk)}</b><small>risk · coverage ${pct(tSN.cov)}</small></div>
      <div class="card"><span>Mistakes caught</span><b>${caught.toLocaleString()} of ${total.toLocaleString()}</b><small>wrong answers refused</small></div>
      <div class="card"><span>Methods disagree on</span><b>${differ.toLocaleString()}</b><small>images</small></div>`;
    el.querySelector("#b1-legend").innerHTML = v === "compare"
      ? `<i style="background:${C.sn}"></i> SelectiveNet only &nbsp; <i style="background:${C.sr}"></i> confidence only &nbsp; <i class="plain"></i> both &nbsp; <i class="dim"></i> neither`
      : `<i style="background:${C.bad}"></i> wrong answer &nbsp; <i class="plain"></i> answered (standing) &nbsp; <i class="dim"></i> refused (flat)`;
  }

  const slider = el.querySelector("#b1-slider");
  slider.oninput = () => ctx.set({ coverage: slider.value / 100 });
  el.querySelector("#b1-model").onchange = e => ctx.set({ sn: e.target.value });
  el.querySelectorAll("#b1-focus button").forEach(b => b.onclick = () => {
    el.querySelectorAll("#b1-focus button").forEach(x => x.classList.toggle("on", x === b));
    ctx.set({ focus: b.dataset.f, selected: null });
  });
  el.querySelectorAll("#b1-view button").forEach(b => b.onclick = () => {
    el.querySelectorAll("#b1-view button").forEach(x => x.classList.toggle("on", x === b));
    ctx.set({ view: b.dataset.v });
  });

  function toCanvas(e) { const r = cv.getBoundingClientRect(), s = cv.width / r.width; return [(e.clientX - r.left) * s, (e.clientY - r.top) * s]; }
  function cellAt(e) {                                             // the whole cell (gaps included) responds, front-most block first
    const [px, py] = toCanvas(e), step = CW * view.sq;
    for (let p = rects.length - 1; p >= 0; p--) {
      const r = rects[p], x0 = r.x - (CW - FW) / 2, top = r.y - r.lift;
      if (px >= x0 && px < x0 + CW && py >= top && py < r.y + step) return r.k;
    }
    return null;
  }

  // drag to tilt (sideways = shear, up/down = how flat); a click without dragging selects an image
  let drag = null, dragged = false, raf = 0, lastHover = null;
  const redraw = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; draw(); }); };
  cv.onpointerdown = e => { drag = { x: e.clientX, y: e.clientY, sq: view.sq, shear: view.shear }; dragged = false; cv.setPointerCapture(e.pointerId); };
  cv.onpointerup = () => { drag = null; cv.classList.remove("drag"); };
  cv.ondblclick = () => { Object.assign(view, VIEW0); redraw(); };
  cv.onpointermove = e => {
    if (drag) {
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 5) { dragged = true; cv.classList.add("drag"); lastHover = null; ctx.hover(null); }
      if (dragged) {
        view.shear = Math.max(-0.22, Math.min(0.22, drag.shear + dx / 900));
        view.sq = Math.max(0.35, Math.min(0.7, drag.sq + dy / 600));
        redraw();
        return;
      }
    }
    const k = cellAt(e);
    if (k !== lastHover) { lastHover = k; ctx.hover(k); }
  };
  cv.onpointerleave = () => { lastHover = null; ctx.hover(null); };
  cv.onclick = e => {
    if (dragged) { dragged = false; return; }
    const k = cellAt(e);
    if (k !== null) ctx.set({ selected: k });
  };

  ctx.on(draw); draw();
});
