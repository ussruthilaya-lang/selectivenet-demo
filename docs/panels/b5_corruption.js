/* B5: Extension: when the image gets worse (noise, blur, occlusion).  OWNER: Sruthilaya (Tier 2)
 * Loads data/shift.json (written by `python -m selectivenet.shift`; data-mock/ fallback). Thresholds were fixed on CLEAN data,
 * so the question is whether each method steps back (refuses more) as images degrade, and whether the answers it keeps stay right.
 * Layout of shift.json: {mock, coverage, kinds, curves:{kind:{levels, err_no_reject, cov_SR, risk_SR, cov_SN, risk_SN}},
 *   strips:[{id, y, kinds:{kind:{sr, g, acc_sr, acc_sn, pred_sr, pred_sn, row}}}], sheet: path of shift.png (row=`row`, col=level), tile}. */
Panels.register("b5", function (el, ctx) {
  const { C, classes } = ctx, pct = Viz.pct;
  el.innerHTML = `<div class="label">EXTENSION · WHY WE KEPT LOOKING</div><h2>Damage one image: what does each score do?</h2><div id="b5-body"><p class="fine">Loading…</p></div>`;
  const body = el.querySelector("#b5-body");
  const get = u => fetch(u).then(r => { if (!r.ok) throw 0; return r.json(); });
  get("data/shift.json").catch(() => get("data-mock/shift.json")).then(run, () => {
    body.innerHTML = `<p class="fine">No shift results yet. Run <code>python -m selectivenet.shift</code>.</p>`;
  });

  function run(S) {
    const kinds = S.kinds; let kind = kinds.includes("blur") ? "blur" : kinds[0], lvl = 3, sid = 0;
    const sheet = new Image(); sheet.src = S.sheet; sheet.onload = () => draw();
    body.innerHTML = `
      <div class="b5-says" id="b5says"></div>
      <div class="controls"><div class="seg" id="b5k">${kinds.map(k => `<button data-k="${k}">${k}</button>`).join("")}</div>
        <label>severity <input id="b5l" type="range" min="0" max="5" value="${lvl}"><output id="b5lo"></output></label>
        <label>image <select id="b5i">${S.strips.map((s, i) => `<option value="${i}">#${s.id} · ${classes[s.y]}</option>`).join("")}</select></label></div>
      <canvas id="b5s" class="strip"></canvas>
      <div class="b5-charts"><div class="chartwrap"><canvas id="b5cov"></canvas></div><div class="chartwrap"><canvas id="b5risk"></canvas></div></div>
      <p class="note">Left: the same image with more damage, left to right. Under each: <span style="color:var(--sr)">confidence</span> and <span style="color:var(--sn)">g</span> (✓ answers, ✗ refuses). Charts: how much each method still answers, and how often those answers are wrong, as damage grows (model trained on clean images; the line marks the chosen severity). Thresholds were fixed on clean images.</p>`;
    const $ = s => body.querySelector(s);
    function draw() {
      const c = S.curves[kind], i = lvl, L = c.levels, strip = S.strips[sid].kinds[kind];
      $("#b5lo").textContent = L[i]; $("#b5l").max = L.length - 1;
      body.querySelectorAll("#b5k button").forEach(b => b.classList.toggle("on", b.dataset.k === kind));
      const mk = (id, a, b, yl) => Viz.chart($(id), { series: [{ x: L, y: c[a].map(v => 100 * v), color: C.sr, label: "Confidence" }, { x: L, y: c[b].map(v => 100 * v), color: C.sn, label: "SelectiveNet" }],
        vline: L[i], xlim: [L[0], L[L.length - 1]], ylim: [0, Math.max(100 * Math.max(...c[a], ...c[b]) * 1.1, 5)], xlabel: kind + " severity", ylabel: yl, height: 190, yfmt: v => v.toFixed(0) + "%", xfmt: v => +v.toFixed(2) });
      mk("#b5cov", "cov_SR", "cov_SN", "answered"); mk("#b5risk", "risk_SR", "risk_SN", "wrong among answered");
      {   // plain-language reading of the chosen damage and severity: does SelectiveNet help, and where
        const cSR = c.cov_SR[i], cSN = c.cov_SN[i], rSR = c.risk_SR[i], rSN = c.risk_SN[i], f = x => Math.round(100 * x) + "%";
        const backs = cSN < cSR - 0.05, worse = rSN > rSR + 0.01;
        const verdict = L[i] === 0 ? "Undamaged: the two behave alike. Move the severity up."
          : backs && !worse && cSN < 0.1 ? `<b>It refuses almost everything.</b> SelectiveNet answers only ${f(cSN)} of images (confidence ${f(cSR)}). That avoids wrong answers, but it also gives up on most images.`
          : backs && !worse ? `<b class="ok-t">It helps here.</b> SelectiveNet steps back more (answers ${f(cSN)} vs ${f(cSR)}) and its answers are no more often wrong.`
          : backs ? `<b>It steps back more</b> (answers ${f(cSN)} vs ${f(cSR)}) but its answers are still wrong more often, so it does not help.`
          : worse ? `<b class="bad-t">It does not help here.</b> SelectiveNet keeps answering (${f(cSN)} vs ${f(cSR)}) and is wrong more often (${f(rSN)} vs ${f(rSR)} of its answers).`
          : `About the same here: answers ${f(cSN)} vs ${f(cSR)}, wrong ${f(rSN)} vs ${f(rSR)}.`;
        const where = { blur: "Where it helped: blur. g falls as the image blurs, so SelectiveNet refuses blurred images that confidence still answers.",
          noise: "Where it did not help: noise. g stays high on noisy images, so SelectiveNet keeps answering them.",
          occlusion: "Occlusion is mixed: g notices a little, but not reliably." }[kind] || "";
        $("#b5says").innerHTML = `<div>${verdict}</div><small>${where}</small>`;
      }
      const cv = $("#b5s"), T = S.tile, sc = 2.5, W = L.length * T * sc + (L.length - 1) * 8, dpr = devicePixelRatio || 1;
      cv.width = W * dpr; cv.height = (T * sc + 56) * dpr; cv.style.width = W + "px"; cv.style.height = T * sc + 56 + "px";
      const g = cv.getContext("2d"); g.scale(dpr, dpr); g.imageSmoothingEnabled = false; g.font = "11px ui-monospace, Consolas, monospace";
      L.forEach((lv, j) => {
        const x = j * (T * sc + 8); if (sheet.complete) g.drawImage(sheet, j * T, strip.row * T, T, T, x, 0, T * sc, T * sc);
        g.strokeStyle = j === i ? "#fff" : "#303030"; g.lineWidth = 2; g.strokeRect(x, 0, T * sc, T * sc);
        g.fillStyle = "#9c9c9c"; g.fillText(lv, x, T * sc + 14);
        g.fillStyle = strip.acc_sr[j] ? C.sr : "#666"; g.fillText((strip.acc_sr[j] ? "✓ " : "✗ ") + "conf " + strip.sr[j].toFixed(2), x, T * sc + 30);
        g.fillStyle = strip.acc_sn[j] ? C.sn : "#666"; g.fillText((strip.acc_sn[j] ? "✓ " : "✗ ") + "g " + strip.g[j].toFixed(1), x, T * sc + 46);
      });
    }
    body.querySelectorAll("#b5k button").forEach(b => b.onclick = () => { kind = b.dataset.k; lvl = Math.min(lvl, S.curves[kind].levels.length - 1); $("#b5l").value = lvl; draw(); });
    $("#b5l").oninput = e => { lvl = +e.target.value; draw(); };
    $("#b5i").onchange = e => { sid = +e.target.value; draw(); };
    addEventListener("resize", () => draw());
    draw();
  }
});
