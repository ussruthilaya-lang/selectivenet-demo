/* B8: "You are the car": the use-case game (+ kiosk mode).  OWNER: Sruthilaya
 * Use case = the one the authors name (Geifman & El-Yaniv, NeurIPS 2017, intro): an autonomous-driving network that can tell it does not
 * know how to respond and hands control to the human driver. CIFAR-10 images are stand-ins for what the car sees (said on screen).
 * 10 images; for each, the model's guess + confidence; you either TRUST it or HAND OVER to the driver. Wrong trusted answer = crash.
 * End: your trust rate -> the SAME number of trusts for each automatic policy on the same 10 images (top-n by its own score), plus the
 * whole-test-set error at that coverage (the fair figure). No made-up costs: the paper argues costs are hard to set, so it uses risk vs coverage.
 * "?kiosk" in the URL = desk mode: bigger text, idle attract animation, resets after 60 s of no input.   */
Panels.register("b8", function (el, ctx) {
  const { C, data, classes } = ctx, pct = Viz.pct, ROUNDS = 10, C0 = 0.8;
  const st = { queue: [], i: 0, mine: [] };
  const d0 = () => ctx.derive(C0), SNs = () => data.selectivenet[d0().key], tauSN = () => ctx.Core.calibrate(SNs().val_g, C0), tauSR = () => ctx.Core.calibrate(data.baseline.val_sr, C0);
  const idx = k => data.sample[k], wrongSN = k => ctx.errSN[d0().key][idx(k)], wrongSR = k => ctx.errSR[idx(k)];

  function deal() {                 // method-neutral mix: 4 that at least one policy would refuse, 3 that both answer but a model gets wrong, 3 easy
    const d = d0(), A = [], B = [], D = [], rnd = () => Math.random() - 0.5;
    data.sample.forEach((i, k) => { (!d.sn.accept[i] || !d.sr.accept[i] ? A : (wrongSN(k) || wrongSR(k)) ? B : D).push(k); });
    const take = (a, n) => a.sort(rnd).slice(0, n), q = [...take(A, 4), ...take(B, 3)];
    q.push(...take(D, ROUNDS - q.length));
    return q.sort(rnd);
  }

  el.classList.add("game"); el.hidden = true;
  const open = () => { el.hidden = false; document.body.classList.add("playing"); intro(); };
  const close = () => { el.hidden = true; document.body.classList.remove("playing"); };
  const shell = inner => { el.innerHTML = `<div class="gwrap"><button class="gx" aria-label="close">✕</button>${inner}</div>`; el.querySelector(".gx").onclick = close; };
  const crashes = () => st.mine.filter(r => r.trust && r.wrong).length, hands = () => st.mine.filter(r => !r.trust).length;
  const hud = () => `<div class="gbar"><span>image <b>${Math.min(st.i + 1, ROUNDS)}/${ROUNDS}</b></span><span class="hud">crashes <b class="${crashes() ? "r" : ""}">${crashes()}</b> · hand-overs <b>${hands()}</b></span></div>`;

  function intro() {
    shell(`<div class="label">THE USE CASE</div><h2>You are the car</h2>
      <p class="sub">An autonomous car sees something ahead. Trust the model’s answer, or hand control to the driver?</p>
      <p class="small">The authors’ own example: a driving network that knows it doesn’t know, and hands over in advance. Images here are stand-ins from CIFAR-10.</p>
      <div class="rbtn"><button class="btn big ok" id="go">Start the drive →</button></div>`);
    el.querySelector("#go").onclick = () => { st.queue = deal(); st.i = 0; st.mine = []; round(); };
  }

  function round() {
    if (st.i >= ROUNDS) return end();
    const k = st.queue[st.i], probs = SNs().probs[k], top = probs.map((p, j) => [p, j]).sort((a, b) => b[0] - a[0])[0];
    shell(`${hud()}<div class="road"><div class="sky"></div><div class="lane"></div><div class="obj" id="ob"><div class="tag">${classes[top[1]]} · ${Math.round(100 * top[0])}%</div></div><div class="hood"></div><div class="fx" id="fx"></div></div>
      <div class="rbtn" id="rb"><button class="btn big ok">Trust it · keep driving</button><button class="btn big no">Hand over to the driver</button><button class="btn lk">Look inside the model</button></div><div id="rr"></div>`);
    el.querySelector("#ob").prepend(Viz.thumb(ctx, k, 120));
    const b = el.querySelectorAll("#rb button");
    b[0].onclick = () => choose(k, true); b[1].onclick = () => choose(k, false); b[2].onclick = () => zoom(k);
  }

  function choose(k, trust) {
    const wrong = wrongSN(k), i = idx(k), truth = data.y[i];
    st.mine.push({ k, trust, wrong });
    el.querySelector("#rb").hidden = true;
    const fx = el.querySelector("#fx"), crash = trust && wrong;
    fx.className = "fx " + (crash ? "crash" : trust ? "ok" : "hand"); fx.textContent = crash ? "CRASH" : trust ? "CLEAR" : "DRIVER TAKES OVER";
    el.querySelector(".hud").innerHTML = `crashes <b class="${crashes() ? "r" : ""}">${crashes()}</b> · hand-overs <b>${hands()}</b>`;
    el.querySelector("#rr").innerHTML = `<div class="reveal ${crash ? "bad" : trust ? "ok" : "hand"}"><p>It was a <b>${classes[truth]}</b> — the model was <b>${wrong ? "wrong" : "right"}</b>. ${crash ? "A wrong answer went out." : trust ? "" : (wrong ? "Good call: handing over avoided a wrong answer." : "The driver had to step in for an image the model had right.")}</p>
      <button class="btn big nx">${st.i + 1 < ROUNDS ? "Next →" : "See the result →"}</button></div>`;
    el.querySelector(".nx").onclick = () => { st.i++; round(); };
  }

  function zoom(k) {                // the model's decision, step by step, with this image's real numbers
    const i = idx(k), S = SNs(), B = data.baseline, truth = data.y[i], gl = S.test_g[i], g = 1 / (1 + Math.exp(-gl)), kappa = B.test_sr[i], pr = S.probs[k];
    const top = pr.map((p, j) => [p, j]).sort((a, b) => b[0] - a[0]).slice(0, 3), cutG = 1 / (1 + Math.exp(-tauSN())), sn = gl >= tauSN(), sr = kappa >= tauSR();
    const m = document.createElement("div"); m.className = "zoom";
    m.innerHTML = `<div class="zin"><button class="gx">✕</button><div class="label">INSIDE THE MODEL · this image · cutoffs set for ${Math.round(100 * C0)}% trusted</div>
      <div class="zchain">
        <div class="zs" style="--d:0"><span>1 · image</span><div id="zp"></div><small>true class: ${classes[truth]}</small></div><i>→</i>
        <div class="zs" style="--d:1"><span>2 · body</span><div class="zbody"><u></u><u></u><u></u><u></u></div><small>learns the picture’s features</small></div><i>→</i>
        <div class="zs" style="--d:2"><span>3 · f: “what is it?”</span>${top.map(([p, j]) => `<div class="bar"><span>${classes[j]}</span><div><i style="width:${100 * p}%;background:${C.sn}"></i></div><em>${Math.round(100 * p)}%</em></div>`).join("")}</div><i>→</i>
        <div class="zs hl" style="--d:3"><span>4 · g: “should I answer?”</span><b class="zg">${g.toFixed(2)}</b><div class="gauge2"><i style="left:${100 * g}%"></i><u style="left:${100 * cutG}%"></u></div>
          <small>cutoff ${cutG.toFixed(2)} → <b>${sn ? "trust" : "hand over"}</b></small></div></div>
      <ul class="zmath">
        <li><b>The cutoff</b> was set on 5,000 held-out images so that about ${Math.round(100 * C0)}% of images are trusted.</li>
        <li><b>g</b> was trained to rise only for images whose loss is below the batch’s average loss ℓ*; a low g means “this looks like images I get wrong”.</li>
        <li><b>Confidence only</b> uses the top class probability instead: ${Math.round(100 * kappa)}% against its cutoff ${Math.round(100 * tauSR())}% → <b>${sr ? "trust" : "hand over"}</b>.</li></ul></div>`;
    el.append(m); m.querySelector("#zp").append(Viz.thumb(ctx, k, 84)); m.querySelector(".gx").onclick = () => m.remove();
    m.onclick = e => { if (e.target === m) m.remove(); };
  }

  function end() {
    const n = st.mine.filter(r => r.trust).length, c = Math.min(1, Math.max(0.5, n / ROUNDS)), d = ctx.derive(c);
    const S = data.selectivenet[d.key], B = data.baseline, q = st.queue;
    const topN = (score, bad) => { const ord = q.slice().sort((a, b) => score(b) - score(a)).slice(0, n); return ord.filter(bad).length; };
    const myBad = crashes(), snBad = topN(k => S.test_g[idx(k)], k => ctx.errSN[d.key][idx(k)]), srBad = topN(k => B.test_sr[idx(k)], k => ctx.errSR[idx(k)]);
    const rSN = d.sn.risk, rSR = d.sr.risk, win = rSR - rSN > 0.005 ? "SelectiveNet" : rSN - rSR > 0.005 ? "confidence rejection" : null;
    shell(`<div class="label">RESULT</div><h2>You trusted ${n} of ${ROUNDS} · ${myBad} crash${myBad === 1 ? "" : "es"}</h2>
      <table class="tbl"><tr><th>same number trusted (${n})</th><th>crashes on these ${ROUNDS} images</th><th>wrong rate when trusting, whole test set at ${Math.round(100 * c)}% (fair)</th></tr>
        <tr><td>You</td><td>${myBad}</td><td>–</td></tr>
        <tr><td style="color:${C.sn}">SelectiveNet</td><td>${snBad}</td><td>${pct(rSN)}</td></tr>
        <tr><td style="color:${C.sr}">Confidence only</td><td>${srBad}</td><td>${pct(rSR)}</td></tr></table>
      ${Viz.verdict(win ? "yes" : "maybe", win ? `At the same trust rate, ${win} makes fewer wrong answers across the whole test set.` : "At this trust rate both methods make about the same share of wrong answers.", ctx)}
      <p class="small">Ten images are a small sample, so the whole-test-set column is the figure to trust. Each method picks its own most-sure images.</p>
      <div class="rbtn"><button class="btn big ok" id="ag">Drive again</button><button class="btn big no" id="cl">Back to the paper</button></div>`);
    el.querySelector("#ag").onclick = intro; el.querySelector("#cl").onclick = close;
  }

  const nav = document.createElement("div"); nav.className = "topnav";
  nav.innerHTML = `<button class="btn play">▶ Play: you are the car</button>`;
  document.body.append(nav); nav.querySelector(".play").onclick = open;

  if (/[?&]kiosk\b/.test(location.search)) {
    document.body.classList.add("kiosk");
    let last = Date.now(), t = 0, auto = true;
    const poke = () => { last = Date.now(); auto = false; };
    ["pointerdown", "pointermove", "keydown", "wheel", "touchstart"].forEach(ev => addEventListener(ev, poke, { passive: true }));
    setInterval(() => {
      const idle = Date.now() - last;
      if (idle > 60000 && !auto) { auto = true; close(); scrollTo({ top: 0 }); ctx.set({ selected: null }); }
      if (idle > 15000) auto = true;
      if (auto && el.hidden) { t += 0.02; ctx.set({ coverage: 0.76 + 0.2 * Math.sin(t) }); }
    }, 60);
  }
});
