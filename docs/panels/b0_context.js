/* B0: context & timeline.  OWNER: Reina (Context / Historian). First draft written by Sruthilaya on Reina's behalf: Reina reviews, edits wording, adds/removes milestones.
 * Every entry below was checked against the paper's own page or a publisher/arXiv listing (links shown on the page).
 * To edit: change the TIMELINE array only. kind: "found" (foundation), "base" (the confidence baseline), "paper" (SelectiveNet), "rel" (related), "chal" (challenges it). */
Panels.register("b0", function (el, ctx) {
  const TIMELINE = [
    { year: 1957, kind: "found", name: "Chow", cite: "C. K. Chow, IRE Trans. Electronic Computers 6(4), 247–254",
      text: "A character recognizer with a rejection channel: the first treatment of trading error rate against rejection rate with statistical decision theory." },
    { year: 2010, kind: "found", name: "El-Yaniv & Wiener", cite: "JMLR 11, 1605–1641", url: "https://jmlr.org/papers/v11/el-yaniv10a.html",
      text: "Formalized selective classification and the risk–coverage trade-off (noise-free setting)." },
    { year: 2017, kind: "base", name: "Softmax Response", cite: "Geifman & El-Yaniv, NeurIPS 2017", url: "https://arxiv.org/abs/1705.08500",
      text: "Train an ordinary network, then refuse whenever its top softmax output is below a threshold. This is our baseline." },
    { year: 2019, kind: "paper", name: "SelectiveNet", cite: "Geifman & El-Yaniv, ICML 2019 (PMLR 97, 2151–2159)", url: "https://proceedings.mlr.press/v97/geifman19a.html",
      text: "Learn the predictor and a selection head together, for a chosen coverage. The paper this project examines." },
    { year: 2019, kind: "rel", name: "Deep Gamblers", cite: "Liu et al., NeurIPS 2019", url: "https://proceedings.neurips.cc/paper/2019/hash/0c4b1eeb45c90b52bfb9d07943d855ab-Abstract.html",
      text: "Adds an extra “abstain” class and trains with a loss from portfolio theory." },
    { year: 2020, kind: "rel", name: "Self-Adaptive Training", cite: "Huang et al., NeurIPS 2020", url: "https://proceedings.neurips.cc/paper/2020/hash/e0ab531ec312161511493b002f9be2ee-Abstract.html",
      text: "Adjusts training targets using the model’s own predictions; one of its two applications is selective classification." },
    { year: 2023, kind: "chal", name: "Feng et al.", cite: "“Towards Better Selective Classification”, ICLR 2023", url: "https://arxiv.org/abs/2206.09034",
      text: "Argues that the gains of earlier trained-selector methods likely come from a better classifier, not from the selection mechanism, and that softmax-based selection can be strongest." },
    { year: 2026, kind: "rel", name: "Yes-Man Syndrome", cite: "Yeke et al., 2026", url: "https://purseclab.github.io/RoboAbstention/",
      text: "Benchmarks abstention in embodied robotic agents: the same question beyond image classification." },
  ];
  let active = 3;                                                     // start on SelectiveNet

  el.innerHTML = `
    <div class="label">00 · CONTEXT</div>
    <h2>The question</h2>
    <p class="big">Does <em>learning</em> when to abstain beat thresholding confidence, <span class="u">at the same coverage</span>?</p>
    <div class="tl" id="tl">${TIMELINE.map((t, i) => `<button class="tn ${t.kind}" data-i="${i}"><span class="dot"></span><b>${t.year}</b><small>${t.name}</small></button>`).join("")}</div>
    <div class="tl-detail" id="tl-d"></div>`;

  const nodes = el.querySelectorAll(".tn"), box = el.querySelector("#tl-d");
  function show(i) {
    active = i; const t = TIMELINE[i];
    nodes.forEach((n, j) => n.classList.toggle("on", j === i));
    box.className = "tl-detail " + t.kind;
    box.innerHTML = `<div><b>${t.year} · ${t.name}</b> <small>${t.cite}</small></div><p>${t.text}</p>${t.url ? `<a href="${t.url}" target="_blank" rel="noopener">source ↗</a>` : ""}`;
  }
  nodes.forEach(n => { n.onclick = () => show(+n.dataset.i); n.onmouseenter = () => show(+n.dataset.i); });
  show(active);
});
