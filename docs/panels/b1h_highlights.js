/* Tab 3, left side: the default view. A fixed proof at 80% coverage, computed from the loaded results (nothing typed by hand).
 * The right side (b1) is for the audience to try. This panel is drawn inside b1's left column (#b1-hl). OWNER: Sruthilaya. */
Panels.register("b1h", function (el, ctx) {
  const host = document.getElementById("b1-hl"); if (!host) return;
  const D = ctx.data, c = 0.8, d = ctx.derive(c), eSN = ctx.errSN[d.key], eSR = ctx.errSR, N = eSR.length, pc = x => (100 * x).toFixed(1) + "%";
  let aSR = 0, aSN = 0, wSR = 0, wSN = 0, onlySR = [], onlySN = [], rSR = 0, rSN = 0;
  for (let i = 0; i < N; i++) {
    const a = d.sr.accept[i], b = d.sn.accept[i];
    if (a) { aSR++; wSR += eSR[i]; } if (b) { aSN++; wSN += eSN[i]; }
    if (a && !b) { onlySR.push(i); rSR += 1 - eSR[i]; } if (b && !a) { onlySN.push(i); rSN += 1 - eSN[i]; }
  }
  const fewer = wSR < wSN ? "confidence" : "SelectiveNet", m = Math.abs(wSN - wSR);
  const pos = new Map(D.sample.map((i, k) => [i, k]));
  const strip = (ids, err) => { const s = document.createElement("div"); s.className = "hl-strip";
    ids.filter(i => pos.has(i)).slice(0, 6).forEach(i => { const t = Viz.thumb(ctx, pos.get(i), 44); t.className += err[i] ? " bad" : " good"; s.appendChild(t); }); return s; };
  host.innerHTML = `
    <div class="label">THE DEFAULT VIEW · 80% COVERAGE</div>
    <div class="hl-step"><b>1 · Same share answered.</b> Confidence answers ${aSR.toLocaleString()} and SelectiveNet ${aSN.toLocaleString()} of ${N.toLocaleString()} test images, so the comparison is fair.</div>
    <div class="hl-step"><b>2 · Count the wrong answers.</b>
      <div class="hl-bars">
        <div><span class="sr-t">Confidence</span><i style="width:${100 * wSR / Math.max(wSR, wSN)}%" class="sr"></i><b>${wSR}</b></div>
        <div><span class="sn-t">SelectiveNet</span><i style="width:${100 * wSN / Math.max(wSR, wSN)}%" class="sn"></i><b>${wSN}</b></div>
      </div>
      <small>${fewer === "confidence" ? "Confidence" : "SelectiveNet"} makes ${m} fewer mistakes (${pc(wSR / aSR)} of its answers wrong, against ${pc(wSN / aSN)}).</small></div>
    <div class="hl-step"><b>3 · Where they differ.</b> ${(onlySR.length + onlySN.length).toLocaleString()} images are answered by only one method.
      <div class="hl-two">
        <div><small class="sr-t">only confidence answers</small><div id="hl-a"></div><small>${pc(rSR / Math.max(1, onlySR.length))} of these are right</small></div>
        <div><small class="sn-t">only SelectiveNet answers</small><div id="hl-b"></div><small>${pc(rSN / Math.max(1, onlySN.length))} of these are right</small></div>
      </div>
      <small class="hl-key"><i class="g"></i>right <i class="r"></i>wrong</small></div>
    <div class="hl-try"><b>Try on the right</b><ul>
      <li>Set <em>Compare</em> and find images only one method answers.</li>
      <li>Drag coverage to 100%: both answer everything, so they are equal.</li>
      <li>Click an image to see what f and g computed.</li></ul></div>`;
  host.querySelector("#hl-a").appendChild(strip(onlySR, eSR));
  host.querySelector("#hl-b").appendChild(strip(onlySN, eSN));
});
