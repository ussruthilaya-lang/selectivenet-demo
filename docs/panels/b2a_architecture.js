/* Tab 2, "Model internals": the architecture in one picture (from the abstract: a shared representation with prediction,
 * selection and auxiliary heads) and the loss in plain words. The learning demo (b7) and the per-image inspector follow. OWNER: Divya (seeded by Sruthilaya). */
Panels.register("b2a", function (el, ctx) {
  el.innerHTML = `
    <div class="label">MODEL INTERNALS</div>
    <h2>One body, three heads</h2>
    <div class="arch">
      <div class="a-col"><div class="a-box a-in">image<small>32 × 32 × 3</small></div></div>
      <div class="a-arrow">→</div>
      <div class="a-col"><div class="a-box a-body">shared body<small>six 3×3 convolutions, then a 512-number summary of the image</small></div></div>
      <div class="a-arrow">→</div>
      <div class="a-col a-heads">
        <div class="a-box a-f"><b>f</b> predict<small>which of the 10 classes</small></div>
        <div class="a-box a-g"><b>g</b> select<small>answer this one? a score from 0 to 1</small></div>
        <div class="a-box a-h"><b>h</b> helper<small>only used while training</small></div>
      </div>
    </div>
    <div class="cards">
      <div class="card"><span>Selective risk</span><small>how wrong the answers are, weighted by how much <em>g</em> wants to answer each image</small></div>
      <div class="card"><span>Coverage penalty</span><small>costs nothing while the network answers enough images, and a lot once it answers too few</small></div>
      <div class="card"><span>Helper loss</span><small>keeps the body learning from <em>every</em> image, so it cannot give up on the hard ones</small></div>
    </div>
    <h3>Two scores for the same image</h3>
    <div class="ways">
      <div class="way sr"><b>Confidence</b> · the baseline’s score
        <p class="fine">Read from <em>f</em>: the highest of its 10 probabilities, such as 0.90 for “dog 90%, cat 8%, frog 2%”. <em>f</em> was never trained to say whether to answer, so this is a by-product.</p></div>
      <div class="way sn"><b>g</b> · SelectiveNet’s score
        <p class="fine">A small extra network that reads the same 512-number summary as <em>f</em> (one hidden layer, then one number from 0 to 1). It is trained to be high on images the model should answer, using the loss below.</p></div>
    </div>
    <p class="note">Both turn into a decision the same way: pick a cutoff so that the share of images you want answered gets through, and refuse the rest.</p>
    <div id="b2a-ex" class="exrow"></div>
    <p class="lede">The baseline has the same body and the same <em>f</em>, with no <em>g</em> and no <em>h</em>. Any difference between the two comes from how they were trained and how they decide to refuse. Click an image in the Results &amp; demo tab to see what <em>f</em> and <em>g</em> computed for it.</p>`;

  // one real image where the two scores disagree (the first such image in the display sample), computed from the loaded results
  const d = ctx.derive(0.8), D = ctx.data, SN = D.selectivenet[d.key], B = D.baseline, ex = el.querySelector("#b2a-ex"), pc = Viz.pct;
  const dis = D.sample.map((i, k) => k).filter(k => d.sr.accept[D.sample[k]] !== d.sn.accept[D.sample[k]]);
  const k = dis.find(k => d.sr.accept[D.sample[k]] && ctx.errSR[D.sample[k]]) ?? dis[0];
  if (k !== undefined) {
    const i = D.sample[k], top = P => P.indexOf(Math.max(...P)), gv = 1 / (1 + Math.exp(-SN.test_g[i])), cut = 1 / (1 + Math.exp(-d.tauSN));
    const says = (a, w) => `<b class="${a ? "ok" : ""}">${a ? "answers" : "refuses"}</b>`;
    ex.appendChild(Viz.thumb(ctx, k, 72));
    const txt = document.createElement("div");
    txt.innerHTML = `<b>An example where g catches a confident mistake</b> (the first one in the sample; it is not typical) at 80% coverage: a picture of a <b>${ctx.classes[D.y[i]]}</b>, which the baseline calls <b>${ctx.classes[top(B.probs[k])]}</b>.<br>
      Confidence is <b>${B.test_sr[i].toFixed(2)}</b> (cutoff ${d.tauSR.toFixed(2)}), so confidence rejection ${says(d.sr.accept[i])}.
      g is <b>${gv.toFixed(2)}</b> (cutoff ${cut.toFixed(2)}), so SelectiveNet ${says(d.sn.accept[i])}.
      <span class="fine">How often each score is right overall is what the Results tab measures.</span>`;
    ex.appendChild(txt);
  }
});