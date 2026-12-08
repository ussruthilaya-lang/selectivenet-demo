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
    <p class="lede">The baseline has the same body and the same <em>f</em>, with no <em>g</em> and no <em>h</em>. Any difference between the two comes from how they were trained and how they decide to refuse. Click an image in the Results &amp; demo tab to see what <em>f</em> and <em>g</em> computed for it.</p>`;
});
