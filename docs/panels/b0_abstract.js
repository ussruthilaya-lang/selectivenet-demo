/* Tab 1, "The idea": just the idea, on one screen. OWNER: Sruthilaya.
 * Four steps from the abstract: the problem, two ways to say "I don't know", why this paper, our question. Results live in the next tabs. */
Panels.register("b0", function (el) {
  el.innerHTML = `
    <div class="label">THE IDEA</div>
    <h2>When should a vision model say “I don’t know”?</h2>
    <div class="abs tight">
      <div class="abs-step"><span class="abs-n">1</span><div><h3>The problem</h3>
        <p>A camera model that drives, inspects or diagnoses must know <b>when its answer is reliable</b>. A confident wrong answer is the dangerous one.</p></div></div>

      <div class="abs-step"><span class="abs-n">2</span><div><h3>Two ways to refuse</h3>
        <div class="ways">
          <div class="way sr"><b>Confidence rejection</b>
            <div class="flow"><i>train a classifier</i><u>→</u><i>look at its confidence</i><u>→</u><i>refuse the lowest</i></div>
            <small><b>Confidence</b> is the highest probability the classifier gives: “dog 90%, cat 8%, frog 2%” has confidence 0.90. The refusing rule is added afterwards.</small></div>
          <div class="way sn"><b>SelectiveNet</b>
            <div class="flow"><i>one shared body</i><u>→</u><i>predict + select</i></div>
            <small>Trained together for a chosen coverage. It adds a score <b>g</b>, from 0 to 1, that the network <em>learns</em>: how safe is it to answer this image?</small></div>
        </div></div></div>

      <div class="abs-step"><span class="abs-n">3</span><div><h3>Why this paper</h3>
        <p>SelectiveNet (Geifman &amp; El-Yaniv, ICML 2019) builds the refusing into the network: one training run, for the coverage you choose. It claims a better risk–coverage trade-off than confidence thresholding on CIFAR-10, SVHN and Cats vs. Dogs.</p></div></div>

      <div class="abs-step"><span class="abs-n">4</span><div><h3>Our question</h3>
        <p>At the <b>same coverage</b> (the same share of images answered), does <em>learning</em> to abstain beat simply thresholding confidence?</p></div></div>
    </div>
    <p class="note idea-go">Next: how the model works, then our results. <a href="#model">The model →</a></p>`;
});
