/* Tab 1, "The idea": the project abstract as a picture. OWNER: Sruthilaya.
 * Four steps taken from the abstract: the problem, the two ways to say "I don't know", our question, what we did.
 * The one-line finding is computed from the data, never typed in. */
Panels.register("b0", function (el, ctx) {
  const rows = Viz.compare(ctx), n = rows.length, srWins = rows.filter(r => r.sr.risk < r.sn.risk).length, snWins = rows.filter(r => r.sn.risk < r.sr.risk).length;
  const found = srWins === n ? `In our reproduction the plain confidence baseline made <b>fewer mistakes</b> than SelectiveNet at all ${n} coverages we tested.`
    : snWins === n ? `In our reproduction SelectiveNet made <b>fewer mistakes</b> than the confidence baseline at all ${n} coverages we tested.`
    : `In our reproduction the winner depends on the coverage: SelectiveNet was better at ${snWins} of ${n}.`;
  el.innerHTML = `
    <div class="label">THE IDEA</div>
    <h2>When should a vision model say “I don’t know”?</h2>
    <div class="abs">
      <div class="abs-step"><span class="abs-n">1</span><div><h3>The problem</h3>
        <p>A camera model that drives, inspects or diagnoses must know <b>when its answer is reliable</b>. A confident wrong answer is the dangerous one.</p>
        <p class="note">Related: Yeke et al. (2026), <a href="https://purseclab.github.io/RoboAbstention/">The Yes-Man Syndrome: Benchmarking Abstention in Embodied Robotic Agents</a>.</p></div></div>

      <div class="abs-step"><span class="abs-n">2</span><div><h3>Two ways to refuse</h3>
        <div class="ways">
          <div class="way sr"><b>Confidence rejection</b>
            <div class="flow"><i>train a classifier</i><u>→</u><i>look at its confidence</i><u>→</u><i>refuse the lowest</i></div>
            <small><b>Confidence</b> is the highest probability the classifier gives: “dog 90%, cat 8%, frog 2%” has confidence 0.90. The refusing rule is added afterwards.</small></div>
          <div class="way sn"><b>SelectiveNet</b>
            <div class="flow"><i>one shared body</i><u>→</u><i>predict + select, trained together for a chosen coverage</i></div>
            <small>It adds a score <b>g</b>, from 0 to 1, that the network <em>learns</em>: how safe is it to answer this image? It learns which images it is responsible for.</small></div>
        </div></div></div>

      <div class="abs-step"><span class="abs-n">3</span><div><h3>Why this paper</h3>
        <p>Most reject options were a cutoff on the confidence of a network that was already trained. <b>SelectiveNet</b> (Geifman &amp; El-Yaniv, ICML 2019) builds the refusing into the network: one training run, for the coverage you choose.</p>
        <p class="note">It claims a better risk–coverage trade-off than confidence thresholding and MC-dropout on CIFAR-10, SVHN and Cats vs. Dogs. That is the claim we test.</p></div></div>

      <div class="abs-step"><span class="abs-n">4</span><div><h3>Our question</h3>
        <p>At the <b>same coverage</b> (the same share of images answered), does <em>learning</em> to abstain beat simply thresholding confidence?</p></div></div>

      <div class="abs-step"><span class="abs-n">5</span><div><h3>What we did</h3>
        <div class="did">
          <div><b>Reproduced</b><small>SelectiveNet and a baseline on CIFAR-10</small></div>
          <div><b>Built a demo</b><small>move the coverage, see what is answered or refused</small></div>
          <div><b>Extended it</b><small>blur, noise and occlusion: what happens to the selection score?</small></div>
        </div></div></div>
    </div>
    <div class="found"><span class="label">WHAT WE FOUND</span><p>${found} <span id="b0-more"></span> <a href="#results">See the results →</a></p></div>`;
  fetch("data/study.json").then(r => r.ok ? r.json() : Promise.reject()).then(S => {          // second sentence: repeated runs and the 300-epoch run
    const n = S.pairs.length, worse = S.pairs.filter(q => q.ci[1] < 0).length;
    if (worse === n) el.querySelector("#b0-more").innerHTML = `We repeated it ${n} times, including once trained for the paper’s 300 epochs, and the learned selector lost every time.`;
  }, () => {});
});
