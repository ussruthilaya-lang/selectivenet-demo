/* B6S: Is the gain real, does it hold when images degrade, is our reproduction faithful.  OWNER: Sruthilaya
 * STATUS: stub. Replace the body with your panel. Read the ctx documentation at the top of docs/app.js.
 * TODO:
 *  - C3: noise vs real gain: bootstrap intervals (Core.bootstrapDiff); state the single-seed limitation.
 *  - C8: corruption evidence from P5 (Tier 2).
 *  - C9: differences from the paper (40 vs 300 epochs, smaller network, CIFAR-10 only) and what they could change.
 *  - Verdicts only after real results.
 */
Panels.register("b6s", function (el, ctx) {
  el.innerHTML = `
    <div class="label">06c · CRITIC: SRUTHILAYA</div>
    <h3>Is the gain real, does it hold when images degrade, is our reproduction faithful</h3>
    <div class="todo">Coming soon · owner: Sruthilaya<ul><li>C3: noise vs real gain: bootstrap intervals (Core.bootstrapDiff); state the single-seed limitation.</li><li>C8: corruption evidence from P5 (Tier 2).</li><li>C9: differences from the paper (40 vs 300 epochs, smaller network, CIFAR-10 only) and what they could change.</li><li>Verdicts only after real results.</li></ul></div>`;
});
