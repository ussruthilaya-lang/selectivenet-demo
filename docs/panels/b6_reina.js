/* B6R: Why abstain, why this paper, and what refusing costs.  OWNER: Reina
 * STATUS: stub. Replace the body with your panel. Read the ctx documentation at the top of docs/app.js.
 * TODO:
 *  - C1: 'More training fixes errors, why say no at all?' skeptic -> evidence (remaining error, ambiguous images) -> verdict.
 *  - C2: 'Just treat low confidence as no.' Confidence rejection IS the baseline; link to P3 head-to-head -> verdict.
 *  - C6 cost calculator: slider for cost of a wrong answer vs cost of a hand-off; expected cost vs coverage for both methods (Core.rcCurve, Core.riskAt); mark the best coverage.
 *  - Verdicts only after real results. 'Paper holds / does not hold / cannot tell' are all valid.
 */
Panels.register("b6r", function (el, ctx) {
  el.innerHTML = `
    <div class="label">06a · CRITIC: REINA</div>
    <h3>Why abstain, why this paper, and what refusing costs</h3>
    <div class="todo">Coming soon · owner: Reina<ul><li>C1: 'More training fixes errors, why say no at all?' skeptic -> evidence (remaining error, ambiguous images) -> verdict.</li><li>C2: 'Just treat low confidence as no.' Confidence rejection IS the baseline; link to P3 head-to-head -> verdict.</li><li>C6 cost calculator: slider for cost of a wrong answer vs cost of a hand-off; expected cost vs coverage for both methods (Core.rcCurve, Core.riskAt); mark the best coverage.</li><li>Verdicts only after real results. 'Paper holds / does not hold / cannot tell' are all valid.</li></ul></div>`;
});
