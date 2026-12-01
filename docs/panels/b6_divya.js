/* B6D: Features vs selector, one model per coverage, can you trust the scores.  OWNER: Divya
 * STATUS: stub. Replace the body with your panel. Read the ctx documentation at the top of docs/app.js.
 * TODO:
 *  - C4: is the gain from the abstain head or better features? Use data.selectivenet[k].test_sr / val_sr (confidence rejection on SelectiveNet's own predictor).
 *  - C5: one model per coverage - trained-vs-calibrated matrix (mirror evaluate.trained_vs_calibrated_matrix); baseline gives every coverage from one model.
 *  - C7: scores only rank images, they are not probabilities; does the lambda-penalty really reach the target coverage (calibration table)?
 *  - Verdicts only after real results.
 */
Panels.register("b6d", function (el, ctx) {
  el.innerHTML = `
    <div class="label">06b · CRITIC: DIVYA</div>
    <h3>Features vs selector, one model per coverage, can you trust the scores</h3>
    <div class="todo">Coming soon · owner: Divya<ul><li>C4: is the gain from the abstain head or better features? Use data.selectivenet[k].test_sr / val_sr (confidence rejection on SelectiveNet's own predictor).</li><li>C5: one model per coverage - trained-vs-calibrated matrix (mirror evaluate.trained_vs_calibrated_matrix); baseline gives every coverage from one model.</li><li>C7: scores only rank images, they are not probabilities; does the lambda-penalty really reach the target coverage (calibration table)?</li><li>Verdicts only after real results.</li></ul></div>`;
});
