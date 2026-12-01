/* B3: Risk–coverage curves and the comparison table.  OWNER: Reina (Context / Historian)
 * STATUS: stub. Replace the body with your panel. Read the ctx documentation at the top of docs/app.js.
 * TODO:
 *  - Risk–coverage curves on the test set: confidence baseline (ctx.C.sr) + each SelectiveNet (ctx.C.sn), with the current coverage as a vertical line.
 *  - Comparison table at matched coverage, one row per trained SelectiveNet: SR risk, SelectiveNet risk, relative improvement, 95% interval (Core.bootstrapDiff), and 'confidence on SelectiveNet's own predictor' (uses data.selectivenet[k].test_sr / val_sr).
 *  - Use ctx.Core.rcCurve, ctx.Core.selective, ctx.Core.calibrate. Numbers must match selectivenet/evaluate.py.
 */
Panels.register("b3", function (el, ctx) {
  el.innerHTML = `
    <div class="label">04 · IS IT BETTER?</div>
    <h2>Risk–coverage curves and the comparison table</h2>
    <div class="todo">Coming soon · owner: Reina<ul><li>Risk–coverage curves on the test set: confidence baseline (ctx.C.sr) + each SelectiveNet (ctx.C.sn), with the current coverage as a vertical line.</li><li>Comparison table at matched coverage, one row per trained SelectiveNet: SR risk, SelectiveNet risk, relative improvement, 95% interval (Core.bootstrapDiff), and 'confidence on SelectiveNet's own predictor' (uses data.selectivenet[k].test_sr / val_sr).</li><li>Use ctx.Core.rcCurve, ctx.Core.selective, ctx.Core.calibrate. Numbers must match selectivenet/evaluate.py.</li></ul></div>`;
});
