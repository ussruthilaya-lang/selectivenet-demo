/* B7: Watch the selection head learn, live.  OWNER: Divya (Paper internals)
 * STATUS: stub. Replace the body with your panel. Read the ctx documentation at the top of docs/app.js.
 * TODO:
 *  - The tug-of-war from explainer.ipynb cell 20, running in the browser. Maths is ready in docs/core.js: Core.tugState(losses, z, c, lam) and Core.tugStep(losses, z, c, lam, lr) (verified against finite differences).
 *  - Sliders: target coverage c and lambda. Show each image's selection value g moving toward accept (low loss) or reject (high loss), the effective threshold l*, and coverage settling just below c.
 *  - Plain-words caption under the chart for each thing the reader should notice (explainer.ipynb cells 16 and 21).
 */
Panels.register("b7", function (el, ctx) {
  el.innerHTML = `
    <div class="label">03 · HOW IT LEARNS</div>
    <h3>Watch the selection head learn, live</h3>
    <div class="todo">Coming soon · owner: Divya (Paper internals)<ul><li>The tug-of-war from explainer.ipynb cell 20, running in the browser. Maths is ready in docs/core.js: Core.tugState(losses, z, c, lam) and Core.tugStep(losses, z, c, lam, lr) (verified against finite differences).</li><li>Sliders: target coverage c and lambda. Show each image's selection value g moving toward accept (low loss) or reject (high loss), the effective threshold l*, and coverage settling just below c.</li><li>Plain-words caption under the chart for each thing the reader should notice (explainer.ipynb cells 16 and 21).</li></ul></div>`;
});
