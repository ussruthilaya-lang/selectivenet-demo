/* B4: Where the model fails and how to tell.  OWNER: Sruthilaya (Demoer)
 * STATUS: stub. Replace the body with your panel. Read the ctx documentation at the top of docs/app.js.
 * TODO:
 *  - Per-class view at the current coverage (ctx.derive(ctx.state.coverage)): for each class, % refused by each method and % of answered images that are wrong.
 *  - Top confused class pairs among answered mistakes (cat/dog, car/truck...), using data.y and data.*.test_pred.
 *  - A short 'how to spot it' reading guide: which signals (low g, low confidence, class pair) warn of a mistake.
 */
Panels.register("b4", function (el, ctx) {
  el.innerHTML = `
    <div class="label">05 · WHAT MESSES IT UP</div>
    <h2>Where the model fails and how to tell</h2>
    <div class="todo">Coming soon · owner: Sruthilaya<ul><li>Per-class view at the current coverage (ctx.derive(ctx.state.coverage)): for each class, % refused by each method and % of answered images that are wrong.</li><li>Top confused class pairs among answered mistakes (cat/dog, car/truck...), using data.y and data.*.test_pred.</li><li>A short 'how to spot it' reading guide: which signals (low g, low confidence, class pair) warn of a mistake.</li></ul></div>`;
});
