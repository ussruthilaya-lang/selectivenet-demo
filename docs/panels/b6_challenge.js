/* B6: Hard questions and our evidence.  OWNER: Reina (lead), all write
 * STATUS: stub. Replace the body with your panel. Read the ctx documentation at the top of docs/app.js.
 * TODO:
 *  - One collapsible card per question C1-C8 from PLAN.md: the skeptic's argument -> our evidence (live chart/number) -> an honest verdict.
 *  - C6 cost calculator: slider for 'cost of a wrong answer / cost of a hand-off'; plot expected cost vs coverage for both methods (Core.rcCurve, Core.riskAt) and mark the best coverage.
 *  - Do not write a verdict until the real results are in. 'Paper holds', 'paper does not hold' and 'cannot tell' are all valid.
 */
Panels.register("b6", function (el, ctx) {
  el.innerHTML = `
    <div class="label">06 · CHALLENGING THE PAPER</div>
    <h2>Hard questions and our evidence</h2>
    <div class="todo">Coming soon · owner: Reina (lead), all write<ul><li>One collapsible card per question C1-C8 from PLAN.md: the skeptic's argument -> our evidence (live chart/number) -> an honest verdict.</li><li>C6 cost calculator: slider for 'cost of a wrong answer / cost of a hand-off'; plot expected cost vs coverage for both methods (Core.rcCurve, Core.riskAt) and mark the best coverage.</li><li>Do not write a verdict until the real results are in. 'Paper holds', 'paper does not hold' and 'cannot tell' are all valid.</li></ul></div>`;
});
