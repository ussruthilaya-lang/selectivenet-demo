/* B5: Corruption extension (noise, blur, occlusion).  OWNER: Divya
 * STATUS: stub. Replace the body with your panel. Read the ctx documentation at the top of docs/app.js.
 * TODO:
 *  - Load data/shift.json (written by selectivenet/shift.py via export; format is yours, document it here).
 *  - Slider for corruption kind + severity: show coverage and risk of both methods with thresholds fixed from CLEAN data, plus a strip of one image across severities with each method's decision.
 */
Panels.register("b5", function (el, ctx) {
  el.innerHTML = `
    <div class="label">05 · WHEN THE IMAGE GETS WORSE</div>
    <h2>Corruption extension (noise, blur, occlusion)</h2>
    <div class="todo">Coming soon · owner: Divya<ul><li>Load data/shift.json (written by selectivenet/shift.py via export; format is yours, document it here).</li><li>Slider for corruption kind + severity: show coverage and risk of both methods with thresholds fixed from CLEAN data, plus a strip of one image across severities with each method's decision.</li></ul></div>`;
});
