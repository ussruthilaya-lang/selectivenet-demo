/* Core selective-prediction maths (mirrors selectivenet/metrics.py). Works in the browser and in Node. */
(function (root) {
  "use strict";

  /** numpy.quantile(arr, q) with linear interpolation. */
  function quantile(arr, q) {
    const s = Float64Array.from(arr).sort();
    const pos = (s.length - 1) * q, lo = Math.floor(pos), hi = Math.ceil(pos);
    return s[lo] + (s[hi] - s[lo]) * (pos - lo);
  }

  /** Threshold so a fraction c of val scores satisfies score >= tau. */
  function calibrate(valScores, c) { return quantile(valScores, 1 - c); }

  /** Apply g(x)=1[score>=tau]. err: Uint8Array/array of 0/1. */
  function selective(scores, err, tau) {
    let acc = 0, bad = 0;
    const accept = new Uint8Array(scores.length);
    for (let i = 0; i < scores.length; i++) {
      if (scores[i] >= tau) { accept[i] = 1; acc++; bad += err[i]; }
    }
    return { coverage: acc / scores.length, risk: acc ? bad / acc : NaN, accept, nAccepted: acc, nSlipped: bad };
  }

  /** Risk-coverage curve, most confident first. Returns {cov, risk} arrays. */
  function rcCurve(scores, err) {
    const n = scores.length, order = Array.from({ length: n }, (_, i) => i);
    order.sort((a, b) => scores[b] - scores[a] || a - b);
    const cov = new Float64Array(n), risk = new Float64Array(n);
    let cum = 0;
    for (let k = 0; k < n; k++) { cum += err[order[k]]; cov[k] = (k + 1) / n; risk[k] = cum / (k + 1); }
    return { cov, risk };
  }

  function aurc(scores, err) {
    const { risk } = rcCurve(scores, err);
    let s = 0; for (const r of risk) s += r; return s / risk.length;
  }

  /** Risk at coverage c read off the RC curve (no calibration), for cost curves. */
  function riskAt(curve, c) {
    const k = Math.max(0, Math.min(curve.cov.length - 1, Math.round(c * curve.cov.length) - 1));
    return curve.risk[k];
  }

  /** Seeded RNG (mulberry32) so CIs are reproducible. */
  function rng(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0; let t = a;
      t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** 95% bootstrap interval for risk(a)-risk(b), thresholds fixed (mirrors bootstrap_risk_diff). */
  function bootstrapDiff(errA, accA, errB, accB, nBoot, seed) {
    const n = errA.length, r = rng(seed || 0), diffs = [];
    for (let b = 0; b < (nBoot || 400); b++) {
      let na = 0, ea = 0, nb = 0, eb = 0;
      for (let k = 0; k < n; k++) {
        const i = Math.floor(r() * n);
        if (accA[i]) { na++; ea += errA[i]; }
        if (accB[i]) { nb++; eb += errB[i]; }
      }
      if (na && nb) diffs.push(ea / na - eb / nb);
    }
    diffs.sort((x, y) => x - y);
    return [diffs[Math.floor(0.025 * (diffs.length - 1))], diffs[Math.ceil(0.975 * (diffs.length - 1))]];
  }

  /**
   * The toy "tug of war" from the explainer: fixed per-image losses, free selection logits z, g = sigmoid(z).
   * Loss = r_hat + lam * max(0, c - phi_hat)^2, minimised by gradient descent on z.
   */
  function tugState(losses, z, c, lam) {
    const m = losses.length, g = z.map(v => 1 / (1 + Math.exp(-v)));
    const G = g.reduce((a, b) => a + b, 0), phi = G / m;
    let num = 0; for (let i = 0; i < m; i++) num += losses[i] * g[i];
    const r = num / G, short = Math.max(0, c - phi);
    const lstar = r + 2 * lam * phi * short;          // effective threshold l*: below it -> pushed to accept
    return { g, phi, r, lstar, loss: r + lam * short * short };
  }
  function tugStep(losses, z, c, lam, lr) {
    const m = losses.length, s = tugState(losses, z, c, lam);
    const grad = z.map((_, k) => {
      const dg = ((losses[k] - s.r) / s.phi - 2 * lam * Math.max(0, c - s.phi)) / m;   // dL/dg_k (derivation, Step 3)
      return dg * s.g[k] * (1 - s.g[k]);                                              // chain rule through sigmoid
    });
    return z.map((v, k) => v - lr * grad[k]);
  }

  const api = { quantile, calibrate, selective, rcCurve, aurc, riskAt, rng, bootstrapDiff, tugState, tugStep };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Core = api;
})(typeof window !== "undefined" ? window : globalThis);
