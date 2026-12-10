# Why SelectiveNet did not beat confidence in our runs (talking notes)

## One-line answer
We know **where** the loss is (the selection head g, not the classifier f). We do **not** know **why** g is weaker. Saying "we don't know yet, and here is how we would find out" is the honest answer.

## What we know (each backed by a run in `results/`)
- f is fine: SelectiveNet's classifier error is close to the baseline's.
- Ranking the same model by its own confidence instead of g removes the gap (2.46 -> 1.33% wrong at 80% coverage).
- g ranks test mistakes worse than the model's own confidence: AUROC 0.85-0.89 vs 0.92-0.93 (`results/diagnose/`).
- Not training length: gap stays at 300 epochs (+1.07 pts at 90%).
- Not a seed accident: all six comparisons at 90% point the same way.
- Not the auxiliary loss: removing it hurts f, barely changes g (alpha sweep).
- Not "g has too few training mistakes to learn from": the gap did not grow as training mistakes became rarer; at 300 epochs there are none and g was still the best of the SelectiveNets.
- Training for one target coverage did not pay off (model trained for c was not best at c).

## What we only suspect (NOT tested, do not present as results)
1. **The paper's setup differs from ours** (VGG-16, longer schedule, tuning). A 6-conv network may not give g enough to work with.
2. **g gets a weak training signal.** Its loss only reweights the classification loss and pushes coverage toward c; it is never told directly which images are the mistakes. Confidence comes for free from f's own training.
3. **g's scores may be bunched near 0 or 1**, giving poor ranking among the images it keeps. Quick check: histogram of g on test images.

## Later work that could answer "why" (cheapest first)
1. **Look at g's score distribution** (train vs test, correct vs wrong). Uses saved models, no training. Tests suspicion 3.
2. **Post-hoc g:** freeze a trained f and train a small head to predict f's mistakes on held-out data. If this matches confidence, the problem is joint training; if not, it is the information available to g.
3. **Paper's architecture (VGG-16) and schedule**, one coverage, a few seeds. Tests suspicion 1.
4. **Sweep lambda** (we only used 32) and the coverage target.
5. **More seeds** per setting so the intervals include training variation (ours cover test images only).
6. Read what Feng et al. (ICLR 2023) say about why learned selection can lose to confidence, and compare with our result before claiming anything.

## If asked "so did SelectiveNet fail?"
In our setup it did not beat thresholding confidence at matched coverage, and every interval at 80% and 90% excludes zero. We did not reproduce the paper's exact setup, so this is not a claim that the method is broken in general. g did separate blurred and misty images better than confidence (37 of 48 comparisons, replicated), so it carries some signal.

## Check 1 done (2026-12-09, exploratory, no training): g is almost always near 1
Computed from the saved scores of Reina's c=0.7, 0.8, 0.9 models (test images):
- 44% / 53% / 63% of test images have g > 0.99, and the median g is 0.975-0.998. Among the images g answers, the median is 0.998 and the 90th percentile is 1.000.
- Inside the answered set, which is where the answer/refuse choice matters, g ranks mistakes at AUROC 0.82-0.84 against 0.92-0.94 for the confidence of the same model. Over all images the gap is smaller (0.87-0.90 against 0.93).
- This fits suspicion 3 above (g bunched near 1, so little resolution among the images it keeps). It does not prove it: it shows the pattern, not the cause.
