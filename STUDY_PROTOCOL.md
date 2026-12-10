# Study protocol (written before the runs)

**Question.** When is SelectiveNet's idea useful, and does what it learns (features, selector) hold up when the images change?
We began with a reproduction in which the learned selector did not beat confidence thresholding (Softmax Response, SR) under our 40-epoch budget.
These runs ask why, one hypothesis at a time. We report the result whichever way it goes and do not tune SelectiveNet until it wins.

**Fixed for every run.** CIFAR-10, same 45k/5k/10k split, 40 epochs, lambda 32, target coverage 0.9. Thresholds are set on the CLEAN 5,000
validation images and never changed. Corrupted test images are identical for every model (seeded).
Corruptions: noise, blur, occlusion (seen by corruption-trained models) and mist (never seen in training).

**Runs** (seed 1 is the core set; seed 2 only if time allows; seed 42 results are the earlier runs and are not retrained):

| Tag | What it is |
|---|---|
| baseline_s1, selectivenet_c0.9_s1 | clean-trained pair, also the extra-seed check |
| baseline_corr_s1, selectivenet_c0.9_corr_s1 | the same pair trained on corrupted images (half the images, noise/blur/occlusion at random severity) |
| selectivenet_c0.9_noaux_s1 | helper head switched off (alpha = 1) |

**Hypotheses and what each outcome would mean** (decided now):

1. *Data.* Corruption training raises SelectiveNet's usefulness under corruption more than the baseline's. Measured by the gap
   (SR risk minus SN risk, fixed thresholds) on each corruption, averaged over non-zero severities. If the gap does not move in SelectiveNet's favour,
   the selector's weakness is not just missing corrupted training data. Mist tells us whether any gain carries to an unseen degradation.
2. *Features.* SR on SelectiveNet's own prediction head is at least as good as SR on the baseline (the feature benefit seen earlier). If it holds on seed 1
   as well, we keep the claim; if not, we drop it as seed noise. With the helper head off, we expect that benefit to shrink.
3. *Unnecessary abstention.* Share of refused images the model's own prediction had right, per method and corruption. The rescue rule
   (answer when SelectiveNet refuses but the baseline is confident and agrees on the class) is judged against SR and SN answering the same number of images
   (`risk_matched_SR`, `risk_matched_SN`). It counts as useful only if its risk is lower than both.

**Not claimed.** Nothing about real driving or medical data. One or two seeds cannot show small differences; we state the spread. No new method
(for example CLIP) is added in this round.

---

# Addendum: round 2 (written before these runs; the first round's results were already known)

Round 1 found that g ranks mistakes worse than confidence. Looking at that data showed one lead (g notices damaged images better than confidence) and suggested one new use (g as a filter for bad training labels). Round 2 tests both. Nothing is tuned; we report whichever way each goes.

**A. Does the damage-detection lead replicate?** (exploratory in round 1; seed 1 only)
New models: seed 2, clean-trained and corruption-trained, baseline and SelectiveNet (c = 0.9, 40 epochs).
Measure: `python -m selectivenet.damage_detection` (AUROC of g minus AUROC of the same model's confidence, 95% bootstrap over images).
Replicates if, for the seed-2 clean-trained SelectiveNet, g is better (interval above zero) for blur and mist at both levels (4 of 4).
If not, we remove Section 5b from the report and say it did not replicate.

**B. What do the lowest-g training images look like?** Descriptive only, no verdict. `python -m selectivenet.lowest_g`.

**C. Can g find wrong training labels?**
Setup: flip 10% of the 45,000 training labels to a different class, uniformly at random (noise seed fixed, flipped indices known).
Train one baseline and one SelectiveNet (c = 0.9, seed 1, 40 epochs) on the noisy labels.
Score every training image (no augmentation) with: g (low means suspect), the SelectiveNet's loss on its given label, and the baseline's loss on its given label (high means suspect).
- *C1 detection.* AUROC for finding the flipped labels. g is useful for this only if its AUROC exceeds the baseline loss's AUROC and the 95% bootstrap interval (over training images) of the difference is above zero.
- *C2 retraining.* Drop the 4,500 (10%) most suspect images by g, by baseline loss, and at random; train a new baseline on each remaining set (noisy labels kept). Compare test error.
  The g filter is useful only if its test error is lower than both the loss filter and the random drop, each with a paired 95% bootstrap interval over test images that excludes zero.
- We also report the unfiltered noisy-label baseline and the clean-label baseline (`baseline_s1`) for reference.
If g fails, we say so and do not try other noise rates, epochs or filter sizes.

**Not claimed.** Random label flips are easier to find than real label errors. One seed per setting.
