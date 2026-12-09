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
