# When Should a Vision Model Say "I Don't Know"?
## Selective prediction with SelectiveNet: does the idea help here, and why not?

CS7150 Team 11 · Sruthilaya, Reina, Divya

> Draft in Markdown so Reina's paper-style sections can be merged in. Every number below is produced by `tools/make_final_report.py` from `results/`; rerun it after any new result. The peer-review packet (`report/review_report.md`) is frozen and unchanged.

## Summary

A classifier that can say "I don't know" answers only the images it is sure about, so its mistakes among the answered images drop. SelectiveNet (Geifman & El-Yaniv, ICML 2019) trains a separate selection head, *g*, to decide which images to answer. We compared it with the simplest alternative, the classifier's own confidence (Softmax Response, SR), on CIFAR-10 at the same share of images answered. **In every comparison SelectiveNet was worse than the confidence score: 9 comparisons, see the table for intervals.** We then tested the likely reasons (training length, the helper head, seed, training on corrupted images) and looked inside the selector. None of them closes the gap. We report this as a result, and we did not tune until SelectiveNet won.

## 1 Why this paper, and what it is supposed to give

A model that is right 92% of the time is wrong on 8 of every 100 images. If it may decline the hardest images, the answers it does give can be much more reliable. The paper's claim is that this is better done by *training* a selector together with the classifier than by thresholding the classifier's confidence afterwards. That claim is the reason it was published, so it is the natural thing to test. We ask three questions: does it hold in our setting, does it hold for images that get worse (blur, noise, occlusion), and if it does not, where does it break?

## 2 Two scores for the same image

- **Confidence (SR).** The classifier outputs a probability for each of the 10 classes. Its confidence is the largest one. Answer if it is at least a threshold.
- **The g head.** SelectiveNet shares one network body between three outputs: *f* (the class), *g* (a score between 0 and 1: answer or not) and *h* (an auxiliary classifier that helps the body learn). *g* is trained so that the network answers a chosen share *c* of training images and is as right as it can on those.

Both scores rank images from "answer" to "decline". We compare them at the same coverage: the threshold is set on 5,000 clean validation images and applied unchanged to the 10,000 test images, so the test labels never choose a threshold.

## 3 Result: SelectiveNet makes more mistakes among the images it answers

Selective risk = share of answered images that are wrong. Lower is better. Difference = SelectiveNet minus confidence, in percentage points; the interval is a 95% bootstrap over test images.

| Run | Coverage | Confidence (SR) | SelectiveNet | Difference [95% CI] |
|---|---|---|---|---|
| Reina's runs, 40 epochs (the paper's Table 2) | 0.7 | 0.63% | 0.83% | +0.20 [-0.04, +0.46] |
| Reina's runs, 40 epochs (the paper's Table 2) | 0.8 | 1.36% | 2.46% | +1.10 [+0.74, +1.44] |
| Sruthilaya's first run, 40 epochs | 0.7 | 0.60% | 1.20% | +0.60 [+0.33, +0.87] |
| Reina's runs, 40 epochs (the paper's Table 2) | 0.9 | 3.29% | 4.21% | +0.92 [+0.51, +1.36] |
| First run, 40 epochs | 0.9 | 3.59% | 4.07% | +0.48 [+0.06, +0.92] |
| Second run, 40 epochs | 0.9 | 3.39% | 4.14% | +0.75 [+0.33, +1.22] |
| Third run, 40 epochs | 0.9 | 3.30% | 4.37% | +1.07 [+0.63, +1.47] |
| Teammates' runs, 40 epochs | 0.9 | 3.29% | 4.41% | +1.12 [+0.70, +1.54] |
| Paper-length run, 300 epochs | 0.9 | 2.29% | 3.36% | +1.07 [+0.67, +1.44] |

The classifier itself is not the problem. At full coverage the two models make similar errors: first run: 7.96% baseline vs 7.41% SelectiveNet; second run: 7.86% baseline vs 7.51% SelectiveNet; third run: 7.34% baseline vs 7.80% SelectiveNet; teammates' runs: 7.75% baseline vs 7.33% SelectiveNet; paper-length run: 6.36% baseline vs 6.67% SelectiveNet. The difference appears only when each score picks which images to answer.

## 4 Why does the gap persist?

We tested one explanation at a time.

1. **Not enough training.** At 300 epochs, the paper's length, the gap is still +1.07 points [+0.67, +1.44].
2. **The helper head.** Removing it (α = 1) moves SelectiveNet's risk from 4.37% to 4.39% at 90% coverage. It does not explain the gap.
3. **Weight of the helper loss (Reina's experiment, 80% coverage).** Risk among answered images, using g or using the model's own confidence:

| Helper weight α | Full-coverage error | Risk using g | Risk using confidence | g ranks mistakes (AUROC) |
|---|---|---|---|---|
| 1.0 | 9.21% | 2.75% | 1.66% | 0.887 |
| 0.75 | 8.10% | 2.56% | 1.30% | 0.891 |
| 0.5 | 7.60% | 2.46% | 1.33% | 0.886 |
| 0.25 | 7.67% | 2.47% | 1.21% | 0.884 |

Confidence beats g at every α. The helper does help the classifier (error rises when it is removed), but not the selector. One seed, so small differences among 0.25, 0.5 and 0.75 are noise.

4. **Is g starved of mistakes to learn from?** We scored every saved model on its own training images and on the test images. AUROC measures how well a score ranks wrong answers below right ones (1.0 perfect, 0.5 chance). "n/a" means the model made no mistakes on those images, so there was nothing to rank.

| Model | Training error | g, train | g, test | Confidence, test | Gap (confidence − g) |
|---|---|---|---|---|---|
| selectivenet_c0.8 | 0.88% | 0.965 | 0.886 | 0.929 | 0.043 |
| selectivenet_c0.9_corr_s1 | 3.06% | 0.887 | 0.845 | 0.922 | 0.077 |
| selectivenet_c0.9_ep300_s1 | 0.00% | n/a | 0.886 | 0.931 | 0.044 |
| selectivenet_c0.9_noaux_s1 | 2.16% | 0.970 | 0.878 | 0.928 | 0.050 |
| selectivenet_c0.9_s1 | 0.66% | 0.955 | 0.863 | 0.925 | 0.062 |

If starvation were the cause, a model with no training mistakes would have the largest gap. The largest gap is selectivenet_c0.9_corr_s1 (training error 3.06%); the smallest is selectivenet_c0.8 (training error 0.88%). The model with no training mistakes (selectivenet_c0.9_ep300_s1) has a gap of 0.044, against 0.043 to 0.077 across all models. g is a second model learning to predict where the classifier errs, a quantity the classifier's own confidence already reads off directly.

We also checked for ties at g close to 1 (ranking by the raw logit gives the same AUROC) and for errors concentrated on cat/dog confusions (they are not: g is worse than confidence on both groups). The loss, the g head and the training recipe match the paper's description.

## 5 Extension: images that get worse

We blurred, added noise to, occluded, or fogged ("mist", never seen in training) the test images, keeping the thresholds fixed from clean validation images. Coverage then shows how much a model still answers, and risk how often it is wrong when it does. Models trained on clean images vs on corrupted images (noise, blur, occlusion; mist held out), at 90% clean coverage.

| Training | Damage | Confidence: answered / wrong | SelectiveNet: answered / wrong |
|---|---|---|---|
| clean-trained | noise | 55% / 61.33% | 80% / 66.03% |
| clean-trained | blur | 34% / 52.83% | 23% / 48.32% |
| clean-trained | occlusion | 62% / 24.73% | 61% / 26.21% |
| clean-trained | mist | 26% / 49.61% | 13% / 42.65% |
| corrupted-trained | noise | 76% / 6.99% | 62% / 7.13% |
| corrupted-trained | blur | 74% / 7.41% | 61% / 7.49% |
| corrupted-trained | occlusion | 74% / 7.98% | 63% / 8.57% |
| corrupted-trained | mist | 71% / 9.50% | 61% / 9.52% |

On clean-trained models neither score is a safe guard under damage: both answer many damaged images and are wrong on a large share of them. Training on corrupted images fixes most of that, for both scores. Which score answers more is not stable: for noise at level 0.2, the first run had SelectiveNet answering 98% against confidence 58%, and the second run had 94% against 19%. We make no claim about an ordering.

A rule that combines both scores (answer if SelectiveNet declines but the baseline is confident and agrees on the class) beat confidence alone in 26 of 80 conditions and SelectiveNet alone in 72 of 80. That is not consistent enough to claim.

## 5b What g is good for: noticing damaged images (exploratory)

*We found this while looking at the data; it was not planned in `STUDY_PROTOCOL.md`, so treat it as a lead, not a confirmed result.*

g does not predict mistakes better than confidence (Section 4). A different question is whether it can tell an image from its damaged copy. For each SelectiveNet we compared each clean test image with the same image blurred, noised, occluded or misted, scoring with g and with the same model's confidence. AUROC is the chance that the clean image scores higher (1.0 perfect). "Flagged" is the share of damaged images caught when the threshold is set to flag only 5% of clean ones. Strongest damage level.

| Model | Damage | AUROC g | AUROC confidence | Flagged by g | Flagged by confidence |
|---|---|---|---|---|---|
| selectivenet_c0.9_corr_s1 | blur | 0.886 | 0.817 | 54% | 28% |
| selectivenet_c0.9_corr_s1 | mist | 0.915 | 0.867 | 57% | 38% |
| selectivenet_c0.9_corr_s1 | noise | 0.876 | 0.799 | 53% | 26% |
| selectivenet_c0.9_corr_s2 | blur | 0.885 | 0.811 | 53% | 28% |
| selectivenet_c0.9_corr_s2 | mist | 0.913 | 0.859 | 58% | 37% |
| selectivenet_c0.9_corr_s2 | noise | 0.870 | 0.797 | 52% | 27% |
| selectivenet_c0.9_ep300_s1 | blur | 0.976 | 0.964 | 90% | 73% |
| selectivenet_c0.9_ep300_s1 | mist | 0.993 | 0.968 | 99% | 77% |
| selectivenet_c0.9_ep300_s1 | noise | 0.716 | 0.689 | 0% | 1% |
| selectivenet_c0.9_noaux_s1 | blur | 0.980 | 0.963 | 98% | 70% |
| selectivenet_c0.9_noaux_s1 | mist | 0.984 | 0.975 | 100% | 91% |
| selectivenet_c0.9_noaux_s1 | noise | 0.866 | 0.842 | 8% | 14% |
| selectivenet_c0.9_s1 | blur | 0.968 | 0.933 | 82% | 43% |
| selectivenet_c0.9_s1 | mist | 0.986 | 0.950 | 99% | 55% |
| selectivenet_c0.9_s1 | noise | 0.873 | 0.910 | 6% | 30% |
| selectivenet_c0.9_s2 | blur | 0.981 | 0.946 | 97% | 53% |
| selectivenet_c0.9_s2 | mist | 0.979 | 0.958 | 97% | 68% |
| selectivenet_c0.9_s2 | noise | 0.797 | 0.903 | 0% | 32% |

Over 48 comparisons (6 models x 4 damage types x 2 levels), g was better in 37 (95% interval of the AUROC difference above zero), confidence in 9, and 2 were unclear. Replication (pre-registered): on a second seed, g is better than confidence for blur and mist in 4 of 4 comparisons; this replicates. Confidence won only for noise and occlusion on models trained on clean images. g won for blur and mist on every model, including mist, which no model saw in training, and for every damage type on the corruption-trained model. Caveats: the intervals resample test images only, so they do not include training variation, and each setting has one trained model. A possible reason is that g reads the shared features, while confidence reads only the class output; we have not tested that.

## 5c Using g before training a classifier (exploratory)

SelectiveNet's loss already weights each training image by g, so g can be read as "how willing is the model to commit to this training image". That suggests using it to find hard or wrongly labelled images before training a plain classifier.

**What g refuses.** In the selectivenet_c0.8 model, 0.88% of training images are misclassified overall, but 32% of the 100 lowest-g images and 27% of the 500 lowest are. Of the 100 lowest, 54 are cats and 25 are dogs. The figure below shows the 40 lowest: mostly cats and dogs in unusual poses, crops or lighting, a few that are hard to name even for a person. We did not find an obvious pattern of wrong labels. The overlap with the lowest-confidence images is only 15% at the bottom 100 and 79% at the bottom 4,500, so g and confidence do not pick the same hardest images.

![The 40 training images with the lowest g](figures/lowest_g.png)

**Can g find wrong labels? (pre-registered, `STUDY_PROTOCOL.md`)** We flipped 10% of the training labels at random and trained a baseline and a SelectiveNet on them. AUROC is the chance that a correctly labelled image looks more trustworthy than a flipped one (1.0 perfect, 0.5 chance).

| Signal for "this label is wrong" | AUROC | Dropped images that were really flipped |
|---|---|---|
| g (SelectiveNet) | 0.840 | 46% |
| Baseline's loss on the given label | 0.972 | 84% |
| SelectiveNet's loss on the given label | 0.977 | n/a |
| Random | 0.500 | 10% |

g minus the baseline's loss: -0.133 AUROC [95% CI -0.139, -0.127]. g is NOT better than the baseline loss by our criterion.

Retraining a baseline after dropping the 10% most suspect images (test error; 95% interval of the paired difference, g filter minus the row):

| Training set | Test error | g filter minus this row |
|---|---|---|
| noisy, nothing dropped | 11.08% | -0.26 [-0.88, +0.34] |
| drop 10% by g | 10.82% |  |
| drop 10% by baseline loss | 9.15% | +1.67 [+1.09, +2.23] |
| drop 10% at random | 11.71% | -0.89 [-1.53, -0.26] |
| clean labels (reference) | 7.86% |  |

The g filter is NOT useful by our criterion (it must beat both the loss filter and the random drop, with intervals excluding zero). It did beat a random drop, but it did not beat dropping nothing. The loss filter is the one that helps. A caution on reading this: the loss is computed from the given label, so it can see that the label disagrees with the image, while g sees only the image. The two signals do not know the same things, and we did not test any other noise rate, filter size or training length.

## 6 What we claim, and what we do not

**We claim:** on CIFAR-10 with our backbone, SelectiveNet's learned selector ranks mistakes worse than the classifier's own confidence. This held across seeds, training lengths, helper-loss weights and corruption training, and we found where it does not come from (the classifier, float ties, the helper head; the training-mistakes check is in Section 4).

**Two further findings, labeled exploratory in Section 5:** g tells damaged images from undamaged ones better than confidence for blur and mist (replicated on a second seed, as pre-registered), and it does not find wrongly labelled training images better than the loss does.

**We do not claim:** that SelectiveNet is bad in general. One dataset, one backbone, our own implementation, 40 and 300 epochs, one or two seeds per setting. We could not test whether the paper's baseline was weaker than ours. Settings where the classifier still makes many training mistakes (harder data, smaller training sets, noisy labels) are untested and are where the idea may help.

## 7 What the reviewers asked, and where it is answered

- *What is the confidence score?* Section 2 and the demo's first tab.
- *What is the g head?* Section 2 and the demo's architecture tab.
- *Why so many tables?* Section 3 is one table; other numbers are in sentences.
- *Why this paper and what does it achieve?* Section 1.

## 8 Who did what

Sruthilaya: pipeline, training, demo, extension, cluster study. Reina: evaluation tables and plots, the helper-weight experiment, results write-up. Divya: model-internals panels, calibration and coverage checks, method write-up. *(Confirm before submitting.)*

## Reproducing

`hpc/` holds the cluster jobs (`submit_study.sh`, `submit_long.sh`, `alpha_sweep.sbatch`, `diagnose.sbatch`); `STUDY_PROTOCOL.md` was written before the runs; `python -m selectivenet.study_analysis` and `python tools/make_final_report.py` regenerate the tables.

## Reference

Geifman, Y. and El-Yaniv, R. (2019). SelectiveNet: A deep neural network with an integrated reject option. ICML, PMLR 97.
