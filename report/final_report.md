# When Should a Vision Model Say "I Don't Know"?
## Selective prediction with SelectiveNet: does the idea help here, and why not?

CS7150 Team 11 · Sruthilaya, Reina, Divya

> Draft in Markdown so Reina's paper-style sections can be merged in. Every number below is produced by `tools/make_final_report.py` from `results/`; rerun it after any new result. The peer-review packet (`report/review_report.md`) is frozen and unchanged.

## Summary

A classifier that can say "I don't know" answers only the images it is sure about, so its mistakes among the answered images drop. SelectiveNet (Geifman & El-Yaniv, ICML 2019) trains a separate selection head, *g*, to decide which images to answer. We compared it with the simplest alternative, the classifier's own confidence (Softmax Response, SR), on CIFAR-10 at the same share of images answered. **In every comparison SelectiveNet was worse than the confidence score: 6 comparisons, all with 95% intervals that exclude zero.** We then tested the likely reasons (training length, the helper head, seed, training on corrupted images) and looked inside the selector. None of them closes the gap. We report this as a result, and we did not tune until SelectiveNet won.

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
| First run, 40 epochs | 0.7 | 0.60% | 1.20% | +0.60 [+0.33, +0.87] |
| First run, 40 epochs | 0.8 | 1.44% | 2.46% | +1.02 [+0.64, +1.35] |
| First run, 40 epochs | 0.9 | 3.59% | 4.07% | +0.48 [+0.06, +0.92] |
| Second run, 40 epochs | 0.9 | 3.39% | 4.14% | +0.75 [+0.33, +1.22] |
| Teammates' runs, 40 epochs | 0.9 | 3.29% | 4.41% | +1.12 [+0.70, +1.54] |
| Paper-length run, 300 epochs | 0.9 | 2.29% | 3.36% | +1.07 [+0.67, +1.44] |

The classifier itself is not the problem. At full coverage the two models make similar errors: first run: 7.96% baseline vs 7.41% SelectiveNet; second run: 7.86% baseline vs 7.51% SelectiveNet; teammates' runs: 7.75% baseline vs 7.33% SelectiveNet; paper-length run: 6.36% baseline vs 6.67% SelectiveNet. The difference appears only when each score picks which images to answer.

## 4 Why does the gap persist?

We tested one explanation at a time.

1. **Not enough training.** At 300 epochs, the paper's length, the gap is still +1.07 points [+0.67, +1.44].
2. **The helper head.** Removing it (α = 1) moves SelectiveNet's risk from 4.14% to 4.39% at 90% coverage. It does not explain the gap.
3. **Weight of the helper loss (Reina's experiment, 80% coverage).** Risk among answered images, using g or using the model's own confidence:

| Helper weight α | Full-coverage error | Risk using g | Risk using confidence | g ranks mistakes (AUROC) |
|---|---|---|---|---|
| 1.0 | 9.17% | 2.80% | 1.88% | 0.891 |
| 0.75 | 8.12% | 2.23% | 1.49% | 0.892 |
| 0.5 | 7.60% | 2.46% | 1.33% | 0.886 |
| 0.25 | 7.72% | 2.37% | 1.37% | 0.883 |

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
| clean-trained | noise | 73% / 65.01% | 70% / 65.02% |
| clean-trained | blur | 33% / 50.61% | 23% / 51.66% |
| clean-trained | occlusion | 61% / 23.15% | 61% / 26.27% |
| clean-trained | mist | 25% / 50.82% | 11% / 35.49% |
| corrupted-trained | noise | 76% / 6.74% | 63% / 7.24% |
| corrupted-trained | blur | 74% / 7.30% | 61% / 7.32% |
| corrupted-trained | occlusion | 74% / 7.80% | 64% / 8.99% |
| corrupted-trained | mist | 71% / 8.89% | 61% / 9.76% |

On clean-trained models neither score is a safe guard under damage: both answer many damaged images and are wrong on a large share of them. Training on corrupted images fixes most of that, for both scores. Which score answers more is not stable: for noise at level 0.2, the first run had SelectiveNet answering 98% against confidence 58%, and the second run had 62% against 88%. We make no claim about an ordering.

A rule that combines both scores (answer if SelectiveNet declines but the baseline is confident and agrees on the class) beat confidence alone in 10 of 40 conditions and SelectiveNet alone in 36 of 40. That is not consistent enough to claim.

## 5b What g is good for: noticing damaged images (exploratory)

*We found this while looking at the data; it was not planned in `STUDY_PROTOCOL.md`, so treat it as a lead, not a confirmed result.*

g does not predict mistakes better than confidence (Section 4). A different question is whether it can tell an image from its damaged copy. For each SelectiveNet we compared each clean test image with the same image blurred, noised, occluded or misted, scoring with g and with the same model's confidence. AUROC is the chance that the clean image scores higher (1.0 perfect). "Flagged" is the share of damaged images caught when the threshold is set to flag only 5% of clean ones. Strongest damage level.

| Model | Damage | AUROC g | AUROC confidence | Flagged by g | Flagged by confidence |
|---|---|---|---|---|---|
| selectivenet_c0.9_corr_s1 | blur | 0.886 | 0.817 | 54% | 28% |
| selectivenet_c0.9_corr_s1 | mist | 0.915 | 0.867 | 57% | 38% |
| selectivenet_c0.9_corr_s1 | noise | 0.876 | 0.799 | 53% | 26% |
| selectivenet_c0.9_ep300_s1 | blur | 0.976 | 0.964 | 90% | 73% |
| selectivenet_c0.9_ep300_s1 | mist | 0.993 | 0.968 | 99% | 77% |
| selectivenet_c0.9_ep300_s1 | noise | 0.716 | 0.689 | 0% | 1% |
| selectivenet_c0.9_noaux_s1 | blur | 0.980 | 0.963 | 98% | 70% |
| selectivenet_c0.9_noaux_s1 | mist | 0.984 | 0.975 | 100% | 91% |
| selectivenet_c0.9_noaux_s1 | noise | 0.866 | 0.842 | 8% | 14% |
| selectivenet_c0.9_s1 | blur | 0.968 | 0.933 | 82% | 43% |
| selectivenet_c0.9_s1 | mist | 0.986 | 0.950 | 99% | 55% |
| selectivenet_c0.9_s1 | noise | 0.873 | 0.910 | 6% | 30% |

Over 32 comparisons (4 models x 4 damage types x 2 levels), g was better in 25 (95% interval of the AUROC difference above zero), confidence in 6, and 1 were unclear. Replication with a second seed (pre-registered) has not been run yet. Confidence won only for noise and occlusion on models trained on clean images. g won for blur and mist on every model, including mist, which no model saw in training, and for every damage type on the corruption-trained model. Caveats: the intervals resample test images only, so they do not include training variation, and each setting has one trained model. A possible reason is that g reads the shared features, while confidence reads only the class output; we have not tested that.

## 5c Using g before training a classifier (exploratory)

SelectiveNet's loss already weights each training image by g, so g can be read as "how willing is the model to commit to this training image". That suggests using it to find hard or wrongly labelled images before training a plain classifier.

**What g refuses.** In the selectivenet_c0.8 model, 0.88% of training images are misclassified overall, but 32% of the 100 lowest-g images and 27% of the 500 lowest are. Of the 100 lowest, 54 are cats and 25 are dogs. The figure below shows the 40 lowest: mostly cats and dogs in unusual poses, crops or lighting, a few that are hard to name even for a person. We did not find an obvious pattern of wrong labels. The overlap with the lowest-confidence images is only 15% at the bottom 100 and 79% at the bottom 4,500, so g and confidence do not pick the same hardest images.

![The 40 training images with the lowest g](figures/lowest_g.png)

The label-noise test (pre-registered) has not been run yet.

## 6 What we claim, and what we do not

**We claim:** on CIFAR-10 with our backbone, SelectiveNet's learned selector ranks mistakes worse than the classifier's own confidence. This held across seeds, training lengths, helper-loss weights and corruption training, and we found where it does not come from (the classifier, float ties, the helper head; the training-mistakes check is in Section 4).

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
