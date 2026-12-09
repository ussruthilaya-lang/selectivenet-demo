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

(Too few models in `results/diagnose/` to draw a conclusion: copy the cluster results back and rerun this script.)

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
