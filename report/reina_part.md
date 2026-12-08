<!--
  Reina's sections of the team report, in NeurIPS paper style, written to be readable by undergraduates.
  Scope (PLAN.md, main): Results, and Assessment questions C1, C2, C3.
  Not in scope: background and description of the original paper, method (Sruthilaya); C4, C5, C8, extension,
  limitations (Divya). This file describes only our own experiments; the original paper is cited, not restated.
  Section and table numbers will change when merged into the team report.
  Numbers are real (results/). Only the baseline and SelectiveNet c = 0.8 are trained so far.
  Every [Placeholder] waits for data; no assessment is final before c = 0.7 and c = 0.9 are in.
-->

# Results and Critical Assessment: SelectiveNet versus Confidence-Based Rejection on CIFAR-10

**Reina** · CS7150 Team 11

---

### Summary

We compare two ways of letting an image classifier decline to answer: a learned selection head (SelectiveNet) and a simple confidence threshold (the baseline). Both are evaluated on the CIFAR-10 test set at the same coverage, that is, while answering the same fraction of images. At 80% coverage, SelectiveNet is wrong on 2.46% of the images it answers and the baseline on 1.36%; a bootstrap over test images places the difference between 0.74 and 1.44 percentage points in the baseline's favor. The baseline is also better over almost the whole range of coverages. We then examine three objections to selective prediction: whether declining is necessary at all (C1), whether a learned selector is needed over a confidence threshold (C2), and whether the observed difference could be due to chance (C3). Results for 70% and 90% coverage are pending.

---

## 1 Results

### 1.1 Evaluation protocol

**Models.** We evaluate two networks that share the same convolutional body, training data (45,000 CIFAR-10 images), training length (40 epochs) and random seed:

- **Baseline (Softmax Response).** A standard classifier. For each image it outputs a probability for each of the 10 classes; its *confidence* is the largest of these probabilities.
- **SelectiveNet** (Geifman & El-Yaniv, 2019), trained for a target coverage of $c = 0.8$. Besides the class prediction, it outputs a *selection score* $g(x) \in [0, 1]$ indicating whether it should answer image $x$.

**Metrics.** Each method ranks images by a score $s(x)$: the confidence for the baseline, the selection score for SelectiveNet. Given a threshold $\tau$, an image is *answered* if $s(x) \ge \tau$ and *declined* otherwise. On a set of $n$ images, we measure:

$$
\text{coverage} = \frac{\text{number of answered images}}{n},
\qquad
\text{selective risk} = \frac{\text{number of answered images that are wrong}}{\text{number of answered images}}.
$$

In words, *coverage* is the fraction of images the classifier answers, and *selective risk* is its error rate **among the answered images only**. We report selective risk as a percentage, which can be read as "mistakes per 100 answers".

**Matched coverage.** Selective risk always falls when coverage falls, because the classifier can decline its hardest images. Two methods must therefore be compared at the same coverage. For a target coverage $c$, we set each method's threshold $\tau$ to the $100(1-c)$-th percentile of its scores on a separate **calibration set** of 5,000 training images that neither network was trained on. Exactly a fraction $c$ of the calibration images then lies above the threshold. We apply the same $\tau$ to the 10,000 **test** images, on which all numbers below are computed.

**Uncertainty.** To estimate how much a result depends on the particular test images, we use the **bootstrap**: we draw 10,000 test images at random *with replacement* (so some images appear more than once and others not at all), recompute both methods' selective risk with the thresholds held fixed, and repeat 1,000 times. The middle 95% of the resulting differences forms a 95% interval. This captures variation over test images only; each network was trained once, so variation between training runs is not captured.

### 1.2 Both methods answer the target fraction of images

**Table 1:** Test coverage before and after calibration. "Default" is SelectiveNet's built-in rule, answering when $g(x) \ge 0.5$.

| Target $c$ | SelectiveNet, default | SelectiveNet, calibrated | Baseline, calibrated |
|:---:|:---:|:---:|:---:|
| 0.70 | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* |
| 0.80 | 82.43% | 80.08% | 79.86% |
| 0.90 | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* |

With the default rule, SelectiveNet answers 2.4 percentage points more images than its target. After calibration, both methods are within 0.2 points of 80%. For a calibration set of $n = 5{,}000$ images, Hoeffding's inequality bounds the deviation by $\sqrt{\ln(2/\delta)/(2n)} = 1.92$ points with probability $1 - \delta = 0.95$, so both deviations are within the expected range. The comparisons that follow are therefore made at matched coverage.

### 1.3 Selective risk at matched coverage

When required to answer every test image (coverage 100%), the two networks are almost equally accurate: the baseline's error is 7.75% and SelectiveNet's is 7.60%. Differences at lower coverage therefore reflect *which* images each method declines, rather than how well each classifies.

**Table 2:** Selective risk (%) on the CIFAR-10 test set at matched coverage; lower is better. Counts in parentheses are wrong / answered images. *Difference* is baseline minus SelectiveNet, so a negative value means SelectiveNet makes more mistakes. The last column applies the baseline's confidence rule to SelectiveNet's own class predictions (see note below).

| Coverage | Baseline | SelectiveNet | Difference | 95% interval | Confidence rule on SelectiveNet's predictions |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.70 | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* |
| 0.80 | **1.36** (109 / 7,986) | 2.46 (197 / 8,008) | −1.10 | [−1.44, −0.74] | 1.33 (107 / 8,060) |
| 0.90 | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* |

At 80% coverage, SelectiveNet makes about 1.8 times as many mistakes per answered image as the baseline, and the 95% interval does not include zero. This differs in direction from the result reported by Geifman & El-Yaniv (2019, Table 2) for a larger network trained for 300 epochs.

*Note.* The last column is reported here because it is computed by the same evaluation; what it implies about the source of the difference is analyzed in question C4.

<!-- TEAM NOTE: agree with Divya (C4) how the last column is interpreted and where. -->

### 1.4 Selective risk at every coverage

<!-- Figure file: report/figures/chart1_baseline_vs_selectivenet.png, made by selectivenet.plots.plot_explained(res). -->
![Risk–coverage curves](figures/chart1_baseline_vs_selectivenet.png)

**Figure 1:** Risk–coverage curves on the test set. The horizontal axis is coverage; the vertical axis is selective risk (mistakes per 100 answers). Each curve is obtained by answering images in decreasing order of the method's score, so moving right means answering more, harder images. Lower is better. The area under each curve (AURC, ×100, a single summary over all coverages) is 0.95 for the baseline and 1.31 for SelectiveNet.

The baseline's curve lies below SelectiveNet's at almost every coverage between 50% and 100%, so the result in Table 2 is not specific to 80%. Both curves rise with coverage and meet at 100%, where no image is declined and both networks have the error rates given in Section 1.3.

*[Placeholder: Figure 1 with the SelectiveNets trained for 70% and 90% added.]*

### 1.5 Using one network at several coverages

**Table 3:** Selective risk (%) of a SelectiveNet trained for one coverage (rows) and calibrated to another (columns).

| Trained for | Calibrated to 0.70 | Calibrated to 0.80 | Calibrated to 0.90 |
|:---:|:---:|:---:|:---:|
| 0.70 | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* |
| 0.80 | 1.37 | 2.46 | 4.26 |
| 0.90 | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* |

This table is completed when all three networks are trained. Its interpretation (whether each network is best at the coverage it was trained for) is part of question C5.

---

## 2 Critical Assessment

We address three objections that a skeptical reader could raise about learned selective prediction. Each is treated in the same way: the objection, the evidence from our experiments, and an assessment. Assessments will be written once the networks for 70% and 90% coverage are trained.

### 2.1 C1: Why decline at all, rather than train a better classifier?

**Objection.** Declining may only hide the weaknesses of an under-trained classifier; with more training or a larger network, the mistakes might disappear.

**Evidence.** We examine the baseline's mistakes when it answers every test image.

- It misclassifies 775 of the 10,000 test images.
- Declining the 20% of images with the lowest confidence removes 666 of these mistakes (86%). Most mistakes therefore fall on images that the classifier itself rates as uncertain, which is the situation in which declining is useful.
- 55 images are misclassified with confidence of at least 0.99, and 13 with at least 0.999. A confidence threshold cannot decline these without declining most of the test set.
- The mistakes that remain at 80% coverage concentrate on visually similar classes: cat and dog (21), automobile and truck (14), bird and deer (9), airplane and ship (8).

We hypothesize that some of these images are ambiguous even to a human at 32 × 32 pixels; if so, additional training would not remove these mistakes. We have not yet tested this.

*[Placeholder: Figure 2. Examples of images still misclassified at 80% coverage (`plots.difficult_examples_grid`), with an estimate of how many a human could not classify.]*

*[Placeholder: optional experiment W3. The baseline trained for longer, to test whether its remaining mistakes decrease.]*

**Assessment.** *[Placeholder]*

### 2.2 C2: Is a learned selector needed, or is a confidence threshold enough?

**Objection.** A confidence threshold requires no change to the network, and one trained network serves every coverage by moving the threshold. A learned selector requires a separately trained network for each target coverage, so it should be clearly better to justify that cost.

**Evidence.** At 80% coverage, the confidence threshold has the lower selective risk (Table 2), and its risk–coverage curve is lower at almost every coverage (Figure 1). Why the learned selector falls short is analyzed in C4.

*[Placeholder: Table 2 and Figure 1 at 70% and 90% coverage.]*

**Assessment.** *[Placeholder: to be written once the 70% and 90% results are in.]*

### 2.3 C3: Is the difference real, or could it be chance?

**Objection.** Differences of about one mistake per 100 answers are small; with a different sample of test images, the ranking of the two methods could reverse.

**Evidence.** In the bootstrap of Section 1.1, the baseline has the lower selective risk in all 1,000 resampled test sets, and the 95% interval of the difference is [−1.44, −0.74] percentage points (Table 2). The difference is therefore not explained by the particular test images.

The bootstrap does not account for randomness in training (for example, the order in which training images are presented). Since each network was trained with a single random seed, a second training run could change the size of the difference.

*[Placeholder: repeat the training with additional random seeds (Tier 2, W5), if time allows.]*

**Assessment.** *[Placeholder]*

---

### References

Geifman, Y. and El-Yaniv, R. (2017). Selective classification for deep neural networks. In *Advances in Neural Information Processing Systems*.

Geifman, Y. and El-Yaniv, R. (2019). SelectiveNet: A deep neural network with an integrated reject option. In *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97.

Hoeffding, W. (1963). Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association*, 58(301):13–30.

Krizhevsky, A. and Hinton, G. (2009). Learning multiple layers of features from tiny images. Technical report, University of Toronto.
