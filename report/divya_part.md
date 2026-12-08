<!--
  Divya's sections of the team report, in the same style as report/reina_part.md.
  Scope (PLAN.md on sruthilaya-export-and-handoff, role "Paper internals / Method"):
    Method (architecture, loss, how g learns, calibration, training setup) and Assessment questions C4, C5, C7.
  Not in scope: context and timeline (Reina), results and C1-C3 (Reina), demo walkthrough, setup, limitations and C3/C8/C9 (Sruthilaya).
  TEAM NOTE: reina_part.md's header says the method section is Sruthilaya's (old plan). The new plan gives it to Divya; confirm.
  Numbers are real (results/): baseline, SelectiveNet c = 0.8 (Reina) and c = 0.9 (Divya). c = 0.7 is not trained yet.
  Every [Placeholder] waits for c = 0.7. Assessments are marked provisional until then.
  Section and table numbers will change when merged into the team report.
-->

# Method and Critical Assessment: How SelectiveNet Learns When to Abstain

**Divya** · CS7150 Team 11

---

### Summary

SelectiveNet gives an image classifier a second output, a *selection score* $g(x)$, which decides whether the network answers an image or passes on it. Both outputs learn together from a single loss. The loss is set up so the network answers a chosen fraction $c$ of images and makes as few mistakes as it can on those. The heart of the method turns out to be one simple rule hidden in the gradient: an image gets pushed toward "answer" whenever its loss is below a cutoff $\ell^\star$, and the loss adjusts that cutoff on its own. We walk through the network and the loss, explain why the scores need calibrating before testing, and then take on three objections: is the gain really from the selection head (C4), is one network per coverage worth it (C5), and can the scores be trusted (C7)? On our networks, the selection head is the weak link. If we rank images by SelectiveNet's own confidence instead of by $g$, its error at 90% coverage drops from 4.41% to 3.48%.

---

## 1 Method

### 1.1 The goal

A *selective classifier* is a pair $(f, g)$: a classifier $f$ that predicts a class, and a selection function $g$ that decides whether $f$ may answer. Coverage and selective risk are defined in Section 1.1 of the Results. SelectiveNet (Geifman & El-Yaniv, 2019) fixes a target coverage $c$ and asks for the lowest selective risk that still answers at least that fraction:

$$
\min_{\theta}\; R(f_\theta, g_\theta) \quad \text{subject to} \quad \phi(g_\theta) \ge c. \tag{1}
$$

The constraint matters. Without it, the easiest way to make no mistakes is to answer almost nothing: decline everything except the single easiest image.

### 1.2 Architecture

**Figure 1** (schematic): one shared body, three heads.

```
                   image x  (32 × 32 × 3)
                      │
            ┌─────────▼─────────┐
            │    shared body    │   six 3×3 convolutions, batch norm, max-pooling
            └─────────┬─────────┘
                      │  representation z  (512 numbers)
        ┌─────────────┼─────────────┐
        ▼             ▼             ▼
   f: which       g: answer?     h: which class?
      class?      (one number)   (helper, training only)
```

- **Body.** Three blocks, each with two 3×3 convolutions (batch norm and ReLU after each) and a max-pool, at 64, 128 and 256 channels. A 512-unit fully connected layer with dropout sits on top. The paper uses VGG-16; ours is a smaller cousin built from the same parts.
- **Prediction head $f$.** A single linear layer from $z$ to the 10 class scores. This is the classifier we want to make selective.
- **Selection head $g$.** A small network of its own: linear (512) → batch norm → ReLU → linear (1) → sigmoid. Its output is one number between 0 and 1.
- **Auxiliary head $h$.** A second classifier on $z$ that only exists during training (Section 1.5). We throw it away at test time.

The baseline has exactly the same body and $f$ head, just without $g$ and $h$. So any difference between the two models comes from how they were trained and how they decide to pass, not from the network itself.

One practical detail: we rank images by the logit of $g$, its value before the sigmoid. The order is the same, but in 32-bit floats many confident images get $g$ rounded to exactly 1.0. Those ties make thresholds fuzzy, and the logit avoids them.

### 1.3 The loss

Gradient descent can't work with a hard constraint like the one in (1), so the paper folds it into the loss as a penalty. For a mini-batch of $m$ images, with cross-entropy losses $\ell_i$ and selection scores $g_i$:

$$
\hat\phi = \frac{1}{m}\sum_{i=1}^m g_i,
\qquad
\hat r = \frac{\frac{1}{m}\sum_{i=1}^m \ell_i\, g_i}{\hat\phi},
\qquad
\mathcal{L} = \alpha\Big[\hat r + \lambda \max\big(0,\, c - \hat\phi\big)^2\Big] + (1-\alpha)\,\frac{1}{m}\sum_{i=1}^m \ell^{h}_i .
$$

- $\hat r$ is the **selective risk**. Each image's loss counts in proportion to how much the network wants to answer it, so images it plans to pass on barely count.
- $\lambda \max(0, c - \hat\phi)^2$ is the **coverage penalty**. It costs nothing while the network answers enough images, and grows quickly once it answers too few. With $\lambda = 32$, falling 10 points short costs $32 \times 0.1^2 = 0.32$, about the size of a typical cross-entropy loss, so it's not something the network can shrug off.
- The last term is the **auxiliary loss**, plain cross-entropy for $h$ on every image.

Like the paper, we use $\lambda = 32$ and $\alpha = 0.5$. During training $g$ stays soft (the raw sigmoid output), so every term has a gradient.

### 1.4 How the selection head learns

The interesting part is what the loss does to one image's selection score $g_k$. Taking the derivative (the full steps are in `explainer.ipynb`):

$$
\frac{\partial}{\partial g_k}\Big[\hat r + \lambda \max(0, c - \hat\phi)^2\Big]
= \frac{1}{m}\left[\frac{\ell_k - \hat r}{\hat\phi} - 2\lambda \max(0, c - \hat\phi)\right].
$$

Gradient descent raises $g_k$ whenever this is negative. Rearranging gives one rule:

$$
\ell_k < \ell^\star, \qquad \ell^\star = \hat r + 2\lambda\,\hat\phi\,\max(0, c - \hat\phi). \tag{2}
$$

So **an image with a loss below $\ell^\star$ gets pushed toward answering, and one above it gets pushed toward passing.** It's a tug-of-war. While the network answers enough images, the penalty is zero and $\ell^\star$ is just the current selective risk, so anything harder than average slowly drifts toward "pass." Once it answers too few, the penalty kicks in, $\ell^\star$ rises, and images get pulled back toward "answer." The two pulls settle near the target coverage. (The sigmoid multiplies the gradient by $g_k(1 - g_k)$, which is always positive, so it never flips the direction. It just means scores stuck near 0 or 1 stop moving.)

We checked this on 20 toy images with fixed losses, which is what the demo's "How it learns" panel runs. With $\lambda = 32$, coverage settles at 69.2% when we ask for 70%, and 89.0% when we ask for 90%: just under target, as the rule predicts. Set $\lambda = 0$ and nothing holds coverage up. It collapses to 5%, meaning the network answers only the single easiest image. The "Inside the model" panel shows $\ell$ and $\ell^\star$ for any test image you hover over.

The same loss also changes how the classifier learns. Only the top of the fraction in $\hat r$ depends on $f$, so

$$
\nabla_{f}\, \hat r = \sum_{k=1}^m w_k\, \nabla_{f}\, \ell_k, \qquad w_k = \frac{g_k}{\sum_j g_j}.
$$

In other words, $f$ is trained with a weighted cross-entropy, weighted by the selection scores. It mostly studies the images that $g$ plans to answer, and barely looks at the rest.

### 1.5 Why the auxiliary head is needed

That weighting can trap training early on. At the start the features are close to random, so the losses are mostly noise. If $g$ happens to latch onto some subset that looks easy, $f$ trains mostly on that subset, the body never learns good features for anything else, and those other images stay hard. It feeds on itself. The auxiliary head breaks the loop by weighting every image equally, so the body keeps getting the message "learn features for everything." With $\alpha = 0.5$, half the gradient comes from each side.

### 1.6 Calibration

The paper answers an image when $g(x) \ge 0.5$. That doesn't guarantee the coverage you asked for on new images: the penalty only enforces it roughly, and only on training batches. So we pick the threshold ourselves, on 5,000 calibration images the network never trained on. We set $\tau$ at the $100(1-c)$-th percentile of their scores, so exactly a fraction $c$ of them clear it. We do the same for the baseline's confidence, which puts both methods at matched coverage. No labels are needed for this.

How far off can the coverage be on new images? Hoeffding's inequality says that, with probability at least $1 - \delta$,

$$
\big|\text{coverage} - c\big| \le \epsilon = \sqrt{\frac{\ln(2/\delta)}{2n}} = 1.92 \text{ points} \quad (n = 5{,}000,\ \delta = 0.05).
$$

There's a catch: we chose $\tau$ using the calibration images themselves, so Hoeffding on its own doesn't strictly apply. The Dvoretzky–Kiefer–Wolfowitz inequality fixes this and gives the same $\epsilon$. Note that it's a promise about coverage only. It says nothing about how many mistakes the network makes.

**Table 1:** Test coverage (%) with the paper's rule and with a calibrated threshold.

| Target $c$ | SelectiveNet, $g \ge 0.5$ | SelectiveNet, calibrated | Baseline, calibrated |
|:---:|:---:|:---:|:---:|
| 0.70 | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* |
| 0.80 | 82.43 | 80.08 | 79.86 |
| 0.90 | 92.74 | 90.32 | 89.18 |

The paper's rule answers 2.4 and 2.7 points more images than we asked for. Every calibrated number lands inside the 1.92-point bound.

### 1.7 Training setup

Both models are trained on 45,000 CIFAR-10 training images with random crops and horizontal flips, keeping 5,000 for calibration. We use SGD with momentum 0.9 (Nesterov), learning rate 0.1, weight decay $5 \times 10^{-4}$, batch size 128, a cosine learning-rate schedule, 40 epochs, and random seed 42 for every model. Each training run takes about 12 minutes on a single T4 GPU. The paper trains VGG-16 for 300 epochs with a step schedule.

Watching the c = 0.9 network train, its coverage (the average soft $g$ per batch) starts at 99.9% after the first epoch, drops to 89.6% by epoch 10, and finishes at 91.1%. That's slightly *above* target, unlike the toy run. In the real network the losses keep shrinking as $f$ improves, so the balance point in (2) keeps shifting.

---

## 2 Critical Assessment

### 2.1 C4: Is the gain from the selection head, or from better features?

**Objection.** SelectiveNet changes two things at once: what the network learns (through the weighted loss in Section 1.4) and how it decides to pass (through $g$). Any difference from the baseline could come from either one. Feng et al. (2023) argue that in state-of-the-art selective classifiers, the gains actually come from a better classifier, not from the selection mechanism.

**Evidence.** To pull the two apart, we take SelectiveNet's own predictions and rank them by confidence, the way the baseline does, instead of by $g$. Same network, different way of choosing what to answer.

**Table 2:** Selective risk (%) at matched coverage. Counts are wrong / answered images.

| Coverage | Baseline (confidence) | SelectiveNet ($g$) | Confidence on SelectiveNet's $f$ | $f$ confidence minus $g$, 95% interval |
|:---:|:---:|:---:|:---:|:---:|
| 0.70 | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* |
| 0.80 | 1.36 | 2.46 | 1.33 | *[Placeholder]* |
| 0.90 | 3.29 | 4.41 (398 / 9,032) | 3.48 (315 / 9,042) | [−1.28, −0.60] |

Swapping $g$ for confidence on the same network brings the error down from 2.46% to 1.33% at 80% coverage, roughly the baseline's level. At 90% it drops from 4.41% to 3.48%, most of the way to the baseline. At 90%, the confidence rule wins in all 1,000 bootstrap resamples. So SelectiveNet's features are about as good as the baseline's. The part that falls short is $g$.

**Provisional assessment.** *Does not hold on our networks.* The selection head ranks images worse than the network's own confidence does, which is what Feng et al. (2023) found too. Caveats: one training seed per network, 40 epochs instead of 300, and c = 0.7 is still to come.

### 2.2 C5: Is one network per coverage worth it?

**Objection.** With a confidence threshold, one trained network covers every coverage; you just move the threshold. SelectiveNet has to be retrained for each target. For that cost to make sense, each SelectiveNet should at least be the best choice at its own coverage, and beat the single baseline there.

**Evidence.**

**Table 3:** Selective risk (%) of each network (rows) when calibrated to each coverage (columns). The best SelectiveNet in each column is in bold.

| Network | Used at 0.70 | Used at 0.80 | Used at 0.90 |
|:---|:---:|:---:|:---:|
| SelectiveNet trained for 0.70 | *[Placeholder]* | *[Placeholder]* | *[Placeholder]* |
| SelectiveNet trained for 0.80 | *[Placeholder]* | **2.46** | **4.26** |
| SelectiveNet trained for 0.90 | *[Placeholder]* | 2.69 | 4.41 |
| Baseline (one network) | *[Placeholder]* | 1.36 | 3.29 |

The network trained for 80% is the best SelectiveNet at 80%, but surprisingly it's also better at 90% than the one trained for 90%. And the single baseline has the lowest error in every column.

**Provisional assessment.** *Does not hold on our networks.* Training for a specific coverage didn't make that network the best at it, and the baseline beats every SelectiveNet anyway. The gaps between SelectiveNets are small (0.15 to 0.23 points), so a second training seed could easily shuffle them. The gap to the baseline, about 1 point, is harder to explain away.

### 2.3 C7: Can the scores be trusted?

**Objection.** Two things could go wrong. The coverage penalty might not deliver the coverage you asked for. And people might read a score like $g(x) = 0.9$ as "90% likely to be right," when it may not mean that at all.

**Evidence: coverage.** Table 1 shows the paper's rule $g \ge 0.5$ overshoots by 2.4 to 2.7 points. Calibrated thresholds land within 0.9 points.

**Evidence: are the scores probabilities?** If they were, then out of all the images scored around 0.9, about 90% would be right. Table 4 checks this.

**Table 4:** Test images grouped by score, for SelectiveNet trained for 0.9 ($g$ as a sigmoid) and for the baseline (its confidence).

| Score range | SelectiveNet: images | average $g$ | actually right | Baseline: images | average confidence | actually right |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 0 – 0.5 | 726 | 30.7% | 62.4% | 162 | 42.3% | 37.7% |
| 0.5 – 0.8 | 719 | 66.4% | 77.3% | 771 | 65.4% | 57.3% |
| 0.8 – 0.95 | 946 | 89.0% | 87.1% | 812 | 89.0% | 75.7% |
| 0.95 – 0.99 | 1,321 | 97.5% | 93.3% | 968 | 97.5% | 90.4% |
| 0.99 – 1 | 6,288 | 99.9% | 98.6% | 7,287 | 99.9% | 99.2% |

The two scores go wrong in opposite directions. Images that SelectiveNet scores below 0.5 turn out to be right 62.4% of the time, not around 31%, so $g$ is far too pessimistic about the images it passes on. The baseline is too optimistic in the middle: images it's 89% confident about are right only 75.7% of the time. The worst gap is 31.7 points.

**Provisional assessment.** *Does not hold as probabilities; fine for ranking once calibrated.* The paper's rule misses the requested coverage, but a calibrated threshold hits it, within the bound from Section 1.6. Neither score should be read as the chance of being right. Both are only good for putting images in order.

---

### References

Dvoretzky, A., Kiefer, J. and Wolfowitz, J. (1956). Asymptotic minimax character of the sample distribution function and of the classical multinomial estimator. *Annals of Mathematical Statistics*, 27(3):642–669.

Feng, L., Ahmed, M. O., Hajimirsadeghi, H. and Abdi, A. (2023). Towards better selective classification. In *International Conference on Learning Representations*.

Geifman, Y. and El-Yaniv, R. (2019). SelectiveNet: A deep neural network with an integrated reject option. In *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97.

Hoeffding, W. (1963). Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association*, 58(301):13–30.

Simonyan, K. and Zisserman, A. (2015). Very deep convolutional networks for large-scale image recognition. In *International Conference on Learning Representations*.
