# When Should a Vision Model Say "I Don't Know"?
### Visualizing selective prediction with SelectiveNet on CIFAR-10

CS7150 Deep Learning final project, Team 11: Sruthilaya, Reina, Divya.
Paper: [SelectiveNet: A Deep Neural Network with an Integrated Reject Option](https://proceedings.mlr.press/v97/geifman19a.html) (Geifman & El-Yaniv, ICML 2019).

**Team progress: [PLAN.md](PLAN.md)**

## What this project is about

A normal image classifier must answer every image, including blurry, tiny or ambiguous ones, and it is often wrong on those.
A **selective** classifier is allowed to say *"I don't know"* and pass the image to a human. Two numbers describe it:

- **Coverage**: the fraction of images it answers.
- **Selective risk**: how often it is wrong *among the images it answered*.

Answering fewer images always lowers the error, so the real question is **which images to skip**. There are two approaches:

| | How it decides to abstain |
|---|---|
| **Confidence rejection** (Softmax Response) | Train an ordinary classifier. Afterwards, skip the images it is least confident about. |
| **SelectiveNet** | Add a second output, "should I answer?", and train it **together** with the classifier for a chosen coverage, so the network knows from the start which images it is responsible for. |

**Our question:** at the *same* coverage, does learning to abstain actually pick better images to answer than simply thresholding confidence?
If it does, is it because the abstain head is a better selector, or only because training for a fixed coverage gives better features?

## What we show

1. **Reproduction** of the SelectiveNet mechanism (shared body, prediction / selection / auxiliary heads, coverage-penalised loss) on CIFAR-10.
2. **Fair comparison** at matched coverage: risk–coverage curves, a table with confidence intervals, and a diagnostic that separates "better selector" from "better features".
3. **Interactive demo**: move a coverage slider and see which images each method accepts or rejects, how risk changes, and a grid of the hard cases.
4. **Extension**: add noise, blur or occlusion and watch confidence, selection score and the accept/abstain decision change, a small analogue of the uncertainty a camera-based system meets in the real world.
5. **Honest assessment** of what the paper does and does not establish (see the limitations below).

## Why it matters

Vision models are used in settings where a confident wrong answer is costly: medical imaging, driving, robotics, content moderation.
In these systems the useful behaviour is not "always answer" but "answer when reliable, hand off otherwise".
Knowing how to build and evaluate that behaviour, and when a learned abstain mechanism beats a cheap confidence threshold,
is a practical part of deploying deep learning responsibly. The same coverage-vs-risk trade-off applies to any classifier with a human fallback.

## Try it
Open **`demo.ipynb`** in Colab (a CPU runtime is fine) and run all cells. It installs the repo itself and loads pre-computed results, so there is no training and no GPU.
For the full derivations (loss gradient, coverage guarantee) read **`explainer.ipynb`**.

## How it works
Train once, save small result files, and have the demo load and plot them.

```
selectivenet.train  --(Colab GPU)-->  results/<tag>/{val,test}.npz  --->  demo.ipynb (CPU)
```

## Repo layout
| Path | What | Owner |
|---|---|---|
| `demo.ipynb` | The interactive demo | Sruthilaya |
| `explainer.ipynb` | Teaching workbook with derivations (Divya's original) | Divya |
| `selectivenet/data.py, models.py, losses.py, train.py, outputs.py, demo_ui.py` | Pipeline and the coverage slider | Sruthilaya |
| `selectivenet/metrics.py, evaluate.py, plots.py` | Metrics, comparison table, risk–coverage curves, difficult-examples grid | Reina |
| `selectivenet/corruptions.py, shift.py` | Corruption extension | Divya |
| `notebooks/train_colab.ipynb` | Train one model on Colab and download the result files | |
| `results/` | Small `.npz`/`.json` outputs per trained model | |
| `checkpoints/` | Model weights, about 15 MB each | |
| `tests/` | Fast CPU tests: `python -m pytest -q` | |

## Setup
```bash
git clone https://github.com/ussruthilaya-lang/selectivenet-demo
cd selectivenet-demo
pip install -r requirements.txt && pip install -e .
python -m pytest -q
```

## Train a model (GPU; a free Colab T4 is fine)
Everyone uses the same seed and data split (set in `selectivenet/config.py`; don't change them).

```bash
python -m selectivenet.train --model baseline
python -m selectivenet.train --model selectivenet --coverage 0.7 --trainer Sruthilaya
python -m selectivenet.train --model selectivenet --coverage 0.8 --trainer Reina
python -m selectivenet.train --model selectivenet --coverage 0.9 --trainer Divya
```
Or use `notebooks/train_colab.ipynb`. Copy the downloaded `results/<tag>/` folder and `checkpoints/<tag>.pt` into your clone, commit on a branch and open a PR.
The output file format is documented at the top of `selectivenet/outputs.py`.

## Limitations
- One training seed per model (the paper averages several runs); we add a test-set bootstrap, which only captures test-set noise.
- 40 epochs and a smaller VGG-style network vs. the paper's 300 epochs and VGG-16, so absolute error is higher.
- CIFAR-10 only. Each target coverage needs its own SelectiveNet, whereas confidence rejection gives every coverage from one model.
- Corruptions are synthetic, not real camera shift.

## References
- Geifman & El-Yaniv (2019). SelectiveNet. ICML, PMLR 97.
- Yeke et al. (2026). The Yes-Man Syndrome: Benchmarking Abstention in Embodied Robotic Agents. https://purseclab.github.io/RoboAbstention/
