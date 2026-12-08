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

An interactive web page ([`docs/`](docs/)) that lets you **look inside the model**, with a critical assessment of the paper built into the page itself.
It reads top to bottom like a conference talk:

| # | Panel | What you do / see |
|---|---|---|
| 0 | **Context** | An interactive timeline of the idea, and the main question in plain words. |
| 1 | **The decision** | Move a coverage slider and watch thousands of CIFAR-10 images light up (answered) or dim (refused), with live coverage and risk for both methods. |
| 2 | **Inside the model** | Hover any image in the grid (click to pin) and an inspector beside it shows what each method computed: class probabilities, selection score, confidence, and the decision. |
| 3 | **How it learns** | Watch the selection head learn, live: change the target coverage and the penalty weight and see each image drift toward "answer" or "refuse". |
| 4 | **Is it better?** | Risk–coverage curves and a comparison at matched coverage with confidence intervals. |
| 5 | **What messes it up** | Which classes get refused, where mistakes slip through, which class pairs get confused. |
| 6 | **Challenging the paper** | The questions a skeptic would ask ("why not just train longer?", "why not just threshold confidence?", "is the gain noise?", "is refusing worth its cost?"). Each one: the skeptic's argument, our evidence, an honest verdict, including where the paper does *not* hold up. |
| 7 | **Extension (optional)** | Blur, noise and occlusion, and how the accept/refuse decision reacts. |

Training stays in notebooks/Colab; the page only loads the saved results, so it needs no GPU and no server.

## How we divided the work
We run it like a conference session, as in our paper presentations. Each person plays one role and builds the panels for it; **all three of us are critics**, each owning a block of skeptic questions.

| Role | Person | Panels | Critic block |
|---|---|---|---|
| Context / Historian: the paper's timeline and why the question matters | Reina | 0, 4 | Why abstain? Why this paper? What does refusing cost? |
| Paper internals: architecture, loss, gradient, calibration | Divya | 2, 3 | Is it the head or the features? One model per coverage? Can you trust the scores? |
| Demoer: the live demo, numbers that are right, a link that works | Sruthilaya | 1, 5, 7 | Is the gain real? Does it hold when images degrade? Is our reproduction faithful? |

Progress, per-item status and the full question list: **[PLAN.md](PLAN.md)**.

## Why it matters

Vision models are used in settings where a confident wrong answer is costly: medical imaging, driving, robotics, content moderation.
In these systems the useful behaviour is not "always answer" but "answer when reliable, hand off otherwise".
Knowing how to build and evaluate that behaviour, and when a learned abstain mechanism beats a cheap confidence threshold,
is a practical part of deploying deep learning responsibly. The same coverage-vs-risk trade-off applies to any classifier with a human fallback.

## Try it
- **Web demo:** open the published page (link added once GitHub Pages is on) or run it locally:
  ```bash
  python -m http.server -d docs 8000      # then open http://localhost:8000
  ```
- **Colab fallback:** `demo.ipynb` (CPU runtime is fine).
- **Full derivations (loss gradient, coverage guarantee):** `explainer.ipynb`.

## How it works
Train once, save small result files, export them for the page.

```
selectivenet.train  --(Colab GPU)-->  results/<tag>/*.npz  --(selectivenet.export_web)-->  docs/data/  --->  web page (in the browser)
```
Real export: `python -m selectivenet.export_web` writes `docs/data/` (committed, this is what GitHub Pages serves).
Until real results exist, `python -m selectivenet.export_web --mock --mock-results` builds **synthetic** stand-ins in `docs/data-mock/` and `results-mock/` (git-ignored; the page shows a red MOCK banner) so everyone can develop in parallel. See PLAN.md, "Start here".

## Repo layout
| Path | What | Owner |
|---|---|---|
| `docs/` | The web demo (static page: `index.html`, `core.js`, `app.js`, one script per panel in `docs/panels/`) | one owner per panel file (see PLAN.md) |
| `demo.ipynb` | Colab fallback demo | Sruthilaya |
| `explainer.ipynb` | Teaching workbook with derivations (Divya's original) | Divya |
| `selectivenet/data.py, models.py, losses.py, train.py, outputs.py, export_web.py` | Pipeline and web export | Sruthilaya |
| `selectivenet/metrics.py`, `evaluate.comparison_table`, `plots.py` | Metrics, comparison table, risk–coverage curves, difficult-examples grid | Reina |
| `selectivenet/evaluate.py` (`calibration_table`, `trained_vs_calibrated_matrix`) | Calibration and per-coverage evidence | Divya |
| `selectivenet/corruptions.py, shift.py` | Corruption extension: noise, blur, occlusion; thresholds fixed on clean data (`python -m selectivenet.shift`) | Sruthilaya |
| `notebooks/train_colab.ipynb` | Train one model on Colab and download the result files | |
| `notebooks/train_all_colab.ipynb`, `tools/extract_handoff.py` | Train all models in one run; extractor unpacks results when run through the VS Code Colab kernel | Sruthilaya |
| `docs/panels/b8_game.js` | Driving game "You are the car"; add `?kiosk` to the URL for desk mode (big text, idle animation, resets after 60 s) | Sruthilaya |
| `poster/` | Poster draft (`poster.html` to `poster.pdf`) | |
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
