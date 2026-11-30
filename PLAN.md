# Project Plan & Status

One file for both: each planned step has its status right next to it. Update only your own rows (avoids merge conflicts).
**Status:** ⬜ not started · 🟡 in progress · ✅ done · 🔴 blocked (say why in Notes). When you finish something, put the date.

## The plan in one paragraph
We train one ordinary classifier and three SelectiveNets (each with a different target coverage) on CIFAR-10, and save their outputs to small files.
Then we compare the two ways of saying "I don't know" at the **same coverage**, show it in an interactive notebook that anyone can run without a GPU,
and finally test what happens when images are blurred, noisy or blocked. The write-up explains the paper, what it proves, and what it doesn't.

**Roles:** Sruthilaya = lead (pipeline + demo) · Reina = main research question + results · Divya = corruption extension.
**Reviews:** Divya reviews Sruthilaya's PR → Sruthilaya reviews Reina's → Reina reviews Divya's.

---

## Step 1 — Build the foundation (Sruthilaya)
*Goal: shared code so everyone trains and saves results the same way.*

| What | Status | Notes |
|---|---|---|
| Repo layout, shared settings (seed, data split), results-file format | ✅ | format documented in `selectivenet/outputs.py` |
| Data, models, losses, training script (from Divya's workbook) | ✅ | 6 unit tests pass |
| Smoke test: tiny training run produces results files | 🟡 | |
| README: what/why, setup, how to train and run | ✅ | |
| Plan/status doc (this file) | ✅ | |

## Step 2 — Train the models (each on own Colab, same settings)
*Goal: the saved outputs everything else is built on. About 10–20 min each on a free GPU.*

| Model | Who | Status | Notes |
|---|---|---|---|
| Standard classifier (confidence rejection baseline) | Sruthilaya | ⬜ | |
| SelectiveNet, target coverage 0.7 | Sruthilaya | ⬜ | |
| SelectiveNet, target coverage 0.8 | Reina | ⬜ | |
| SelectiveNet, target coverage 0.9 | Divya | ⬜ | |

How: open `notebooks/train_colab.ipynb`, set your model, run, download the zip, copy into your clone, PR.

## Step 3 — Answer the main question (Reina)
*Goal: does learning to abstain beat rejecting by confidence, at the same coverage?*

| What | Status | Notes |
|---|---|---|
| Review/extend `metrics.py` (working version already there) | ⬜ | |
| Comparison table (SelectiveNet vs confidence, with 95% interval) | ⬜ | `evaluate.py`, spec in the file |
| Risk–coverage curves | ⬜ | `plots.py` |
| Grid of difficult examples | ⬜ | `plots.py` |
| Results write-up (incl. "better selector, or just better features?") | ⬜ | |

## Step 4 — Build the interactive demo (Sruthilaya)
*Goal: a reader moves a coverage slider and sees what is accepted/rejected.*

| What | Status | Notes |
|---|---|---|
| Notebook skeleton + coverage slider | ✅ | `demo.ipynb`, `demo_ui.py`; runs once results exist |
| Plug in Reina's table/curves/grid and Divya's extension | ⬜ | after Steps 2–3, 5 |
| Test on a fresh Colab session, CPU only, on another person's machine | ⬜ | course requirement |

## Step 5 — Corruption extension (Divya)
*Goal: as images get worse (noise, blur, occlusion), does the model abstain more?*

| What | Status | Notes |
|---|---|---|
| Corruption functions | ⬜ | `corruptions.py` |
| Shift experiment → `results/shift.csv` | ⬜ | default uses the c=0.9 model (open decision) |
| Per-image strips → `results/strips.npz` | ⬜ | |
| Extension + limitations write-up | ⬜ | must say: single seed, 40 vs 300 epochs, smaller network |

## Step 6 — Write-up and presentation (everyone)
*Course deliverables: illustrated report + in-class presentation, all four roles covered.*

| What | Owner | Status | Notes |
|---|---|---|---|
| Context: why abstention matters | Sruthilaya | ⬜ | |
| Method: architecture, loss, what the formulas mean | Sruthilaya | ⬜ | |
| Assessment: what the paper does and doesn't establish | Reina | ⬜ | |
| Results | Reina | ⬜ | |
| Extension + limitations | Divya | ⬜ | |
| Publish report (blog/webpage) with the demo link | all | ⬜ | |
| Slides + rehearsal | all | ⬜ | |

## Pull requests
| PR | Author | Reviewer | Status |
|---|---|---|---|
| Foundation + demo skeleton | Sruthilaya | Divya | ⬜ not opened |
| Results code + plots | Reina | Sruthilaya | ⬜ |
| Corruptions + shift | Divya | Reina | ⬜ |

## Open decisions
- Which SelectiveNet does the shift experiment use? Default 0.9 (workbook used 0.8).
- Results (`results/`) and weights (`checkpoints/`, ~15 MB each) are committed so nobody has to retrain.
