# Project Plan & Status

One file for plan and status: each planned item has its status beside it. Edit only your own rows (avoids merge conflicts).
**Status:** ⬜ not started · 🟡 in progress · ✅ done · 🔴 blocked (say why in Notes). Put the date when you finish something.

## The plan in one paragraph
We train one ordinary classifier and three SelectiveNets on CIFAR-10 (training stays in notebooks/Colab) and save their outputs to small files.
A **hosted web page** loads those files and lets anyone *see inside* the model: which images it answers or refuses, what it computed for each image,
how it learned to refuse, and what makes it fail. The page also **argues against the paper**: it asks the hard questions a skeptic would
("why not just train longer?", "why not just threshold confidence?") and answers each with our own evidence.

**Two tiers, so we are safe first and impressive second:**
- **Tier 1 (Core)** = everything the course asks for, kept simple. If only Tier 1 ships, we are complete.
- **Tier 2 (Wow)** = extras. Only start these after your Tier 1 rows are ✅.

**Roles:** Sruthilaya = lead (pipeline, page shell, method) · Reina = main question + critical assessment · Divya = extension + failure analysis.
**Reviews:** Divya reviews Sruthilaya's PR → Sruthilaya reviews Reina's → Reina reviews Divya's.

## What the course requires → where we cover it
| Requirement | Covered by |
|---|---|
| Context for the work | Page intro + report (A5) |
| Technical explanation: method, formulas, architecture | "Inside the model" and "How it learns" panels + report (A5) |
| Assessment: what the paper does and does not establish | "Challenge the paper" section (C-tier below) + report |
| Interactive visualization, runs from a link on anyone's computer | The hosted page (GitHub Pages). `demo.ipynb` stays as a Colab fallback |
| Optional research extension | Corruption panel |

---

# TIER 1: CORE (everyone ships this)

## A. Foundation & training
| What | Who | Status | Notes |
|---|---|---|---|
| Repo, shared settings, results-file format, training script | Sruthilaya | ✅ | `selectivenet/outputs.py` documents the format |
| Web export script + page data format (`export_web.py`) | Sruthilaya | 🟡 | has a flagged `--mock` mode so the page can be built before training ends |
| Smoke test: tiny training run → results files | Sruthilaya | 🟡 | |
| Train **baseline** (confidence rejection) | Reina (planned: Sruthilaya) | ✅ 2026-12-07 | `results/baseline/`, 40 epochs, full-coverage test error 7.75% |
| Train SelectiveNet **c = 0.7** | Sruthilaya | ⬜ | |
| Train SelectiveNet **c = 0.8** | Reina | ✅ 2026-12-06 | 40 epochs, full-coverage test error 7.60%. |
| Train SelectiveNet **c = 0.9** | Divya | 🟡 | running on Colab T4 |

## B. Page panels (all in `docs/`, one panel per person so we don't collide)
| Panel | What the visitor does / sees | Who | Status | Notes |
|---|---|---|---|---|
| B1. Page shell + **Accept/Reject slider** | Move coverage; thousands of images light up (answered) or dim (refused); live coverage and risk; wrong answers ringed red; compare the two methods | Sruthilaya | 🟡 | core of the demo |
| B2. **Inside the model** | Click any image: see what each head computed (class probabilities, selection score, confidence) and each method's decision | Sruthilaya | ⬜ | |
| B3. **Is it better?** | Risk–coverage curves + comparison table with 95% intervals, at matched coverage | Reina | 🟡 | Python side done: `evaluate.py` (all three tables) and `plots.py`. Web panel not started: needs `docs/data/` (CIFAR-10 images) |
| B4. **What messes it up** | Per-class view: which classes get refused, where mistakes slip through, which class pairs get confused | Divya | ⬜ | |
| B5. **Corruption extension** | Slide blur/noise/occlusion; watch confidence, selection score and the decision change | Divya | ⬜ | `shift.py` writes the data |
| B6. **Challenge the paper** | Questions + answers (see C), each backed by a live number or chart | Reina (lead), all write | ⬜ | C1–C3 text drafted in `report/reina_part.md` |

## C. Critical assessment: the questions we must answer
Each question needs: *the skeptic's argument → our evidence (a chart or number from our results) → an honest verdict (including "paper holds" or "paper doesn't hold" or "can't tell")*. No verdict is written before the data is in.

| # | Skeptic's question | Evidence we use | Who | Status |
|---|---|---|---|---|
| C1 | "More training / a bigger model will fix the errors. Why must a model say no at all?" | Remaining error and its images; some images are ambiguous or mislabelled; cost of a wrong answer | Reina | 🟡 evidence drafted (baseline errors); image grid and verdict pending |
| C2 | "Just treat low confidence as a 'no'. Why do we need this paper?" | Confidence rejection **is** the baseline; head-to-head table (B3) | Reina | 🟡 evidence at c = 0.8; verdict waits for c = 0.7 / 0.9 |
| C3 | "Is the improvement real or noise?" | 95% intervals; we trained **one seed** (state it as a limitation) | Reina | 🟡 bootstrap done at c = 0.8; verdict pending |
| C4 | "Is the gain from the abstain head, or just better features?" | The diagnostic column: confidence rejection on SelectiveNet's own predictor | Divya | ⬜ |
| C5 | "It needs a separate model per coverage. Is that practical?" | Trained-vs-calibrated matrix; baseline gives every coverage from one model | Divya | ⬜ |
| C6 | "Refusing isn't free. Who handles the refused images?" | Cost calculator: cost of a wrong answer vs cost of a hand-off → best coverage (live slider) | Sruthilaya | ⬜ |
| C7 | "Can you trust the scores?" | Scores only rank images; they are not probabilities (explain with data) | Sruthilaya | ⬜ |
| C8 | "Does it still work when images get worse?" | Corruption extension (B5) | Divya | ⬜ |

## D. Write-up and presentation (all four roles are covered by the team)
| What | Who | Status |
|---|---|---|
| Context: why abstention matters | Sruthilaya | ⬜ |
| Method: architecture, loss, what the formulas mean | Sruthilaya | ⬜ |
| Assessment of the paper (from section C) | Reina | 🟡 draft in `report/reina_part.md` |
| Results | Reina | 🟡 draft in `report/reina_part.md`; c = 0.7 / 0.9 placeholders |
| Extension + limitations (single seed, 40 vs 300 epochs, smaller network, CIFAR-10 only) | Divya | ⬜ |
| Publish the page (GitHub Pages) and test the link on a fresh computer | Sruthilaya | ⬜ |
| Slides + rehearsal | all | ⬜ |

---

# TIER 2: WOW (stretch, only after your Tier 1 is ✅)
One each, so nobody is blocked and nobody is overloaded.

| What | Who | Status | Notes |
|---|---|---|---|
| **W1. Futuristic polish**: dark "scanner" look, animated transitions, smooth slider | Sruthilaya | ⬜ | |
| **W2. "Watch it learn" live**: the tug-of-war from the explainer running in the browser with sliders for target coverage and λ | Divya | ⬜ | `docs/core.js` already has the maths |
| **W3. "More training?" experiment**: save the baseline at epochs 10/20/40; show the risk–coverage curves still leave a gap and confidence gets over-sure | Reina | ⬜ | answers C1 with data; needs a small change to `train.py` |
| W4. A map of the model's internal features (2-D) coloured by accepted/refused | any | ⬜ | needs `rep` saved |
| W5. Extra seeds for error bars | any | ⬜ | each run is ~15 min |

---

## Pull requests
| PR | Author | Reviewer | Status |
|---|---|---|---|
| Foundation + page shell | Sruthilaya | Divya | ⬜ not opened |
| Results panels (B3) + critique (B6/C1–C3) | Reina | Sruthilaya | 🟡 open, branch `reina-train-c0.8` |
| Failure + corruption panels (B4/B5, C4/C5/C8) | Divya | Reina | ⬜ |

## Open decisions
- Hosting: GitHub Pages serving `docs/` (static, no server). Fallback: `demo.ipynb` on Colab.
- Which SelectiveNet does the corruption extension use? Default 0.9 (the workbook used 0.8).
- Results (`results/`) and weights (`checkpoints/`, ~15 MB each) are committed so nobody has to retrain.
