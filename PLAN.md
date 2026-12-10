# Project Plan & Status

One file for plan and status: each planned item has its status beside it. Edit only your own rows (avoids merge conflicts).
**Status:** ⬜ not started · 🟡 in progress · ✅ done · 🔴 blocked (say why in Notes). Put the date when you finish something.

## The plan in one paragraph
We run this like a conference session, the same way we did the paper presentations: **one person sets the context, one opens up the paper's internals, one runs the demo, and all three act as critics**.
The deliverable is a hosted web page where each of us builds the panels for our own role, so the demo itself carries the explanation *and* the critique.
Training stays in notebooks/Colab. The page only loads saved results, so it needs no GPU and runs from a link on anyone's computer.

## Roles (all four roles from the course are covered)
| Role | Person | What this person stands for | Builds in the demo | Python side |
|---|---|---|---|---|
| **Context / Historian** | Reina | The paper's place in time (timeline) and the main question: why it matters | **P0** Context & timeline · **P3** Is it better? | `evaluate.comparison_table`, `plots.py`, `metrics.py` review |
| **Paper internals / Method** | Divya | How the paper actually works: architecture, loss, gradient, calibration | **P2** Inside the model · **P7** How it learns (live) | `evaluate.calibration_table`, `evaluate.trained_vs_calibrated_matrix` |
| **Demoer** | Sruthilaya | Running the demo end to end; the numbers are right and the link works | **P1** The decision (slider) · **P4** What messes it up · shell, export, deploy | pipeline, `export_web.py`, tests |
| **Critic** (shared) | **everyone** | Challenging the paper: what it does and does **not** establish | One critique block each (**P6**), 3 questions each | uses evidence from own panels |

Each person also trains one model (Colab): baseline + c=0.7 Sruthilaya · c=0.8 Reina · c=0.9 Divya.
**Reviews:** Divya reviews Sruthilaya's PR → Sruthilaya reviews Reina's → Reina reviews Divya's.

## What the course requires → where we cover it
| Requirement (from the project instructions) | Role | Covered by |
|---|---|---|
| **Context** for the work | Reina | P0 + report section |
| **Technical explanation**: method, key formulas, architecture and what they mean | Divya | P2, P7 + report section |
| **Assessment**: what the paper does and does not establish | all (Critic) | P6 (three critique blocks) + report section |
| **Interactive visualization** of the central idea: accurate, informative, reader changes something and sees what happens, link runs from a fresh session | Sruthilaya | P1 slider, P7 live learner, P2 click-to-inspect; GitHub Pages link tested on another computer |
| Optional: research extension | Sruthilaya | P5 corruptions (Tier 2) |
| Success measure: reader understands the topic better afterwards | all | Plain-language wording, a "what to notice" line under each panel, and teammates cross-testing each other's panels (A8) |
| In-class presentation, team plays all four roles | all | Conference-style: Reina opens, Divya goes inside, Sruthilaya demos, all three give verdicts |

## Page layout (reading order; each panel is one file in `docs/panels/`, one owner)
`P0 Context` → `P1 The decision` → `P2 Inside the model` → `P7 How it learns` → `P3 Is it better?` → `P4 What messes it up` → `P6 Challenging the paper (3 blocks)` → `P5 Extension`

---

# TIER 1: CORE (everyone ships this; this alone is a complete project)

## A. Foundation & training
| What | Who | Status | Notes |
|---|---|---|---|
| Repo, shared settings, results-file format, training script | Sruthilaya | ✅ | `selectivenet/outputs.py` documents the format |
| Web export (`export_web.py`); mock mode for parallel work | Sruthilaya | ✅ | real → `docs/data/` (committed); mock → `docs/data-mock/` (ignored) |
| Smoke test: training → results files → export | Sruthilaya | ✅ 2026-12-09 | real runs done on Colab and on the Northeastern cluster (`hpc/`); 24 tests pass |
| Train **baseline** (confidence rejection) | Sruthilaya (Reina also trained one) | ✅ | `results/baseline/` is Sruthilaya's Colab run (7.96% test error); Reina's runs (7.75%, 7.66%) are `baseline_srerun` and `baseline_reina2` |
| Train SelectiveNet **c = 0.7** | Sruthilaya | ✅ | `results/selectivenet_c0.7/`; Reina's c=0.7 run is `selectivenet_c0.7_reina` |
| Train SelectiveNet **c = 0.8** | Reina | ✅ | 7.60% test error; `results/selectivenet_c0.8/` |
| Train SelectiveNet **c = 0.9** | Divya (Sruthilaya also trained one) | ✅ | `results/selectivenet_c0.9/` is Sruthilaya's Colab run (7.41%); Divya's run (7.33%) is `selectivenet_c0.9_srerun`; Reina's is `selectivenet_c0.9_reina` |
| A7. Accuracy check: numbers shown on the page equal the Python metrics (test) | Sruthilaya | ✅ 2026-12-09 | tests pass; `export_web` and `export_study` regenerated from `results/` give files identical to the committed `docs/data/`; the Extension tab computes every number from `study.json` |
| A8. Link check, what the TA will do: open the live link in a private/incognito window, then on a second device or a teammate's laptop (no installs, no sign-in); every panel loads, no MOCK banner, sliders respond, works on phone width | Sruthilaya | ⬜ | do after every deploy |
| A9. Cross-read: each person opens the page cold and, for the two panels they did NOT build, checks each says what to notice in plain words and the numbers look sane; fix or report in the PR | all | ⬜ | replaces an outside tester |

## P0 · Context & timeline: Reina (Historian)
*Goal: a reader knows where this paper sits and why the question matters, before any math.*
| What | Status | Notes |
|---|---|---|
| Timeline of the idea: Chow 1957 (reject option) → El-Yaniv & Wiener 2010 (selective classification) → Geifman & El-Yaniv 2017 (Softmax Response) → **SelectiveNet 2019** → later work | 🟡 drafted by Sruthilaya; Reina to review/edit | find and **verify** 2–3 later papers that build on or challenge it; cite exactly. The abstract's 2026 "Yes-Man Syndrome" (abstention in robot agents) is a ready example |
| The main question in plain words and why it matters (safety-critical vision) | 🟡 drafted by Sruthilaya; Reina to review/edit | |
| `docs/panels/b0_context.js` | 🟡 drafted by Sruthilaya; Reina to review/edit | static content + simple interactive timeline |

## P1 · The decision: Sruthilaya (Demoer)
| What | Status | Notes |
|---|---|---|
| Page shell + coverage slider, compare mode, hover and click | ✅ 2026-12-09 | real data; checked in headless Chrome; cats-and-dogs focus added |
| P4 What messes it up: per-class refusal rates, where mistakes slip through, confused class pairs | ✅ real data | |

## P2 · Inside the model & P7 · How it learns: Divya (Internals)
*Goal: the technical explanation is something you can touch, not just read.*
| What | Status | Notes |
|---|---|---|
| P2 Inside the model: an inspector beside the P1 grid (hover to preview, click to pin): f / g scores and decisions for one image | ✅ reviewed by Divya | extended: per-image loss vs cutoff ℓ*. Seeded by Sruthilaya in `b2_inside.js`; **Divya owns and extends it** (e.g. show the loss terms). It renders into the right-hand column of P1, so keep it compact, no page jumps |
| P7 How it learns (live): the tug-of-war in the browser: sliders for target coverage and λ, see each image's selection score move and the loss threshold ℓ* | ✅ reviewed by Divya | maths already in `docs/core.js` (`tugStep`, verified against finite differences); port visuals from explainer.ipynb cell 20 |
| Python: `calibration_table`, `trained_vs_calibrated_matrix` | ✅ reviewed by Divya (baseline optional, SR row added) | evidence for C4, C5 |

## P3 · Is it better?: Reina
| What | Status | Notes |
|---|---|---|
| Risk–coverage curves + comparison table with 95% intervals | 🟡 drafted by Sruthilaya; Reina to review/edit | `docs/panels/b3_better.js`; same numbers as `evaluate.comparison_table` |
| Python: `comparison_table`, `plots.py` (curves, difficult-examples grid), `metrics.py` review | ✅ implemented by Reina (her `evaluate.py` and `plots.py` replace Sruthilaya's drafts) | report draft in `report/reina_part.md` |

## P6 · Challenging the paper: the Critic role, shared
Every question is answered as: **the skeptic's argument → our evidence (a live chart or number) → an honest verdict** ("paper holds", "doesn't hold" or "can't tell" are all valid). No verdict is written before the data is in.
Each person builds their own block in their own file, so we cannot collide; the three blocks sit together on the page.

| # | Skeptic's question | Evidence | Block / owner | Status |
|---|---|---|---|---|
| C1 | "More training / a bigger model fixes errors. Why must a model say no at all?" | Remaining error and its images (ambiguous, mislabelled); cost of a wrong answer | Reina · `b6_reina.js` | 🟡 drafted by Sruthilaya; Reina to review/edit |
| C2 | "Just treat low confidence as a 'no'. Why do we need this paper?" | Confidence rejection **is** the baseline; head-to-head (P3) | Reina | 🟡 drafted by Sruthilaya; Reina to review/edit |
| C6 | "Refusing isn't free. Who handles the refused images?" | Cost calculator: cost of wrong answer vs hand-off → best coverage (live slider) | Reina | 🟡 drafted by Sruthilaya; Reina to review/edit |
| C4 | "Is the gain from the abstain head or just better features?" | Confidence rejection on SelectiveNet's own predictor | Divya · `b6_divya.js` | ✅ reviewed by Divya; real data: g head worse than confidence on SelectiveNet's own f (doesn't hold); recheck when c=0.7 is in |
| C5 | "It needs one model per coverage. Practical?" | Trained-vs-calibrated matrix; baseline gives all coverages from one model | Divya | ✅ reviewed by Divya; real data: baseline beats every SelectiveNet (doesn't hold); recheck when c=0.7 is in |
| C7 | "Can you trust the scores?" | The scores only rank images; they are not probabilities (show with data); does the λ-penalty really hit the target coverage? | Divya | ✅ reviewed by Divya; real data: g ≥ 0.5 overshoots by 2-3 points (calibration fixes it); scores are not probabilities (worst range off 32 points); recheck when c=0.7 is in |
| C3 | "Is the improvement real or noise?" | 95% intervals; five independent comparisons at 90% coverage (seeds 1 and 2, a 300-epoch run, Reina's and Divya's seed-42 runs): SelectiveNet worse in all | Sruthilaya · `b6_sruthi.js` | ✅ real data; intervals cover test images only, stated |
| C8 | "Does it hold when images get worse?" | Corruption extension (P5, Tier 2), `study.json` | Sruthilaya | ✅ real data; no stable ordering under noise (three runs), g notices blur and mist better |
| C9 | "Is our reproduction faithful?" | Differences from the paper (40 vs 300 epochs, smaller network, CIFAR-10 only); the 300-epoch run did not close the gap | Sruthilaya | ✅ real data |

A joint closing verdict (what the paper establishes, what it doesn't) is written by all three after the blocks are done: ⬜

## D. Report & presentation (conference style)
| What | Who | Status |
|---|---|---|
| Report: context & timeline | Reina | 🟡 in the Overleaf paper (Reina's draft); owners to confirm their parts |
| Report: method, formulas, architecture in plain words | Divya | 🟡 in the Overleaf paper (Reina's draft); owners to confirm their parts |
| Report: demo walkthrough + setup + limitations | Sruthilaya | 🟡 `report/final_report.md` (generated from results) and `report/overleaf_sections.tex` (Abstract, Discussion, Conclusion drafts) |
| Report: assessment (each own questions) + joint verdict | all | 🟡 Overleaf Results written; Abstract, Discussion and Conclusion drafted in `report/overleaf_sections.tex`, to be read by all three |
| Poster | Divya | ✅ 2026-12-09 (`poster/`, from `divya-poster`); QR code waits for the live link |
| Publish page (GitHub Pages) and put the link in the report | Sruthilaya | ⬜ |
| Slides: Reina opens (context & question) → Divya (inside the paper) → Sruthilaya (live demo) → all three critique verdicts | all | ⬜ |
| One full rehearsal | all | ⬜ |

---

# TIER 2: WOW (only after your Tier 1 rows are ✅)
One each, so nobody is blocked or overloaded. The research extension is optional in the rubric, so it lives here.

| What | Who | Status | Notes |
|---|---|---|---|
| **W1. Futuristic polish**: animated transitions, smooth sliders, consistent look across all panels | Sruthilaya | ⬜ | |
| **P5. Extension: corruptions**: blur, noise, occlusion; watch scores and decisions change (supports C8) | Sruthilaya | ✅ 2026-12-09 real results; study tab added (damaged-image training, mist held out, damage detection) | `corruptions.py`, `shift.py`, `b5_corruption.js` |
| **W3. "More training?" experiment**: save baseline at epochs 10/20/40; do the curves still leave a gap, does confidence get over-sure? | Reina | ⬜ | partly answered by the 300-epoch run (the gap stays); the 10/20/40 version was not run |
| **W4. Map of the model's internal features** (2-D) coloured by accepted/refused | Divya | ⬜ | needs `rep` saved |
| W5. Extra seeds for error bars | any | ✅ 2026-12-09 | seeds 1 and 2, a 300-epoch run, and teammates' reruns; upgrades C3 |
| W6. "Predict before you reveal" prompts in the demo | any | ⬜ | helps the "reader understands better" measure |

---

## Start here (before real results exist)
You do **not** have to wait for training. Everything runs on synthetic stand-in data in the exact format real results will have:
```bash
pip install -r requirements.txt && pip install -e .
python -m selectivenet.export_web --mock --mock-results     # makes docs/data-mock/ and results-mock/ (both git-ignored)
python -m http.server -d docs 8000                          # open http://localhost:8000 (red MOCK banner = synthetic)
```
- **Python code** (`evaluate.py`, `plots.py`, `shift.py`): develop against `outputs.load_all("results-mock")`; when real results land in `results/`, drop the argument.
- **Page panels** (`docs/panels/`): edit only your own file; the `ctx` API is documented at the top of `docs/app.js`.
- Mock numbers are random: **never quote them** and never commit `docs/data-mock/` or `results-mock/`.

## Pull requests
| PR | Author | Reviewer | Status |
|---|---|---|---|
| Foundation + page shell + roles handoff | Sruthilaya | Divya | ⬜ not opened |
| P0, P3, critique block (C1, C2, C6) | Reina | Sruthilaya | ⬜ |
| P2, P7, critique block (C4, C5, C7) | Divya | Reina | ⬜ |

## Open decisions
- Hosting: GitHub Pages serving `docs/`. Fallback: `demo.ipynb` on Colab.
- Results (`results/`) and weights (`checkpoints/`, ~15 MB each) are committed so nobody has to retrain.
- Corruption extension (Tier 2) will use the c=0.9 model by default.
