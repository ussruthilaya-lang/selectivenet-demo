# Pending items (as of 2026-12-09)

Tick as you go. Owners in brackets. Deadlines are unknown; ask the instructor and write them in the "Deadlines" box at the bottom.
Per-item status for the whole project is in [PLAN.md](PLAN.md); this file is only what is still open.

## 1. Paper (Overleaf)

**Paper is due Monday (2026-12-14). Do these edits before then.** Still to change in Overleaf: abstract ("todo"), Section 5.1 variation paragraph, Section 5.4 (whole), Table 7, Discussion, Limitations, author block/emails, Feng et al. reference, links. Also soften two sentences: 5.2 "g imitates the confidence of f from few failures" and the end of 5.3 (vehicle classes / starvation).

Text to paste is in [`report/overleaf_sections.tex`](report/overleaf_sections.tex). Every number in it comes from `results/`.

**Paste in**
- [ ] [Reina] Abstract (`sections/abstract.tex`)
- [ ] [Reina] Discussion (`sections/discussion.tex`)
- [ ] [Reina] Conclusion & Limitations (`sections/conclusion.tex`)
- [ ] [Reina] New subsection "Further checks" at the end of Results (300 epochs and seeds, training mistakes, damaged images, wrong labels)
- [ ] [Reina] Table 7 (training-mistakes check), at the end of `overleaf_sections.tex`; label `tab:diagnose`

**Corrections to existing text** (six blocks at the end of the file; they were revised after Reina's runs arrived)
- [ ] Re-check correction 5 (run-to-run variation): the wording changed, now five baselines and five c=0.9 SelectiveNets
- [ ] Re-check the abstract: "six comparisons" at 90% coverage, 0.5 to 1.1 points
- [ ] Corrections 1–4 and 6 (Section 4 "fixed before any result", the "direct test" sentence in 5.2, Table 1 rows, the α sweep caution, the 70% coverage wording)

**Check against results**
- [ ] [Reina] Tables 2, 3, 4 reproduce from the committed `_reina` runs (verified on 2026-12-09: Table 2, 3 and 4 match exactly). Re-verify if any table changes.
- [ ] Section 5.1 says "second baseline differs by at most about 0.1 points": true for 70% and 80%, but the spread across all five baselines is 0.31 at 90% (see correction 5)

**Fill in**
- [ ] Author names and emails (title block in the main `.tex`)
- [ ] "Who did what" (poster header and paper "Contributions" paragraph are drafted: each person confirm their line)
- [ ] Reference for "Feng et al., ICLR 2023" if the paper cites it (it is on the poster, not in the reference list)
- [ ] Decide whether to add a fourth question to the Introduction (longer training, seeds, damaged images)
- [ ] Add links: code repository and the live demo (once GitHub Pages is on)

**Read-through**
- [ ] All three: read the Discussion and Conclusion for tone and for claims you do not agree with
- [ ] Section 5.3/5.4 labels: anything added after the results were seen is marked "exploratory"
- [ ] Compile, check every `\ref` and table/figure number, and the page limit (unknown)

## 2. Demo page (GitHub Pages)
- [ ] [Sruthilaya] Enable Pages: repo Settings → Pages → Branch `main`, folder `/docs`
- [ ] [Sruthilaya] Open the live link in a private window: every panel loads, no MOCK banner, sliders respond (A8)
- [ ] [Sruthilaya] Phone width and a second device (A8)
- [ ] [All] Cross-read: each person opens the page cold and reads the panels they did not build (A9)
- [ ] [Reina] Review the panels drafted for her (`b0_abstract.js`, `b3_better.js`, `b6_reina.js`)
- [ ] Put the live link in the paper and on the poster

## 3. Poster ([Divya]; in `poster/`)
- [ ] QR code for the live demo (needs the Pages link)
- [ ] Reference "Feng et al., ICLR 2023": keep it consistent with the paper
- [ ] Optional: a small "Beyond the paper" box with the two exploratory findings (g notices blur and mist; g does not find wrong labels). Only if Divya agrees
- [ ] Print check at 36 x 24 in

## 4. Slides and presentation
- [ ] Slides: none exist yet. Plan in PLAN.md: Reina opens, Divya goes inside the paper, Sruthilaya runs the demo, all three give verdicts
- [ ] Decide the format and length (needs the instructor's requirement)
- [ ] One full rehearsal with the live demo, on the presentation machine
- [ ] Backup if the link fails: `demo.ipynb` on Colab, and screenshots

## 5. Repo and process
- [ ] [Sruthilaya] Commit and push anything uncommitted: `git status`
- [ ] Peer-review packet (`report/review_report.md`) is frozen: do not edit
- [ ] Delete `handoff.zip` if not needed (git-ignored, 6 MB)
- [ ] PLAN.md: the "Pull requests" table is stale (not opened); decide whether to update it
- [ ] W3 ("More training?" at 10/20/40 epochs) was not run; the 300-epoch run partly answers it

## Deadlines (fill in)
- Paper: ____   Page: ____   Poster: ____   Slides: ____   Presentation date: ____

## 6. Delete after the demo is frozen and deployed (decided: keep for now)
- [ ] `docs/panels/b7_learns.js`, `parked/` (not loaded)
- [ ] `checkpoints/selectivenet_c0.8.pt` (13 MB, Reina's weights; ask her first)
- [ ] Panels no longer loaded after the tab rebuild: `b1_slider.js`, `b1h_highlights.js`, `b3_paper.js`, `b3_better.js`, `b4_failures.js`, `b6_reina.js`, `b6_divya.js`, `b6_sruthi.js` (Reina and Divya own `b6_reina.js`, `b6_divya.js`, `b3_better.js`, tell them first)
- [ ] `report/divya_part.md`, `notebooks/train_reina_colab.ipynb` (teammates' call)
- [ ] `hpc/alpha_sweep.sbatch`, `hpc/train_long.sbatch`, `hpc/submit_long.sh`, `tools/extract_handoff.py` (update `hpc/README.md` if removed)
- Keep: the frozen peer-review packet in `report/`, `data/`, mock folders, `explainer.ipynb`, `demo.ipynb`
