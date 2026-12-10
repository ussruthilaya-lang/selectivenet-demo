# Results used in the project (frozen)

Every folder here is one trained model. `meta.json` inside each says who ran it (`ran_by`). Rule we followed: **where Reina or Divya ran the same experiment, their runs are used; Sruthilaya's runs are only for experiments the others did not run.** Everything in the paper, poster and demo is computed from these folders by `tools/make_final_report.py`, `selectivenet/export_web.py` and `selectivenet/export_study.py`.

## Final results (all numbers: % of answered test images that are wrong; lower is better)

**Main comparison, 40 epochs, seed 42 (Reina's runs; paper's Table 2).** Difference = SelectiveNet minus confidence, 95% bootstrap over test images.

| Coverage | Confidence | SelectiveNet | Difference |
|---|---|---|---|
| 70% | 0.63 | 0.83 | +0.20 [-0.04, +0.46] (no clear difference) |
| 80% | 1.36 | 2.46 | +1.10 [+0.74, +1.44] |
| 90% | 3.29 | 4.21 | +0.92 [+0.51, +1.36] |

**Five independent comparisons at 90% coverage:** +0.75 (Sruthilaya seed 1), +1.07 (Sruthilaya seed 2), +0.92 (Reina), +1.12 (Divya, with Reina's baseline), +1.07 (Sruthilaya, 300 epochs). All intervals exclude zero.

**Helper-weight sweep, c=0.8 (Reina):** confidence beats g at every alpha (g risk 2.75 / 2.56 / 2.46 / 2.47 for alpha 1.0 / 0.75 / 0.5 / 0.25; confidence 1.66 / 1.30 / 1.36 / 1.21). Removing the helper raises full-coverage error to 9.21% but does not change the verdict.

**Other checks (Sruthilaya):** the gap does not close at 300 epochs; g does not lack training mistakes to learn from (`diagnose/`); g separates damaged from clean images better than confidence in 37 of 48 comparisons over all four damage types (blur and mist: all of them; noise and occlusion on clean-trained models: not), and this replicated on a second seed (`damage_detection.json`); g does not find wrong labels (AUROC 0.840 vs 0.972 for the loss; `label_noise/`).

## Folders

| Ran by | Folder | What | Test error, no refusing | Used in |
|---|---|---|---|---|
| Reina | `baseline_reina2` | Baseline, 40 ep, seed 42 (second run) | 7.66% | Backup, not used in any number |
| Reina | `baseline_srerun` | Baseline, 40 ep, seed 42 | 7.75% | Main table (paper's Table 2), demo, all five 90% comparisons |
| Reina | `selectivenet_c0.7_reina` | SelectiveNet c=0.7 | 7.77% | Main table, demo |
| Reina | `selectivenet_c0.8` | SelectiveNet c=0.8 | 7.60% | Main table, demo, helper-weight sweep (alpha 0.5 row), diagnose |
| Reina | `selectivenet_c0.8_a0.25_reina` | Helper weight alpha=0.25, c=0.8 | 7.67% | Helper-weight sweep |
| Reina | `selectivenet_c0.8_a0.75_reina` | Helper weight alpha=0.75, c=0.8 | 8.10% | Helper-weight sweep |
| Reina | `selectivenet_c0.8_noaux_reina` | Helper off (alpha=1.0), c=0.8 | 9.21% | Helper-weight sweep |
| Reina | `selectivenet_c0.9_reina` | SelectiveNet c=0.9 | 7.47% | Main table, demo, 90% comparison |
| Divya | `selectivenet_c0.9_srerun` | SelectiveNet c=0.9, seed 42 | 7.33% | 90% comparison (with Reina's baseline) |
| Sruthilaya | `baseline_corr_s1` | Baseline trained on damaged images, seed 1 | 9.22% | Damage tests |
| Sruthilaya | `baseline_corr_s2` | Baseline trained on damaged images, seed 2 | 8.73% | Damage tests |
| Sruthilaya | `baseline_ep300_s1` | Baseline, 300 epochs | 6.36% | 300-epoch comparison, diagnose |
| Sruthilaya | `baseline_ln10_dropg_s1` | Baseline retrained without images g flagged | 10.82% | Wrong-label test |
| Sruthilaya | `baseline_ln10_droploss_s1` | Baseline retrained without images the loss flagged | 9.15% | Wrong-label test |
| Sruthilaya | `baseline_ln10_droprand_s1` | Baseline retrained without random images | 11.71% | Wrong-label test |
| Sruthilaya | `baseline_ln10_s1` | Baseline, 10% of labels flipped | 11.08% | Wrong-label test |
| Sruthilaya | `baseline_s1` | Baseline, seed 1 | 7.86% | 90% comparison, damage test, diagnose |
| Sruthilaya | `baseline_s2` | Baseline, seed 2 | 7.34% | 90% comparison |
| Sruthilaya | `selectivenet_c0.9_corr_s1` | SelectiveNet c=0.9 trained on damaged images, seed 1 | 9.23% | Damage tests, diagnose |
| Sruthilaya | `selectivenet_c0.9_corr_s2` | SelectiveNet c=0.9 trained on damaged images, seed 2 | 9.35% | Damage tests |
| Sruthilaya | `selectivenet_c0.9_ep300_s1` | SelectiveNet c=0.9, 300 epochs | 6.67% | 300-epoch comparison, diagnose |
| Sruthilaya | `selectivenet_c0.9_ln10_s1` | SelectiveNet c=0.9, 10% of labels flipped | 11.18% | Wrong-label test |
| Sruthilaya | `selectivenet_c0.9_noaux_s1` | Helper off (alpha=1.0), c=0.9 | 8.24% | Extension tab 'helper off', diagnose |
| Sruthilaya | `selectivenet_c0.9_s1` | SelectiveNet c=0.9, seed 1 | 7.51% | 90% comparison, damage test, diagnose |
| Sruthilaya | `selectivenet_c0.9_s2` | SelectiveNet c=0.9, seed 2 | 7.80% | 90% comparison |

## Other files

| File | What |
|---|---|
| `study/*.npz` | Scores of the Sruthilaya models on clean and damaged images (input to the damage and summary files) |
| `study_summary.csv`, `damage_detection.json`, `lowest_g.json` | Damage tests and the lowest-g look (Sruthilaya) |
| `diagnose/*.json` | Training-mistake check for eight models |
| `label_noise/` | Wrong-label test: scores, the three drop lists, summary |
| `shift.csv`, `strips.npz` | Data for the page's "make it worse" panel, computed from Sruthilaya's first seed-42 runs, which are no longer kept (see below) |
| `seed_check.json` | Input to the frozen peer-review packet only |

## Removed in the cleanup (still in git history, last present at commit 90d9277)

- `baseline`, `selectivenet_c0.7`, `selectivenet_c0.9`: Sruthilaya's seed-42 runs, replaced by Reina's and Divya's runs of the same experiment. Their first-run gap at 90% was +0.48 [0.06, 0.92].
- `selectivenet_c0.8_a0.25`, `_a0.75`, `_noaux`: Sruthilaya's duplicate runs of Reina's helper-weight sweep (same verdict), replaced by the `_reina` folders.
