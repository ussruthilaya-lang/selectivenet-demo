#!/bin/bash
# Round 2 (see STUDY_PROTOCOL.md, addendum). Run from the repo root on the login node:   bash hpc/submit_round2.sh
#   A  seed-2 models -> scored on corrupted images (damage-detection replication)
#   C  label noise: train 2 models -> score -> train 3 filtered baselines -> analyse
# Everything is chained with dependencies; nothing needs watching between steps.
set -e
mkdir -p logs

a=$(sbatch --parsable --array=5-8 hpc/train_array.sbatch)               # seed 2: baseline, SN, baseline corr, SN corr
a2=$(sbatch --parsable --dependency=afterok:${a} hpc/study_eval.sbatch)
echo "A: training ${a} -> scoring ${a2}"

c1=$(sbatch --parsable --array=0-1 hpc/label_noise_train.sbatch)
c2=$(sbatch --parsable --dependency=afterok:${c1} hpc/label_noise_step.sbatch score)
c3=$(sbatch --parsable --dependency=afterok:${c2} --array=2-4 hpc/label_noise_train.sbatch)
c4=$(sbatch --parsable --dependency=afterok:${c3} hpc/label_noise_step.sbatch analyse)
echo "C: noisy training ${c1} -> score ${c2} -> filtered training ${c3} -> analyse ${c4}"
echo "watch: squeue -u \$USER     logs/"
