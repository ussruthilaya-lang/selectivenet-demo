#!/bin/bash
# Run from the repo root on the login node:   bash hpc/submit_study.sh        (SEED2=1 adds the second seed)
set -e
mkdir -p logs
LAST=4; [ "${SEED2:-0}" = "1" ] && LAST=8
train=$(sbatch --parsable --array=0-${LAST} hpc/train_array.sbatch)
echo "training array: job ${train} (tasks 0-${LAST})"
study=$(sbatch --parsable --dependency=afterok:${train} hpc/study_eval.sbatch)
echo "scoring job:    job ${study} (starts after every training task succeeds)"
echo "watch with: squeue -u \$USER     logs in logs/"
