#!/bin/bash
# Run from the repo root on the login node:   bash hpc/submit_long.sh
# Trains the two 300-epoch models, then re-scores EVERY model (the earlier five included) so the tables cover all of them.
set -e
mkdir -p logs
train=$(sbatch --parsable --array=0-1 hpc/train_long.sbatch)
echo "300-epoch training: job ${train} (2 tasks)"
study=$(sbatch --parsable --dependency=afterok:${train} hpc/study_eval.sbatch)
echo "scoring job:        job ${study} (starts after both succeed)"
