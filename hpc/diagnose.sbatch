#!/bin/bash
# Evaluation only (no training): how well g and SR rank mistakes on training vs test images. Needs checkpoints/ on the cluster.
#SBATCH --job-name=sel-diag
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/diagnose_%j.out

set -e
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
python -m selectivenet.diagnose
