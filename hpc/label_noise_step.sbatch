#!/bin/bash
# Runs `python -m selectivenet.label_noise <score|analyse>` (argument 1). Started by hpc/submit_round2.sh.
#SBATCH --job-name=sel-noise-step
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/noise_step_%j.out

set -e
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
python -m selectivenet.label_noise "$1"
