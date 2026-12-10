#!/bin/bash
# Scores every trained model on the corrupted test images, then writes the tables. Started by submit_study.sh after training succeeds.
#SBATCH --job-name=sel-study
#SBATCH --partition=gpu             # CHECK: same partition as training
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/study_%j.out
# #SBATCH --account=<course account>   # CHECK

set -e
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
python -m selectivenet.study
python -m selectivenet.study_analysis
python -m selectivenet.seed_check
python -m selectivenet.damage_detection
