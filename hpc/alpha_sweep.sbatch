#!/bin/bash
# Reina's Experiment 2 (helper weight), c=0.8, default seed. Submit: sbatch --array=0-2 hpc/alpha_sweep.sbatch
#   0 alpha 1.0 (no helper)   1 alpha 0.75   2 alpha 0.25
#SBATCH --job-name=sel-alpha
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/alpha_%A_%a.out

set -e
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
mkdir -p logs
ALPHAS=(1.0 0.75 0.25)
A="${ALPHAS[$SLURM_ARRAY_TASK_ID]}"
echo "task ${SLURM_ARRAY_TASK_ID}: alpha ${A}"
python -m selectivenet.train --model selectivenet --coverage 0.8 --alpha "${A}" --trainer "Reina" --num-workers "${SLURM_CPUS_PER_TASK}"
