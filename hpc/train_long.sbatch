#!/bin/bash
# The budget test: does SelectiveNet catch up with the paper's much longer training? Same seed (1) and settings as the 40-epoch pair,
# only --epochs 300. Index 0 = baseline, 1 = SelectiveNet c0.9. Tags: baseline_ep300_s1, selectivenet_c0.9_ep300_s1.
#SBATCH --job-name=sel-long
#SBATCH --partition=gpu             # CHECK: same partition as before
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=04:00:00             # 300 epochs: about 35-70 min on a V100 node, up to ~3 h on a slow one. CHECK that `sinfo` allows 4 h on this partition.
#SBATCH --output=logs/long_%A_%a.out

set -e
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
mkdir -p logs
CONFIGS=(
  "--model baseline --seed 1 --epochs 300"
  "--model selectivenet --coverage 0.9 --seed 1 --epochs 300"
)
ARGS="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
echo "task ${SLURM_ARRAY_TASK_ID}: python -m selectivenet.train ${ARGS}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m selectivenet.train ${ARGS} --trainer "${USER}" --num-workers "${SLURM_CPUS_PER_TASK}"
