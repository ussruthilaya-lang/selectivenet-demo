#!/bin/bash
# One task = one model. Submit through hpc/submit_study.sh (it sets --array). Index -> model:
#   0 baseline            1 selectivenet c0.9           2 baseline corrupted      3 selectivenet c0.9 corrupted   4 selectivenet c0.9 no helper (seed 1)
#   5-8 the same four for seed 2 (only with SEED2=1)
#SBATCH --job-name=sel-train
#SBATCH --partition=gpu             # CHECK: or gpu-short if your runs fit its time limit (see `sinfo`)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/train_%A_%a.out
# #SBATCH --account=<course account>   # CHECK: only if your course gave you one

set -e
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
mkdir -p logs

CONFIGS=(
  "--model baseline --seed 1"
  "--model selectivenet --coverage 0.9 --seed 1"
  "--model baseline --seed 1 --augment corrupt"
  "--model selectivenet --coverage 0.9 --seed 1 --augment corrupt"
  "--model selectivenet --coverage 0.9 --seed 1 --alpha 1.0"
  "--model baseline --seed 2"
  "--model selectivenet --coverage 0.9 --seed 2"
  "--model baseline --seed 2 --augment corrupt"
  "--model selectivenet --coverage 0.9 --seed 2 --augment corrupt"
)
ARGS="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
echo "task ${SLURM_ARRAY_TASK_ID}: python -m selectivenet.train ${ARGS}"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -m selectivenet.train ${ARGS} --trainer "${USER}" --num-workers "${SLURM_CPUS_PER_TASK}"
