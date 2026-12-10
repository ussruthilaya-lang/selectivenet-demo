#!/bin/bash
# Round-2 experiment C. Do not submit by hand: use hpc/submit_round2.sh. Index -> model:
#   0 baseline, noisy labels       1 SelectiveNet c0.9, noisy labels                      (stage 1)
#   2 baseline, 10% dropped by g   3 ... by baseline loss   4 ... at random               (stage 2, needs results/label_noise/drop_*.npy)
#SBATCH --job-name=sel-noise
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/noise_%A_%a.out

set -e
cd "${SLURM_SUBMIT_DIR}"
source hpc/env.sh
mkdir -p logs
D=results/label_noise
CONFIGS=(
  "--model baseline --seed 1 --label-noise 0.1"
  "--model selectivenet --coverage 0.9 --seed 1 --label-noise 0.1"
  "--model baseline --seed 1 --label-noise 0.1 --drop-file ${D}/drop_g.npy --drop-name g"
  "--model baseline --seed 1 --label-noise 0.1 --drop-file ${D}/drop_loss.npy --drop-name loss"
  "--model baseline --seed 1 --label-noise 0.1 --drop-file ${D}/drop_rand.npy --drop-name rand"
)
ARGS="${CONFIGS[$SLURM_ARRAY_TASK_ID]}"
echo "task ${SLURM_ARRAY_TASK_ID}: python -m selectivenet.train ${ARGS}"
python -m selectivenet.train ${ARGS} --trainer "${USER}" --num-workers "${SLURM_CPUS_PER_TASK}"
