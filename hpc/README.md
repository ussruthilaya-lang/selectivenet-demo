# Running the study on the Northeastern Explorer cluster (SLURM)

Written from the [NURC docs](https://rc-docs.northeastern.edu/en/explorer-main/gpus/accessinggpus.html). Check the lines marked CHECK against
`module avail` / `sinfo` / your course's instructions, because module names, partitions and limits change.

## One time (login node)
```bash
git clone https://github.com/ussruthilaya-lang/selectivenet-demo.git && cd selectivenet-demo
bash hpc/setup_env.sh              # checks the anaconda module has PyTorch and what we need (installs only what is missing)
source hpc/env.sh                  # loads modules + activates the env (the sbatch jobs do this themselves)
python tools/prefetch_data.py      # downloads CIFAR-10 (compute nodes may not have internet)
python -m pytest -q                # optional, 30 s on CPU
```

## Run the study
```bash
bash hpc/submit_study.sh           # core: 5 models, seed 1  (one GPU job each, run in parallel)
SEED2=1 bash hpc/submit_study.sh   # also seed 2: 9 models
squeue -u $USER                    # watch; logs go to logs/
```
It submits two things: a job array (one model per task) and a scoring job that starts only after every training task succeeded
(`--dependency=afterok`). The scoring job writes `results/study/*.npz`, `results/study_summary.csv`, `results/seed_check.json` and
prints the tables into `logs/study_<jobid>.out`.

## Bring the results home (run on your PC, in the repo folder)
```bash
rsync -av <user>@login.explorer.northeastern.edu:~/selectivenet-demo/results/ results/
```
Only `results/` is needed for the page and the report. Model files stay in `checkpoints/` on the cluster
(about 14 MB each; copy them too if you want them: `rsync -av <cluster>:~/selectivenet-demo/checkpoints/ checkpoints/`).
They are in `.gitignore`, so `git add -A` will not pick them up.

## If something fails
- A failed training task does not stop the others, but the scoring job will not start. Fix it, rerun that task alone with
  `sbatch --array=<index> hpc/train_array.sbatch`, then `sbatch hpc/study_eval.sbatch`.
- `train.py` skips a model whose checkpoint already exists, so resubmitting never repeats finished work (use `--force` to retrain).
- Time per model is about 12 min on a T4, much less on an A100/H200. The job asks for 2 h to be safe.
