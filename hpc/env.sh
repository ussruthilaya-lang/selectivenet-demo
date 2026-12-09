# Sourced by every job (and by you on the login node). Modules are loaded inside jobs, as the NURC docs recommend.
# CHECK: names from the NURC docs example; confirm with `module avail anaconda` and `module avail cuda`.
module load anaconda3/2024.06
module load cuda/12.1.1
source activate selectivenet
export PYTHONUNBUFFERED=1
