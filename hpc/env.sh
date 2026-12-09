# Sourced by every job (and by you on the login node). Modules are loaded inside jobs, as the NURC docs recommend.
# The anaconda module already ships PyTorch (2.8.0, CUDA 12.8 build when checked), so nothing is installed.
# CHECK: module name from the NURC docs example; confirm with `module avail anaconda`.
module load anaconda3/2024.06
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd):$PYTHONPATH"     # the repo, so `python -m selectivenet...` works anywhere
export PYTHONUNBUFFERED=1
