#!/bin/bash
# One time. Checks that the anaconda module has what we need and installs only what is missing (into ~/.local, small).
set -e
source "$(dirname "$0")/env.sh"
python - <<'PY'
import importlib, subprocess, sys
need = ["torch", "torchvision", "numpy", "tqdm", "PIL"]     # all the study needs; pandas/matplotlib are only for plots and are NOT touched
missing = []
for m in need:
    try:
        importlib.import_module(m)
    except ImportError:
        missing.append({"PIL": "pillow"}.get(m, m))
if missing:
    print("installing:", missing)
    # torchvision must match the installed torch, so let pip pick the build that goes with it
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--user", *missing])
import torch
print("torch", torch.__version__, "| built for CUDA", torch.version.cuda, "(the GPU is only visible inside a GPU job)")
PY
