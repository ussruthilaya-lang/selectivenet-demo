#!/bin/bash
# One time, on a login node. Creates the conda env and installs the package (PyTorch with CUDA 12.1 wheels).
set -e
module load anaconda3/2024.06      # CHECK: see hpc/README.md
conda create -y -n selectivenet python=3.11
source activate selectivenet
pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -e . pytest
python -c "import torch; print('torch', torch.__version__, '| built for CUDA', torch.version.cuda, '(GPU is only visible inside a GPU job)')"
