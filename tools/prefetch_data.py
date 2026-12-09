"""Download CIFAR-10 into data/ (run once on a login node: compute nodes often have no internet).
    python tools/prefetch_data.py
"""
import torchvision

from selectivenet.config import DATA_DIR

for train in (True, False):
    torchvision.datasets.CIFAR10(str(DATA_DIR), train=train, download=True)
print("CIFAR-10 ready in", DATA_DIR)
