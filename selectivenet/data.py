"""CIFAR-10 loading: 45k train (augmented), 5k calibration (plain), 10k test (plain, NOT shuffled)."""
import numpy as np
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Subset

from .config import DATA_DIR, MEAN, NOISE_SEED, STD, SPLIT_SEED, VAL_SIZE


def noisy_labels(rate, targets, seed=NOISE_SEED, n_classes=10):
    """Flip exactly round(rate * n) labels to a different class chosen uniformly. Returns (labels, flipped mask)."""
    y = np.array(targets).copy()
    flipped = np.zeros(len(y), bool)
    if rate:
        pick = np.random.RandomState(seed).permutation(len(y))[: int(round(rate * len(y)))]
        shift = np.random.RandomState(seed + 1).randint(1, n_classes, len(pick))
        y[pick] = (y[pick] + shift) % n_classes
        flipped[pick] = True
    return y, flipped


def load_train_plain(label_noise=0.0, batch_size=500, num_workers=2, data_dir=DATA_DIR, return_raw=False):
    """The 45k training images WITHOUT augmentation, in fixed order, with the (possibly noisy) labels the models were trained on.
    Returns loader, global indices, labels, flipped mask (and the raw uint8 images if return_raw)."""
    ds = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=True,
                                      transform=T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)]))
    y, flipped = noisy_labels(label_noise, ds.targets)
    ds.targets = y.tolist()
    idx = np.random.RandomState(SPLIT_SEED).permutation(len(ds))[VAL_SIZE:]
    idx = np.sort(idx)
    loader = DataLoader(Subset(ds, idx), batch_size=batch_size, shuffle=False, num_workers=num_workers)
    out = (loader, idx, y[idx], flipped[idx])
    return out + (ds.data[idx],) if return_raw else out


def load_cifar10(val_size=VAL_SIZE, batch_size=128, num_workers=2, data_dir=DATA_DIR,
                 train_subset=None, pin_memory=False, label_noise=0.0, drop_idx=None):
    """
    Build train / calibration / test loaders.

    The split is a fixed permutation (SPLIT_SEED) so every teammate calibrates on the same 5,000 images.
    The test loader is not shuffled: output i corresponds to test_set.data[i].

    Args:
        train_subset: if set, keep only this many training images (smoke tests only).
        label_noise: flip this share of the TRAINING labels (validation labels stay clean).
        drop_idx: global CIFAR-10 training indices to leave out of training (label-noise experiment).

    Returns:
        train_loader, val_loader, test_loader, test_set
    """
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(MEAN, STD)])

    train_aug = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=True, transform=train_tf)
    train_plain = torchvision.datasets.CIFAR10(str(data_dir), train=True, download=False, transform=test_tf)
    test_set = torchvision.datasets.CIFAR10(str(data_dir), train=False, download=True, transform=test_tf)

    if label_noise:
        train_aug.targets = noisy_labels(label_noise, train_aug.targets)[0].tolist()   # train_plain (validation) keeps clean labels
    perm = np.random.RandomState(SPLIT_SEED).permutation(len(train_aug))
    val_idx, train_idx = perm[:val_size], perm[val_size:]
    if drop_idx is not None:
        train_idx = np.setdiff1d(train_idx, drop_idx)
    if train_subset:
        train_idx = train_idx[:train_subset]

    train_loader = DataLoader(Subset(train_aug, train_idx), batch_size=batch_size, shuffle=True,
                              drop_last=True, num_workers=num_workers, pin_memory=pin_memory)
    val_loader = DataLoader(Subset(train_plain, val_idx), batch_size=512, shuffle=False,
                            num_workers=num_workers, pin_memory=pin_memory)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False,
                             num_workers=num_workers, pin_memory=pin_memory)
    return train_loader, val_loader, test_loader, test_set


def load_test_images(data_dir=DATA_DIR):
    """Raw test images for display: (uint8 array (10000,32,32,3), int labels (10000,), class names)."""
    ds = torchvision.datasets.CIFAR10(str(data_dir), train=False, download=True)
    return ds.data, np.array(ds.targets), ds.classes
