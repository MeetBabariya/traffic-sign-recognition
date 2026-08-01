"""GTSRB data loading via torchvision, with train-time augmentation."""
from pathlib import Path

import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import GTSRB

from .model import IMG_SIZE, MEAN, STD

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

_train_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.RandomRotation(12),
    T.ColorJitter(brightness=0.25, contrast=0.25),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])

_eval_tf = T.Compose([
    T.Resize((IMG_SIZE, IMG_SIZE)),
    T.ToTensor(),
    T.Normalize(MEAN, STD),
])


def get_loaders(batch_size: int = 128, num_workers: int = 2):
    """Return (train_loader, test_loader), downloading GTSRB on first run."""
    DATA_DIR.mkdir(exist_ok=True)
    train_ds = GTSRB(root=str(DATA_DIR), split="train", download=True, transform=_train_tf)
    test_ds = GTSRB(root=str(DATA_DIR), split="test", download=True, transform=_eval_tf)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader
