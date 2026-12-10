import json
import random
import shutil
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import ImageFolder

from src import data

# Your imports go here.
from src.trainer import MetricTrainer


def seed_everything(seed: int = 42) -> None:
    """Does what the name says it does."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


seed_everything(42)

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print(f"Using device: {device}")

# Project-relative paths (adjust if your notebook sits inside a notebooks/ subfolder)
DATA_ROOT = Path("../data/faces")
TRAIN_DIR = DATA_ROOT / "train"
VAL_DIR = DATA_ROOT / "val"
CLEAN_TRAIN_DIR = DATA_ROOT / "clean_train"
CLEAN_VAL_DIR = DATA_ROOT / "clean_val"
CHECKPOINT_DIR = Path("../checkpoints")  # Fill me please
RESULT_DST = Path("../results")
K = 5
CHECKPOINT_DIR.mkdir(exist_ok=True)
CLEAN_VAL_DIR.mkdir(exist_ok=True)
CLEAN_TRAIN_DIR.mkdir(exist_ok=True)


def make_clean_data(src, dst):
    """Copies items that satisfy the condition to a safe place."""
    for directory in src.iterdir():
        if directory.is_dir() and len(list(directory.iterdir())) >= K:
            shutil.copytree(directory, dst / directory.name, dirs_exist_ok=True)


make_clean_data(TRAIN_DIR, CLEAN_TRAIN_DIR)
make_clean_data(VAL_DIR, CLEAN_VAL_DIR)

train_ds = ImageFolder(root=CLEAN_TRAIN_DIR, transform=data.get_train_transforms())
val_ds = ImageFolder(root=CLEAN_VAL_DIR, transform=data.get_eval_transforms())

print(len(train_ds))  # check if dataset has sensible number of images
print(len(train_ds.classes))  # check if there is a sensible number of classes
print(Counter(train_ds.targets))
img, label = train_ds[0]
print(img.shape)
print(img.dtype)
print(train_ds.classes[label])

start = time.perf_counter()
trainer = MetricTrainer(train_ds, val_ds, path=str(CHECKPOINT_DIR / "test.pt"), seed=42)
print(trainer.fit(2))
end = time.perf_counter()

print(end - start)


start = time.perf_counter()
trainer_pre = MetricTrainer(train_ds, val_ds, path=str(CHECKPOINT_DIR / "test.pt"), seed=42)
baseline = trainer_pre.validate()
end = time.perf_counter()
print(f"Successful first validation in: {end - start} seconds - (JUST PRE-TRAINED) 1/4")

RESULT_DST.mkdir(exist_ok=True)

item = asdict(baseline)
with open(RESULT_DST / "baseline.json", "w") as f:
    json.dump(item, f, indent=2)

start = time.perf_counter()
trainer_semi_hard = MetricTrainer(
    train_ds,
    val_ds,
    path=str(CHECKPOINT_DIR / "semi_hard.pt"),
    mining_function="semi-hard",
    seed=42,
)
semi_hard_stats = trainer_semi_hard.fit(20)
end = time.perf_counter()
print(f"Successful training in: {end - start} seconds - (Semi-Hard Miner) 2/4")

RESULT_DST.mkdir(exist_ok=True)
item = [asdict(x) for x in semi_hard_stats]

with open(RESULT_DST / "semi_hard.json", "w") as f:
    json.dump(item, f, indent=2)

start = time.perf_counter()

trainer_hard = MetricTrainer(
    train_ds, val_ds, path=str(CHECKPOINT_DIR / "hard.pt"), mining_function="hard", seed=42
)
hard_stats = trainer_hard.fit(20)
end = time.perf_counter()
print(f"Successful training in: {end - start} seconds - (Hard Miner) 3/4")

RESULT_DST.mkdir(exist_ok=True)
item = [asdict(x) for x in hard_stats]

with open(RESULT_DST / "hard.json", "w") as f:
    json.dump(item, f, indent=2)

start = time.perf_counter()
trainer_random = MetricTrainer(
    train_ds, val_ds, path=str(CHECKPOINT_DIR / "random.pt"), mining_function="random", seed=42
)
random_stats = trainer_random.fit(20)
end = time.perf_counter()
print(f"Successful training in: {end - start} seconds - (Random Miner) 4/4 -- DONE!")

RESULT_DST.mkdir(exist_ok=True)

item = [asdict(x) for x in random_stats]

with open(RESULT_DST / "random.json", "w") as f:
    json.dump(item, f, indent=2)
