"""CIFAR-10 loading.

A fixed, seeded train/validation split of the official training set, normalization
and augmentation transforms, and DataLoaders. The official test set is held out for
final evaluation only.
"""

import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from config import ExperimentConfig, RuntimeConfig

DATASETS = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}


def build_transforms(cfg: ExperimentConfig) -> tuple[v2.Compose, v2.Compose]:
    to_float_normalized = [v2.ToDtype(torch.float32, scale=True), v2.Normalize(cfg.mean, cfg.std)]
    train = v2.Compose([
        v2.ToImage(),
        v2.RandomCrop(cfg.image_size, padding=cfg.crop_padding),
        v2.RandomHorizontalFlip(),
        *to_float_normalized,
    ])
    eval_ = v2.Compose([v2.ToImage(), *to_float_normalized])
    return train, eval_


def make_val_indices(targets: list[int], cfg: ExperimentConfig) -> list[int]:
    """Stratified: the same number of validation images from every class."""
    targets = torch.tensor(targets)
    per_class = cfg.val_size // cfg.num_classes
    gen = torch.Generator().manual_seed(cfg.split_seed)
    val = []
    for c in range(cfg.num_classes):
        idx = torch.nonzero(targets == c).flatten()
        val.append(idx[torch.randperm(len(idx), generator=gen)[:per_class]])
    return torch.cat(val).sort().values.tolist()


def load_or_create_val_indices(targets: list[int], cfg: ExperimentConfig, runtime: RuntimeConfig) -> list[int]:
    # Saved to disk and committed: RNG streams are not guaranteed identical across
    # torch versions or platforms, so regenerating could silently change the split.
    path = Path(runtime.results_dir) / "splits" / f"{cfg.dataset}_val{cfg.val_size}_seed{cfg.split_seed}.json"
    if path.exists():
        val = json.loads(path.read_text())
    else:
        val = make_val_indices(targets, cfg)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(val))
    if len(val) != cfg.val_size or max(val) >= len(targets):
        raise ValueError(f"split file {path} does not match the config or dataset")
    return val


def _loader_kwargs(runtime: RuntimeConfig) -> dict:
    kwargs = dict(num_workers=runtime.num_workers, pin_memory=runtime.pin_memory and torch.cuda.is_available())
    if runtime.num_workers > 0:
        kwargs.update(persistent_workers=runtime.persistent_workers, prefetch_factor=runtime.prefetch_factor)
    return kwargs


def get_train_val_loaders(cfg: ExperimentConfig, runtime: RuntimeConfig) -> tuple[DataLoader, DataLoader]:
    dataset_cls = DATASETS[cfg.dataset]
    train_tf, eval_tf = build_transforms(cfg)
    # Two dataset objects over the same files: a Subset uses its parent's transform,
    # so sharing one object would augment the validation images too.
    train_full = dataset_cls(runtime.data_dir, train=True, transform=train_tf, download=True)
    eval_full = dataset_cls(runtime.data_dir, train=True, transform=eval_tf)

    val_idx = load_or_create_val_indices(train_full.targets, cfg, runtime)
    val_set = set(val_idx)
    train_idx = [i for i in range(len(train_full)) if i not in val_set]

    train_loader = DataLoader(
        Subset(train_full, train_idx),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(cfg.seed),
        **_loader_kwargs(runtime),
    )
    val_loader = DataLoader(
        Subset(eval_full, val_idx), batch_size=cfg.batch_size, shuffle=False, **_loader_kwargs(runtime)
    )
    return train_loader, val_loader


def get_test_loader(cfg: ExperimentConfig, runtime: RuntimeConfig) -> DataLoader:
    _, eval_tf = build_transforms(cfg)
    test = DATASETS[cfg.dataset](runtime.data_dir, train=False, transform=eval_tf, download=True)
    return DataLoader(test, batch_size=cfg.batch_size, shuffle=False, **_loader_kwargs(runtime))
