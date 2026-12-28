"""CIFAR and Oxford-IIIT Pets data with held-out development splits."""

import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import InterpolationMode


DATASETS = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}
NORMALIZE = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


def make_transforms(image_size: int):
    train = transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.05, 1.0),
                ratio=(0.75, 4 / 3),
                interpolation=InterpolationMode.BILINEAR,
            ),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            NORMALIZE,
        ]
    )
    evaluation = transforms.Compose(
        [
            transforms.Resize(
                (image_size, image_size), interpolation=InterpolationMode.BILINEAR
            ),
            transforms.ToTensor(),
            NORMALIZE,
        ]
    )
    return train, evaluation


def _loader(dataset, batch_size: int, workers: int, shuffle: bool, seed: int):
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        drop_last=shuffle,
    )


def _make_dataset(data_config: dict, name: str, train: bool, transform, download: bool):
    root = data_config.get("root", "data")
    if name == "oxford_pets":
        target_types = data_config.get("target_types", "category")
        if target_types != "category":
            raise ValueError("Oxford Pets classification requires target_types='category'")
        return datasets.OxfordIIITPet(
            root=root,
            split="trainval" if train else "test",
            target_types=target_types,
            transform=transform,
            download=download,
        )
    return DATASETS[name](root=root, train=train, transform=transform, download=download)


def make_loaders(data_config: dict, image_size: int, batch_size: int, seed: int):
    name = data_config["dataset"].lower()
    if name not in DATASETS and name != "oxford_pets":
        raise ValueError(f"Unsupported dataset: {name}")
    workers = int(data_config.get("num_workers", 4))
    val_fraction = float(data_config.get("validation_fraction", 0.02))
    if not 0 <= val_fraction < 1:
        raise ValueError("validation_fraction must be in [0, 1)")
    train_transform, eval_transform = make_transforms(image_size)
    train_full = _make_dataset(
        data_config, name, train=True, transform=train_transform,
        download=bool(data_config.get("download", True)),
    )
    val_full = _make_dataset(
        data_config, name, train=True, transform=eval_transform, download=False
    )
    indices = torch.randperm(len(train_full), generator=torch.Generator().manual_seed(seed))
    val_count = max(1, round(len(indices) * val_fraction)) if val_fraction else 0
    val_indices = indices[:val_count].tolist()
    train_indices = indices[val_count:].tolist()
    train = _loader(Subset(train_full, train_indices), batch_size, workers, True, seed)
    val = _loader(Subset(val_full, val_indices), batch_size, workers, False, seed) if val_count else None
    return train, val


def make_test_loader(data_config: dict, image_size: int, batch_size: int):
    name = data_config["dataset"].lower()
    if name not in DATASETS and name != "oxford_pets":
        raise ValueError(f"Unsupported dataset: {name}")
    _, eval_transform = make_transforms(image_size)
    test = _make_dataset(
        data_config, name, train=False, transform=eval_transform,
        download=bool(data_config.get("download", True)),
    )
    return _loader(test, batch_size, int(data_config.get("num_workers", 4)), False, 0)
