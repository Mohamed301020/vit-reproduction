"""Check that breed classification keeps train, validation, and test separate."""

import unittest
from unittest.mock import patch

import torch

from vit_repro.data import make_loaders, make_test_loader


class FakeOxfordPets:
    calls = []

    def __init__(self, *, root, split, target_types, transform, download):
        self.split = split
        self.transform = transform
        self.calls.append((root, split, target_types, download))

    def __len__(self):
        return 20 if self.split == "trainval" else 8

    def __getitem__(self, index):
        return torch.zeros(3, 32, 32), index % 37


class OxfordPetsDataTest(unittest.TestCase):
    def test_breed_splits_and_download_flags(self):
        FakeOxfordPets.calls = []
        config = {
            "dataset": "oxford_pets",
            "root": "data",
            "target_types": "category",
            "validation_fraction": 0.1,
            "num_workers": 0,
            "download": True,
        }
        with patch("vit_repro.data.datasets.OxfordIIITPet", FakeOxfordPets):
            train, val = make_loaders(config, image_size=32, batch_size=2, seed=42)
            test = make_test_loader(config, image_size=32, batch_size=2)

        self.assertEqual(len(train.dataset), 18)
        self.assertEqual(len(val.dataset), 2)
        self.assertEqual(len(test.dataset), 8)
        self.assertTrue(set(train.dataset.indices).isdisjoint(val.dataset.indices))
        self.assertEqual(
            FakeOxfordPets.calls,
            [
                ("data", "trainval", "category", True),
                ("data", "trainval", "category", False),
                ("data", "test", "category", True),
            ],
        )


if __name__ == "__main__":
    unittest.main()
