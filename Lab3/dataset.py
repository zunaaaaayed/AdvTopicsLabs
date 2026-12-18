import warnings
import numpy as np
from torch.utils.data import DataLoader, Sampler
from torchvision.datasets import CIFAR100

import json
from pathlib import Path

import torch
import torch.nn.functional as F


class MNSampler(Sampler):
    def __init__(
        self, step_per_epoch: int, data_labels, cls_per_batch: int, sample_per_cls: int
    ):
        super().__init__()
        self.cls_per_batch = cls_per_batch
        self.sample_per_cls = sample_per_cls
        self.step_per_epoch = step_per_epoch

        # Fix: a Python list (e.g. CIFAR100.targets) compared with an int gives a
        # single bool, so np.where below would fail without this conversion.
        data_labels = np.asarray(data_labels)
        unique_labels = np.unique(data_labels)

        if cls_per_batch > len(unique_labels):
            warnings.warn(
                f"Only {len(unique_labels)} unique labels are available but {cls_per_batch} are asked. "
                "'cls_per_batch' is set to the number of unique labels."
            )
            self.cls_per_batch = len(unique_labels)

        unique_labels.sort()
        # idx_to_labels = {i: l for (i, l) in enumerate(unique_labels)}
        self.indices_per_label = []
        for ul in unique_labels:
            idx = np.where(data_labels == ul)[0]
            self.indices_per_label.append(idx)

    def __len__(self):
        return self.step_per_epoch

    def __iter__(self):
        for _ in range(self.step_per_epoch):
            cls_idx = np.random.choice(
                range(len(self.indices_per_label)),
                replace=False,
                size=self.cls_per_batch,
            )
            # cls_idx = np.random.randint(len(self.indices_per_label),size=self.cls_per_batch)
            batch = []
            for cls_id in cls_idx:
                batch.append(
                    np.random.choice(
                        self.indices_per_label[cls_id],
                        size=self.sample_per_cls,
                        replace=False,
                    )
                )

            yield np.concatenate(batch)


class Cifar100Full:
    def __init__(
        self,
        train_transform,
        train_target_transform,
        test_transform,
        test_target_transform,
    ):
        self.train_set = CIFAR100(
            root="../data",
            train=True,
            transform=train_transform,
            target_transform=train_target_transform,
            download=False,
        )

        self.test_set = CIFAR100(
            root="../data",
            train=False,
            transform=test_transform,
            target_transform=test_target_transform,
            download=False,
        )

    def get_train_loader(
        self,
        step_per_epoch: int = 1000,
        cls_per_batch: int = 40,
        sample_per_cls: int = 50,
    ):
        return DataLoader(
            self.train_set,
            batch_sampler=MNSampler(
                step_per_epoch=step_per_epoch,
                data_labels=self.train_set.targets.copy(),
                sample_per_cls=sample_per_cls,
                cls_per_batch=cls_per_batch,
            ),
        )

    def get_test_loader(self, batch_size: int = 128):
        return DataLoader(self.test_set, batch_size=batch_size, shuffle=False)


MEAN = (0.5071, 0.4867, 0.4408)
STD = (0.2675, 0.2565, 0.2761)


class SemiSupervisedCifar100:
    """One labelled/unlabelled configuration of the Lab 1 training split.

    The 40,000 Lab 1 training images are split per class: the first
    round(ratio * n_class) images of a seeded per-class permutation are
    labelled, the rest unlabelled. The same permutation is used for every
    ratio, so the 25% labelled set is contained in the 50% one. The Lab 1
    validation (10,000) and official test (10,000) sets are unchanged.
    Images are kept on `device` as uint8 and normalised per batch.
    """

    def __init__(
        self,
        ratio,
        data_dir,
        split_path,
        subset_dir,
        seed=42,
        device="cuda",
        download=False,
    ):
        train = CIFAR100(data_dir, train=True, download=download)
        test = CIFAR100(data_dir, train=False, download=download)
        split = torch.load(split_path, map_location="cpu", weights_only=True)
        if split.get("seed") != seed or sorted(split["train"] + split["val"]) != list(
            range(len(train))
        ):
            raise ValueError("Saved Lab 1 split does not match this dataset or seed.")
        self.ratio, self.seed, self.device = ratio, seed, device
        self.images = self._to_tensor(train.data)
        self.targets = torch.tensor(train.targets, device=device)
        self.test_images = self._to_tensor(test.data)
        self.test_targets = torch.tensor(test.targets, device=device)
        self.val_idx = torch.tensor(split["val"], device=device)
        labelled, unlabelled = self._subset(split["train"], Path(subset_dir))
        self.labelled_idx = torch.tensor(labelled, device=device)
        self.unlabelled_idx = torch.tensor(unlabelled, device=device)
        self.mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    def _to_tensor(self, array):
        return torch.from_numpy(array).permute(0, 3, 1, 2).contiguous().to(self.device)

    def _subset(self, train_indices, subset_dir):
        path = subset_dir / f"labelled_{round(100 * self.ratio)}.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if saved["seed"] != self.seed or saved["ratio"] != self.ratio:
                raise ValueError(f"{path} was built with another seed or ratio.")
            return saved["labelled"], saved["unlabelled"]
        targets = np.asarray(self.targets.cpu())
        train_indices = np.asarray(train_indices)
        rng = np.random.default_rng(self.seed)
        labelled, unlabelled = [], []
        for cls in range(100):
            members = np.sort(train_indices[targets[train_indices] == cls])
            members = members[rng.permutation(len(members))]
            keep = round(self.ratio * len(members))
            labelled += members[:keep].tolist()
            unlabelled += members[keep:].tolist()
        subset_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "ratio": self.ratio,
                    "seed": self.seed,
                    "policy": "per-class seeded permutation of the Lab 1 training split",
                    "labelled": sorted(labelled),
                    "unlabelled": sorted(unlabelled),
                }
            )
            + "\n"
        )
        return sorted(labelled), sorted(unlabelled)

    def normalize(self, images):
        return (images.float() / 255 - self.mean) / self.std

    def augment(self, images, generator=None):
        """Random 32x32 crop with 4 pixels of zero padding and horizontal flip.

        Matches the Lab 1 torchvision pipeline (padding with black before
        normalisation), applied on the GPU to a uint8 batch.
        """
        n = images.size(0)
        padded = F.pad(images, (4, 4, 4, 4))
        offsets = torch.randint(0, 9, (2, n), device=images.device, generator=generator)
        steps = torch.arange(32, device=images.device)
        rows = (offsets[0][:, None] + steps)[:, :, None]
        cols = (offsets[1][:, None] + steps)[:, None, :]
        batch = torch.arange(n, device=images.device)[:, None, None]
        crops = padded.permute(0, 2, 3, 1)[batch, rows, cols].permute(0, 3, 1, 2)
        flip = torch.rand(n, device=images.device, generator=generator) < 0.5
        return torch.where(flip[:, None, None, None], crops.flip(3), crops)

    def batch(self, indices, augment=False, generator=None):
        images = self.images[indices]
        if augment:
            images = self.augment(images, generator)
        return self.normalize(images)

    def eval_batches(self, split, batch_size=1000):
        """Yield normalised (images, labels) for 'val', 'test' or 'labelled'."""
        if split == "test":
            images, targets = self.test_images, self.test_targets
            indices = torch.arange(len(targets), device=self.device)
        else:
            images, targets = self.images, self.targets
            indices = self.val_idx if split == "val" else self.labelled_idx
        for start in range(0, len(indices), batch_size):
            chunk = indices[start : start + batch_size]
            yield self.normalize(images[chunk]), targets[chunk]


class PseudoLabelSampler(Sampler):
    """Batches with labelled and pseudo-labelled samples of the same classes.

    Positions refer to the concatenation [labelled; pseudo-labelled]. Each batch
    takes cls_per_batch classes and, per class, labelled_per_cls labelled and
    pseudo_per_cls pseudo-labelled samples. A class with too few samples is
    sampled with replacement; with no pseudo-labelled sample, its share is
    taken from the labelled data.
    """

    def __init__(
        self,
        step_per_epoch,
        labelled_labels,
        pseudo_labels,
        cls_per_batch,
        labelled_per_cls,
        pseudo_per_cls,
        rng,
    ):
        super().__init__()
        self.step_per_epoch = step_per_epoch
        self.cls_per_batch = cls_per_batch
        self.labelled_per_cls, self.pseudo_per_cls = labelled_per_cls, pseudo_per_cls
        self.rng = rng
        labelled_labels = np.asarray(labelled_labels)
        pseudo_labels = np.asarray(pseudo_labels)
        offset = len(labelled_labels)
        self.classes = np.unique(labelled_labels)
        self.labelled = {c: np.where(labelled_labels == c)[0] for c in self.classes}
        self.pseudo = {
            c: np.where(pseudo_labels == c)[0] + offset for c in self.classes
        }

    def __len__(self):
        return self.step_per_epoch

    def _take(self, pool, size):
        return self.rng.choice(pool, size=size, replace=len(pool) < size)

    def __iter__(self):
        for _ in range(self.step_per_epoch):
            batch = []
            for c in self.rng.choice(self.classes, self.cls_per_batch, replace=False):
                pseudo = self.pseudo[c]
                n_pseudo = self.pseudo_per_cls if len(pseudo) else 0
                batch.append(
                    self._take(
                        self.labelled[c],
                        self.labelled_per_cls + self.pseudo_per_cls - n_pseudo,
                    )
                )
                if n_pseudo:
                    batch.append(self._take(pseudo, n_pseudo))
            yield np.concatenate(batch)
