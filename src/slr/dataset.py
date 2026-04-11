"""
src/slr/dataset.py
PyTorch Dataset for Sign Language Recognition.
Loads pre-extracted pose keypoints (.npy) and returns padded sequences + labels.
"""

import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, Tuple
import random


class SignDataset(Dataset):
    """
    Loads pose keypoint sequences for SLR training.

    Each sample: (T, 543, 3) keypoints → padded to max_seq_len
    Label: integer class index

    Expects structure:
        processed/include/
            class_index.json    # {"hello": 0, "thank_you": 1, ...}
            label_map.json      # {"video_stem": "class_name", ...}
            hello/
                video1.npy      # (T, 543, 3)
                video2.npy
            thank_you/
                video1.npy
    """

    def __init__(
        self,
        data_dir: str,
        split: str = "train",          # train / val / test
        max_seq_len: int = 120,        # pad/truncate to this
        n_keypoints: int = 543,        # total MediaPipe landmarks
        use_coords: str = "xyz",       # "xy" or "xyz"
        augment: bool = True,          # data augmentation
        top_k_classes: Optional[int] = None,  # use only top-k classes (for fast prototyping)
        val_split: float = 0.15,
        test_split: float = 0.10,
        seed: int = 42,
    ):
        self.data_dir = Path(data_dir)
        self.split = split
        self.max_seq_len = max_seq_len
        self.n_coords = len(use_coords)  # 2 or 3
        self.augment = augment and (split == "train")

        # Load class index
        class_idx_path = self.data_dir / "class_index.json"
        with open(class_idx_path) as f:
            self.class_to_idx = json.load(f)

        if top_k_classes:
            # Keep only top-k most common classes
            label_map_path = self.data_dir / "label_map.json"
            with open(label_map_path) as f:
                label_map = json.load(f)
            class_counts = {}
            for cls in label_map.values():
                class_counts[cls] = class_counts.get(cls, 0) + 1
            top_classes = sorted(class_counts, key=class_counts.get, reverse=True)[:top_k_classes]
            self.class_to_idx = {cls: i for i, cls in enumerate(top_classes)}

        self.idx_to_class = {v: k for k, v in self.class_to_idx.items()}
        self.n_classes = len(self.class_to_idx)

        # Gather all .npy files with their labels
        all_samples = []
        for cls_name, cls_idx in self.class_to_idx.items():
            cls_dir = self.data_dir / cls_name
            if not cls_dir.exists():
                continue
            for npy_file in cls_dir.glob("*.npy"):
                all_samples.append((npy_file, cls_idx))

        # Reproducible split
        random.seed(seed)
        random.shuffle(all_samples)
        n = len(all_samples)
        n_test = int(n * test_split)
        n_val  = int(n * val_split)

        if split == "test":
            self.samples = all_samples[:n_test]
        elif split == "val":
            self.samples = all_samples[n_test:n_test + n_val]
        else:
            self.samples = all_samples[n_test + n_val:]

        # Which coordinate dims to use
        self.coord_dims = {"xy": [0, 1], "xyz": [0, 1, 2], "xz": [0, 2]}[use_coords]

        print(f"[SignDataset] {split}: {len(self.samples)} samples | {self.n_classes} classes")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, int]:
        npy_path, label = self.samples[idx]

        # Load (T, 543, 3)
        seq = np.load(npy_path).astype(np.float32)

        # Select coordinate dims
        seq = seq[:, :, self.coord_dims]  # (T, 543, 2 or 3)

        # Flatten per-frame: (T, 543*n_coords)
        T = seq.shape[0]
        seq = seq.reshape(T, -1)

        # Truncate or pad
        seq = self._pad_or_truncate(seq)

        # Augmentation
        if self.augment:
            seq = self._augment(seq)

        # Normalize per-sample (zero-mean)
        seq = self._normalize(seq)

        return torch.tensor(seq, dtype=torch.float32), label

    def _pad_or_truncate(self, seq: np.ndarray) -> np.ndarray:
        T = seq.shape[0]
        if T >= self.max_seq_len:
            # Center crop
            start = (T - self.max_seq_len) // 2
            return seq[start:start + self.max_seq_len]
        else:
            # Pad with last frame
            pad = np.repeat(seq[-1:], self.max_seq_len - T, axis=0)
            return np.concatenate([seq, pad], axis=0)

    def _augment(self, seq: np.ndarray) -> np.ndarray:
        # Time warping: random speed perturbation ±20%
        T = seq.shape[0]
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)
            new_T = int(T * factor)
            indices = np.linspace(0, T - 1, new_T).astype(int).clip(0, T - 1)
            seq = seq[indices]
            seq = self._pad_or_truncate(seq)

        # Spatial noise: small gaussian jitter
        if random.random() > 0.5:
            noise = np.random.normal(0, 0.005, seq.shape).astype(np.float32)
            seq = seq + noise

        # Horizontal flip (mirror sign)
        if random.random() > 0.5:
            seq = seq * -1  # crude mirror (works for normalized coords)

        return seq

    def _normalize(self, seq: np.ndarray) -> np.ndarray:
        mean = seq.mean()
        std  = seq.std() + 1e-8
        return (seq - mean) / std


def get_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    max_seq_len: int = 120,
    num_workers: int = 2,
    top_k_classes: Optional[int] = None,
):
    """Returns train, val, test DataLoaders."""

    shared = dict(
        data_dir=data_dir,
        max_seq_len=max_seq_len,
        top_k_classes=top_k_classes,
    )

    train_ds = SignDataset(split="train", augment=True,  **shared)
    val_ds   = SignDataset(split="val",   augment=False, **shared)
    test_ds  = SignDataset(split="test",  augment=False, **shared)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers, pin_memory=True)
    val_dl   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)
    test_dl  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    return train_dl, val_dl, test_dl, train_ds.n_classes, train_ds.idx_to_class
