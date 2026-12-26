"""Self-training on extra images: real Cityscapes ``train`` frames mixed with teacher-labelled ones
(``scripts.get_trainextra``, ``scripts.pseudo_label``), after arXiv 2004.14960.

Every batch holds a fixed number of extra images. Half of them are drawn uniformly; the other half by first drawing one
of the 19 classes uniformly, then an image that contains it, so that rare ones (bus, train, truck) come up often."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterator, List, Union

import numpy as np
import torch

from .data import CityscapesFine, _read_png

__all__ = ["FORMAT", "MixedSet"]

FORMAT = "pseudo-hard-v1"
VAL_TEST_CITIES = {"frankfurt", "lindau", "munster", "berlin", "bielefeld", "bonn", "leverkusen", "mainz", "munich"}


class MixedSet(torch.utils.data.Dataset):
    """Index ``i < len(real)`` is a real frame, ``len(real) + j`` the j-th extra one. ``len()`` is
    ``len(real)``, so an "epoch" has as many steps as in a run without extra images; ``batches`` picks the indices.
    Extra samples have no cached soft teacher; their ``logp`` is +1, which ``warp_teacher`` reads as "none"."""

    def __init__(self, real: CityscapesFine, root: Union[str, Path], per_batch: int, batch: int,
                 exclude: List[str] = (), min_pixels: int = 2000):
        self.real, self.root = real, Path(root)
        self.per_batch, self.batch = int(per_batch), int(batch)
        if not 0 < self.per_batch < self.batch:
            raise ValueError(f"{per_batch} extra images in a batch of {batch}")
        f = self.root / "index.json"
        if not f.exists():
            raise FileNotFoundError(f"{f}: the extra images are not labelled yet (scripts.pseudo_label finalize)")
        raw = f.read_bytes()
        index = json.loads(raw)
        if index.get("format") != FORMAT:
            raise ValueError(f"extra images format {index.get('format')!r}, expected {FORMAT!r}")
        self.sha256, self.keys = hashlib.sha256(raw).hexdigest(), index["keys"]
        self.extra_cities = sorted({k.split("/")[0] for k in self.keys})
        clash = set(self.extra_cities) & (set(exclude) | VAL_TEST_CITIES)
        if clash:
            raise ValueError(f"extra images from evaluation cities: {sorted(clash)}")
        c = np.asarray(index["counts"])[:, :19]
        self.with_class = [w for w in (np.flatnonzero(c[:, k] >= min_pixels) for k in range(19)) if len(w)]
        if not self.with_class:
            raise ValueError(f"no extra image has {min_pixels} pixels of any class: the labels are empty")
        self.weights_sha256 = index.get("weights_sha256", "")
        self.cities, self.teacher_dir = real.cities, real.teacher_dir

    def __len__(self) -> int:
        return len(self.real)

    def __getitem__(self, i: int):
        if i < len(self.real):
            return self.real[i]
        key = self.keys[i - len(self.real)]
        img = np.ascontiguousarray(_read_png(self.root / "images" / f"{key}.jpg", True).transpose(2, 0, 1))
        lab = np.ascontiguousarray(_read_png(self.root / "labels" / f"{key}.png", False))
        if lab.shape != img.shape[1:]:
            raise ValueError(f"{key}: image {img.shape[1:]} and label {lab.shape} differ")
        pair = torch.from_numpy(img), torch.from_numpy(lab)
        if self.teacher_dir is None:
            return pair
        hw = (4, lab.shape[0] // 4, lab.shape[1] // 4)
        return pair + (torch.zeros(hw, dtype=torch.uint8), torch.ones(hw, dtype=torch.float16))

    def batches(self, seed: int, epoch: int) -> Iterator[List[int]]:
        """The epoch's batches of indices; depends on ``(seed, epoch)`` only, so a resumed run sees the same."""
        rng = np.random.default_rng([seed, epoch])
        n_real, steps = self.batch - self.per_batch, len(self) // self.batch
        need = steps * n_real
        real = np.concatenate([rng.permutation(len(self.real)) for _ in range(-(-need // len(self.real)))])[:need]
        for s in range(steps):
            extra = []
            for k in range(self.per_batch):
                if (s * self.per_batch + k) % 2 == 0:  # half uniform, also with one extra image per batch
                    extra.append(int(rng.integers(len(self.keys))))
                else:
                    pool = self.with_class[int(rng.integers(len(self.with_class)))]
                    extra.append(int(pool[int(rng.integers(len(pool)))]))
            yield [int(v) for v in real[s * n_real:(s + 1) * n_real]] + [len(self.real) + e for e in extra]
