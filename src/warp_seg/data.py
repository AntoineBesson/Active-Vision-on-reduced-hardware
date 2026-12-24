"""Cityscapes fine ``train`` for WarpDINOv3SegNet: the 15/3 city split, a decoded-array cache, and
the GPU augmentation (plan Task 1 + Task 4).

Layout, as unpacked from ``leftImg8bit_trainvaltest.zip`` / ``gtFine_trainvaltest.zip``
(``scripts/get_val.py --train``; the cluster zip ``~/avrh_data/cityscapes_train.zip``)::

    <root>/leftImg8bit/train/<city>/<city>_<seq>_<frame>_leftImg8bit.png
    <root>/gtFine/train/<city>/<city>_<seq>_<frame>_gtFine_labelIds.png

Labels are mapped to the 19 train ids (cityscapesScripts ``labels.py``); every other id is 255,
including the ego-vehicle hood (guardrail 1).
"""

from __future__ import annotations

import json
import math
import os
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

__all__ = ["IGNORE", "LABEL_TO_TRAIN", "to_train_ids", "load_split", "CityscapesFine", "augment_batch",
           "photometric_jitter", "SPLIT_FILE"]

IGNORE = 255
LABEL_TO_TRAIN = {7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8, 22: 9, 23: 10, 24: 11, 25: 12,
                  26: 13, 27: 14, 28: 15, 31: 16, 32: 17, 33: 18}
_LUT = np.full(256, IGNORE, dtype=np.uint8)
for _k, _v in LABEL_TO_TRAIN.items():
    _LUT[_k] = _v

SPLIT_FILE = Path(__file__).resolve().parents[2] / "configs" / "cityscapes_train_dev_split.json"


def to_train_ids(label_ids: np.ndarray) -> np.ndarray:
    a = np.asarray(label_ids)
    if a.ndim != 2:
        raise ValueError(f"a label map must be (H, W), got {a.shape}")
    return _LUT[a.astype(np.int64)]


def load_split(path: Union[str, Path] = SPLIT_FILE) -> Dict[str, List[str]]:
    """``{"train": [15 cities], "dev": [3 cities]}`` (guardrail 6)."""
    d = json.loads(Path(path).read_text())
    if set(d["train"]) & set(d["dev"]):
        raise ValueError("a city is in both train and dev")
    return {"train": list(d["train"]), "dev": list(d["dev"])}


def _read_png(path: Path, color: bool) -> np.ndarray:
    try:
        import cv2

        a = cv2.imread(str(path), cv2.IMREAD_COLOR if color else cv2.IMREAD_UNCHANGED)
        if a is None:
            raise FileNotFoundError(path)
        return a[:, :, ::-1] if color else a
    except ImportError:  # pragma: no cover - cv2 is optional
        from PIL import Image

        im = Image.open(path)
        return np.asarray(im.convert("RGB") if color else im)


class CityscapesFine(torch.utils.data.Dataset):
    """(image, label) pairs of the given cities of Cityscapes fine ``train``, sorted by file name.

    ``__getitem__`` returns a (3, H, W) uint8 tensor and an (H, W) uint8 train-id tensor (255 ignored).
    With ``cache_dir`` each pair is decoded once and kept as raw ``.npy`` arrays (the plan's ``/tmp``
    pre-decoded arrays: ~8 MB a pair, PNG decoding of 2 MP frames otherwise bounds the loader).
    With ``teacher_dir`` (Task 6, ``warp_seg.distill``) the teacher's top-4 ``idx``, ``logp`` follow."""

    def __init__(self, root: Union[str, Path], cities: Optional[Sequence[str]] = None, split: str = "train",
                 cache_dir: Optional[Union[str, Path]] = None, teacher_dir: Optional[Union[str, Path]] = None):
        self.root = Path(root)
        img_dir, lab_dir = self.root / "leftImg8bit" / split, self.root / "gtFine" / split
        if not img_dir.is_dir() or not lab_dir.is_dir():
            raise FileNotFoundError(f"need {img_dir} and {lab_dir}")
        present = sorted(p.name for p in img_dir.iterdir() if p.is_dir())
        cities = list(cities) if cities is not None else present
        missing = sorted(set(cities) - set(present))
        if missing:
            raise FileNotFoundError(f"cities not under {img_dir}: {missing}")
        self.items: List[Tuple[Path, Path]] = []
        for city in sorted(cities):
            for img in sorted((img_dir / city).glob("*_leftImg8bit.png")):
                key = img.name[: -len("_leftImg8bit.png")]
                lab = lab_dir / city / f"{key}_gtFine_labelIds.png"
                if not lab.exists():
                    raise FileNotFoundError(f"no label for {img.name}: {lab}")
                self.items.append((img, lab))
        if not self.items:
            raise FileNotFoundError(f"no image for cities {cities} under {img_dir}")
        self.cities = sorted(cities)
        self.cache_dir = Path(cache_dir) if cache_dir else None
        if self.cache_dir:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.teacher_dir = Path(teacher_dir) if teacher_dir else None
        if self.teacher_dir:
            absent = [self.key(i) for i in range(len(self.items)) if not self._teacher_file(i).exists()]
            if absent:
                raise FileNotFoundError(f"{len(absent)} images have no teacher cache in {self.teacher_dir}: {absent[0]}")

    def key(self, i: int) -> str:
        return self.items[i][0].name[: -len("_leftImg8bit.png")]

    def _teacher_file(self, i: int) -> Path:
        return self.teacher_dir / f"{self.key(i)}.npz"

    def __len__(self) -> int:
        return len(self.items)

    def _decode(self, i: int) -> Tuple[np.ndarray, np.ndarray]:
        img, lab = self.items[i]
        frame = np.ascontiguousarray(_read_png(img, True).transpose(2, 0, 1))
        label = to_train_ids(_read_png(lab, False))
        if frame.shape[1:] != label.shape:
            raise ValueError(f"{img.name}: image {frame.shape[1:]} and label {label.shape} differ")
        return frame, label

    def __getitem__(self, i: int):
        if self.cache_dir is None:
            frame, label = self._decode(i)
        else:
            key = self.key(i)
            fi, fl = self.cache_dir / f"{key}_img.npy", self.cache_dir / f"{key}_lab.npy"
            if fi.exists() and fl.exists():
                frame, label = np.load(fi), np.load(fl)
            else:
                frame, label = self._decode(i)
                for f, a in ((fi, frame), (fl, label)):  # atomic: workers may race on a key
                    tmp = f.with_suffix(f".{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.npy")
                    np.save(tmp, a)
                    tmp.replace(f)
        pair = torch.from_numpy(np.ascontiguousarray(frame)), torch.from_numpy(np.ascontiguousarray(label))
        if self.teacher_dir is None:
            return pair
        with np.load(self._teacher_file(i)) as t:
            return pair + (torch.from_numpy(t["idx"]), torch.from_numpy(t["logp"]))


def random_crop_batch(images: torch.Tensor, labels: torch.Tensor, gen: torch.Generator, crop: Tuple[int, int],
                      scale: Tuple[float, float] = (0.5, 2.0), flip: bool = True, jitter: float = 0.25):
    """The usual segmentation augmentation: scale the frame (uniform in ``scale``), cut a random ``crop`` out of
    it, flip. The network then sees a part of the scene at an unknown scale, never the whole layout.

    Returns ``(x, y, theta)`` as ``augment_batch(..., return_theta=True)``, at the size of the crop. A crop larger
    than the scaled frame is padded with mean grey (labels 255)."""
    b, _, h, w = images.shape
    s = scale[0] + (scale[1] - scale[0]) * torch.rand(b, generator=gen)
    ry, rx = crop[0] / (s * h), crop[1] / (s * w)
    cx = (torch.rand(b, generator=gen) * 2 - 1) * (1 - rx).abs()
    cy = (torch.rand(b, generator=gen) * 2 - 1) * (1 - ry).abs()
    sx = torch.where(torch.rand(b, generator=gen) < 0.5, -rx, rx) if flip else rx
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 0, 2], theta[:, 1, 1], theta[:, 1, 2] = sx, cx, ry, cy
    x, y = _sample(images, labels, theta, crop)
    return photometric_jitter(x, jitter, gen), y, theta


def _sample(images: torch.Tensor, labels: torch.Tensor, theta: torch.Tensor, hw: Tuple[int, int]):
    grid = F.affine_grid(theta.to(images.device), [len(images), 3, *hw], align_corners=False)
    pad = 0.5
    x = F.grid_sample(images.float().div_(255) - pad, grid, mode="bilinear", padding_mode="zeros",
                      align_corners=False) + pad
    y = (labels.float() + 1).unsqueeze(1)  # 0 = outside the frame after sampling
    y = F.grid_sample(y, grid, mode="nearest", padding_mode="zeros", align_corners=False).squeeze(1)
    return x, (torch.where(y == 0, torch.full_like(y, IGNORE + 1), y) - 1).long()


def photometric_jitter(x: torch.Tensor, strength: float, gen: torch.Generator) -> torch.Tensor:
    """Per-sample brightness, contrast and saturation in ``[1 - s, 1 + s]`` on (B, 3, H, W) in [0, 1]."""
    if strength <= 0:
        return x
    b = x.shape[0]

    def f():
        return (1 + (torch.rand(b, 1, 1, 1, generator=gen) * 2 - 1) * strength).to(x.device, x.dtype)

    x = x * f()
    mean = x.mean((1, 2, 3), keepdim=True)
    x = (x - mean) * f() + mean
    gray = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    x = (x - gray) * f() + gray
    return x.clamp(0, 1)


def augment_batch(images: torch.Tensor, labels: torch.Tensor, gen: torch.Generator,
                  zoom: Tuple[float, float] = (0.5, 1.5), flip: bool = True, jitter: float = 0.25,
                  return_theta: bool = False) -> Tuple[torch.Tensor, ...]:
    """Full-aspect ("wide") random zoom, horizontal flip and photometric jitter, on the GPU.

    ``images`` (B, 3, H, W) uint8, ``labels`` (B, H, W) uint8 on any device; returns float images in
    [0, 1] and int64 labels at the same (H, W). Each sample shows a window of ``r x`` the frame
    (``r`` log-uniform in ``zoom``, the frame's 1:2 aspect kept, so the warp always sees a whole
    driving view): ``r < 1`` zooms in on a random window, ``r > 1`` zooms out and pads with the
    mean grey (labels 255). Labels are resampled nearest, never interpolated. ``return_theta`` adds
    the (B, 2, 3) sampling transform, for a teacher that must see the same view."""
    b, _, h, w = images.shape
    lo, hi = math.log(zoom[0]), math.log(zoom[1])
    r = torch.exp(lo + (hi - lo) * torch.rand(b, generator=gen))
    # window centre: anywhere that keeps the window inside the frame (r <= 1) or the frame inside it
    span = (1 - r).abs()
    cx = (torch.rand(b, generator=gen) * 2 - 1) * span
    cy = (torch.rand(b, generator=gen) * 2 - 1) * span
    sx = r.clone()
    if flip:
        sx = torch.where(torch.rand(b, generator=gen) < 0.5, -sx, sx)
    theta = torch.zeros(b, 2, 3)
    theta[:, 0, 0], theta[:, 0, 2] = sx, cx
    theta[:, 1, 1], theta[:, 1, 2] = r, cy
    x, y = _sample(images, labels, theta, (h, w))
    x = photometric_jitter(x, jitter, gen)
    return (x, y, theta) if return_theta else (x, y)
