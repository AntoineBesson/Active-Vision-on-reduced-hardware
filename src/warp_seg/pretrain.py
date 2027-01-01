"""Pretrain a convolutional encoder by copying a frozen DINOv3 on general, unlabelled images.

Used if Gate 2 fails (Antoine, 2026-12-24): C1 fits Cityscapes but generalises badly from its ImageNet weights.

* ``pack_images``: any mix of folders, ``.zip``, ``.tar`` and ``.parquet`` files (Hugging Face datasets: the image
  column only) -> small JPEGs in a few large shards, once.
* ``PackedImages``: random access to those shards, one random crop per image.
* ``CopyTeacher``: the 1/16 and 1/32 features, through a 1x1 projection each (training only), must predict the
  teacher's patch features, standardised per channel (as CanViT), smooth L1. Standardising matters: a few DINOv3
  channels are much larger than the others and would otherwise dominate both a cosine and a squared error.
* ``pretrain``: one GPU, resumable per epoch, writes ``encoder_eNNN.pt`` for ``train_warp_seg --encoder-weights``.

No label is read at any point.
"""

from __future__ import annotations

import io
import itertools
import json
import math
import os
import tarfile
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import photometric_jitter

__all__ = ["iter_images", "pack_images", "PackedImages", "CopyTeacher", "pretrain", "encoder_state"]

EXT = (".jpg", ".jpeg", ".png", ".webp")
ARCHIVES = (".zip", ".tar", ".tar.gz", ".tgz", ".parquet")


def iter_images(source: Path) -> Iterator[Tuple[str, bytes]]:
    """(name, encoded bytes) of every image in a folder (recursive), ``.zip`` or ``.tar(.gz)``; tars may be nested."""
    source = Path(source)
    if source.is_dir():
        for p in sorted(source.rglob("*")):
            if p.suffix.lower() in EXT:
                yield str(p.relative_to(source)), p.read_bytes()
            elif p.name.lower().endswith(ARCHIVES):
                yield from iter_images(p)
    elif source.suffix.lower() == ".parquet":
        yield from _iter_parquet(source)
    elif source.suffix.lower() == ".zip":
        with zipfile.ZipFile(source) as z:
            for n in z.namelist():
                if n.lower().endswith(EXT):
                    yield n, z.read(n)
    elif source.name.lower().endswith(ARCHIVES):
        with tarfile.open(source) as t:
            yield from _iter_tar(t)
    else:
        raise ValueError(f"{source}: not a folder, .zip, .tar or .parquet")


def _iter_parquet(source: Path) -> Iterator[Tuple[str, bytes]]:
    """Hugging Face image datasets: one batch at a time, the image column only (a struct with ``bytes``)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(source)
    cols = [f.name for f in pf.schema_arrow if pa.types.is_struct(f.type) and f.type.get_field_index("bytes") >= 0]
    if not cols:
        raise ValueError(f"{source}: no image column (a struct with 'bytes')")
    k = 0
    for batch in pf.iter_batches(batch_size=256, columns=cols[:1]):
        for row in batch.column(0).to_pylist():
            if row and row.get("bytes"):
                yield row.get("path") or f"{source.name}/{k}", row["bytes"]
            k += 1


def _iter_tar(t: tarfile.TarFile) -> Iterator[Tuple[str, bytes]]:
    for m in t:
        name = m.name.lower()
        f = t.extractfile(m) if m.isfile() and name.endswith((*EXT, ".tar")) else None
        if f is None:
            continue
        if name.endswith(EXT):
            yield m.name, f.read()
        else:  # ILSVRC2012_img_train.tar: one tar per class
            with tarfile.open(fileobj=f) as inner:
                yield from _iter_tar(inner)


def _shrink(raw: bytes, short: int, quality: int) -> Optional[bytes]:
    from PIL import Image

    try:
        im = Image.open(io.BytesIO(raw))
        im.draft("RGB", (short, short))  # JPEG: decode at a reduced size that stays above `short`
        im = im.convert("RGB")
    except Exception:  # truncated or unreadable file: counted by the caller
        return None
    w, h = im.size
    if min(w, h) < 64 or max(w, h) > 8 * min(w, h):
        return None
    if min(w, h) > short:
        s = short / min(w, h)
        im = im.resize((max(short, round(w * s)), max(short, round(h * s))), Image.BICUBIC)
    out = io.BytesIO()
    im.save(out, "JPEG", quality=quality)
    return out.getvalue()


def _shrink_job(args):
    return _shrink(*args)


def pack_images(sources: Sequence[Path], out: Path, short: int = 288, quality: int = 90, workers: int = 4,
                shard_mb: int = 2048, limit: Optional[int] = None, append: bool = False) -> Dict[str, Any]:
    """Write ``shard_NNN.bin`` + ``index.npy`` (shard, offset, length) + ``manifest.json`` into ``out``.

    ``append`` adds sources to a finished pack, so that a dataset larger than the disk quota can be downloaded,
    packed and deleted part by part. A source already in the pack is refused; an interrupted call leaves the
    index and the manifest as they were, and is simply run again."""
    import itertools
    import multiprocessing as mp

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    index: List[Tuple[int, int, int]] = []
    counts, qualities, skipped, shard, offset = {}, {}, 0, 0, 0
    if (out / "manifest.json").exists():
        if not append:
            raise FileExistsError(f"{out} is already packed (append=True adds sources)")
        old = json.loads((out / "manifest.json").read_text())
        if old["short"] != short:  # the JPEG quality may differ between sources: teacher and student see the same file
            raise ValueError(f"{out} was packed with short side {old['short']}")
        index = [tuple(r) for r in np.load(out / "index.npy").tolist()]
        if len(index) != old["images"]:
            raise ValueError(f"{out}: index and manifest disagree, pack again")
        counts, skipped, shard = old["per_source"], old["skipped"], 1 + max(i[0] for i in index)
        qualities = old.get("quality_per_source") or {k: old["quality"] for k in counts}
    names = [Path(s).name for s in sources]
    if len(set(names)) < len(names) or set(names) & set(counts):
        raise ValueError(f"source names must be new and distinct: {sorted(set(names) & set(counts)) or names}")
    f = open(out / f"shard_{shard:03d}.bin", "wb")
    pool = mp.get_context("spawn").Pool(workers) if workers > 0 else None
    try:
        for src in sources:
            before = len(index)
            raws = ((raw, short, quality) for _n, raw in itertools.islice(iter_images(Path(src)), limit))
            while True:  # bounded chunks: a pool would otherwise read a whole archive into memory
                chunk = list(itertools.islice(raws, 2048))
                if not chunk:
                    break
                for data in (pool.imap(_shrink_job, chunk, 32) if pool else map(_shrink_job, chunk)):
                    if data is None:
                        skipped += 1
                        continue
                    if offset + len(data) > shard_mb << 20 and offset:
                        f.close()
                        shard, offset = shard + 1, 0
                        f = open(out / f"shard_{shard:03d}.bin", "wb")
                    f.write(data)
                    index.append((shard, offset, len(data)))
                    offset += len(data)
            counts[Path(src).name] = len(index) - before
            print(f"[pack] {src}: {counts[Path(src).name]} images", flush=True)
    finally:
        f.close()
        if pool:
            pool.terminate()
    tmp = out / "index.tmp.npy"
    np.save(tmp, np.array(index, dtype=np.int64).reshape(-1, 3))
    os.replace(tmp, out / "index.npy")
    m = {"images": len(index), "skipped": skipped, "per_source": counts, "short": short, "quality": quality,
         "quality_per_source": {**qualities, **{n: quality for n in names}},
         "gigabytes": round(sum(i[2] for i in index) / 1e9, 2)}
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    return m


class PackedImages(torch.utils.data.Dataset):
    """(3, size, size) uint8 random crops (area ``scale``, aspect 3/4 to 4/3, flip). ``train=False``: centre crop."""

    def __init__(self, root: Path, size: int = 256, scale: Tuple[float, float] = (0.35, 1.0), train: bool = True,
                 indices: Optional[np.ndarray] = None):
        self.root, self.size, self.scale, self.train = Path(root), int(size), scale, train
        self.index = np.load(self.root / "index.npy")
        self.indices = np.arange(len(self.index)) if indices is None else np.asarray(indices)
        self._files: Dict[int, int] = {}
        self._pid = None

    def __len__(self) -> int:
        return len(self.indices)

    def _read(self, i: int) -> bytes:
        if self._pid != os.getpid():  # one set of file descriptors per worker
            self._files, self._pid = {}, os.getpid()
        shard, off, n = (int(v) for v in self.index[i])
        if shard not in self._files:
            self._files[shard] = os.open(self.root / f"shard_{shard:03d}.bin", os.O_RDONLY)
        return os.pread(self._files[shard], n, off)

    def __getitem__(self, k: int) -> torch.Tensor:
        from PIL import Image

        im = Image.open(io.BytesIO(self._read(int(self.indices[k])))).convert("RGB")
        w, h = im.size
        s = min(w, h)
        box = ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)
        flip = False
        if self.train:
            u = torch.rand(5).tolist()  # torch's generator: seeded differently in every worker and epoch
            area = w * h * (self.scale[0] + u[0] * (self.scale[1] - self.scale[0]))
            r = math.exp((2 * u[1] - 1) * math.log(4 / 3))
            cw, ch = min(w, round(math.sqrt(area * r))), min(h, round(math.sqrt(area / r)))
            x, y = int(u[2] * (w - cw + 1)), int(u[3] * (h - ch + 1))
            box, flip = (x, y, x + cw, y + ch), u[4] < 0.5
        im = im.resize((self.size, self.size), Image.BILINEAR, box=box)
        a = np.asarray(im)
        return torch.from_numpy((a[:, ::-1] if flip else a).copy()).permute(2, 0, 1)


class CopyTeacher(nn.Module):
    def __init__(self, channels: Sequence[int], teacher: str = "vit_base_patch16_dinov3.lvd1689m",
                 pretrained: bool = True, **teacher_kw: Any):
        super().__init__()
        import timm

        net = timm.create_model(teacher, pretrained=pretrained, num_classes=0, dynamic_img_size=True, **teacher_kw)
        self._teacher = [net.eval().requires_grad_(False)]  # in a list: neither trained, saved nor set to train()
        self.proj = nn.ModuleList(nn.Conv2d(c, net.embed_dim, 1) for c in channels)
        # running mean and variance of each teacher channel; frozen by freeze_stats()
        self.norm = nn.BatchNorm2d(net.embed_dim, affine=False, momentum=None)

    def _apply(self, fn, *a, **k):
        self._teacher[0]._apply(fn)
        return super()._apply(fn, *a, **k)

    @torch.no_grad()
    def features(self, x: torch.Tensor) -> torch.Tensor:
        """(B, D, h/16, w/16) raw patch features of a normalised image."""
        net = self._teacher[0]
        tok = net.forward_features(x)[:, net.num_prefix_tokens:]
        return tok.transpose(1, 2).reshape(len(x), -1, x.shape[-2] // 16, x.shape[-1] // 16)

    @torch.no_grad()
    def measure(self, x: torch.Tensor) -> None:
        self.norm.train()
        self.norm(self.features(x).float())
        self.norm.eval()

    def forward(self, x: torch.Tensor, feats: Sequence[torch.Tensor], cosine: bool = False):
        """The loss, or with ``cosine`` the mean cosine similarity to the standardised target (held-out score)."""
        self.norm.eval()
        t = self.norm(self.features(x).float())
        out = 0.0
        for proj, f in zip(self.proj, feats, strict=True):
            want = t if t.shape[-2:] == f.shape[-2:] else F.adaptive_avg_pool2d(t, f.shape[-2:])
            got = proj(f).float()
            out = out + (F.cosine_similarity(got, want, dim=1).mean() if cosine else F.smooth_l1_loss(got, want))
        return out / len(self.proj)


@torch.no_grad()
def match_identity(encoder: nn.Module, blocks: Sequence[str], batches) -> None:
    """Make freshly added RepVGG blocks (``convseg.make_encoder``) pass their input through unchanged: the scale, shift
    and running statistics of their identity BatchNorm become the mean and spread of what reaches them."""
    if not blocks:
        return
    mods = [encoder.get_submodule(b) for b in blocks]
    got: Dict[str, Any] = {"n": 0, "s": 0.0, "q": 0.0}

    def hook(_, args):
        x = args[0].double()
        got["n"] += x.numel() // x.shape[1]
        got["s"], got["q"] = got["s"] + x.sum((0, 2, 3)), got["q"] + (x * x).sum((0, 2, 3))

    was, h = encoder.training, mods[0].register_forward_pre_hook(hook)
    encoder.eval()
    try:
        for x in batches:
            encoder(x)
    finally:
        h.remove()
        encoder.train(was)
    mean = got["s"] / got["n"]
    var = (got["q"] / got["n"] - mean ** 2).clamp_min(0)
    for m in mods:
        bn = m.identity
        bn.running_mean.copy_(mean)
        bn.running_var.copy_(var)
        bn.weight.copy_((var + bn.eps).sqrt())
        bn.bias.copy_(mean)


def encoder_state(encoder: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in encoder.state_dict().items()}


def _save(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def pretrain(encoder: nn.Module, copier: CopyTeacher, data: Path, run_dir: Path, device: str, *, encoder_name: str,
             epochs: int = 50, batch: int = 512, accum: int = 2, lr: float = 1e-3, weight_decay: float = 0.02, warmup_epochs: float = 2,
             size: int = 256, jitter: float = 0.3, seed: int = 0, workers: int = 4, keep_every: int = 10,
             holdout: int = 2048, max_steps: Optional[int] = None, config: Optional[dict] = None,
             warm: Optional[dict] = None, new_blocks: Sequence[str] = (),
             min_start_cosine: Optional[float] = None) -> Dict[str, Any]:
    """``encoder(x)`` returns the 1/8, 1/16 and 1/32 maps (timm ``features_only``); the last two copy the teacher.

    ``warm``: the ``last.pt`` of a finished run to start from (encoder and copier, new optimiser and schedule);
    ``new_blocks``: blocks of ``encoder`` that it does not have, started as the identity. The held-out cosine before
    the first step is logged as epoch 0 and must reach ``min_start_cosine``, else the start went wrong.

    One optimiser step = ``batch`` images, in ``accum`` equal parts to fit the memory (BatchNorm sees one part).
    Every epoch: one ``log.jsonl`` line (loss, held-out cosine, images/s, share of time waiting for data)."""
    if batch % accum:
        raise ValueError(f"batch {batch} is not a multiple of accum {accum}")
    micro = batch // accum
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    n = len(np.load(Path(data) / "index.npy"))
    order = np.random.default_rng(seed).permutation(n)
    holdout = min(holdout, n // 10)
    held, kept = order[:holdout], order[holdout:]
    if len(kept) < batch or not holdout:
        raise ValueError(f"{n} images are too few for batch {batch} and a held-out part")
    train = PackedImages(data, size, indices=kept)
    val = PackedImages(data, size, train=False, indices=held)
    cuda = device.startswith("cuda")
    amp = dict(device_type="cuda", dtype=torch.bfloat16, enabled=cuda and torch.cuda.is_bf16_supported(including_emulation=False))
    # GPU only: on the cluster's Xeon E5 nodes the CPU backward pass of a RepVGG encoder crashes in this layout
    layout = torch.channels_last if cuda else torch.contiguous_format
    encoder.to(device, memory_format=layout)
    copier.to(device)
    mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
    params = [*encoder.parameters(), *copier.parameters()]
    opt = torch.optim.AdamW([{"params": [p for p in params if p.ndim > 1], "weight_decay": weight_decay},
                             {"params": [p for p in params if p.ndim <= 1], "weight_decay": 0.0}], lr=lr)
    per_epoch = len(kept) // batch
    total, ramp = epochs * per_epoch, max(1, int(warmup_epochs * per_epoch))

    def lr_at(step: int) -> float:
        return lr * (step + 1) / ramp if step < ramp else \
            lr * 0.5 * (1 + math.cos(math.pi * (step - ramp) / max(1, total - ramp)))

    cfg = {"encoder": encoder_name, "epochs": epochs, "batch": batch, "accum": accum, "lr": lr, "size": size, "seed": seed,
           "weight_decay": weight_decay, "warmup_epochs": warmup_epochs, "jitter": jitter, "images": len(kept),
           **(config or {})}
    ckpt, start, step = run_dir / "last.pt", 0, 0
    if ckpt.exists():
        c = torch.load(ckpt, map_location="cpu", weights_only=False)
        if c["config"] != cfg:
            raise ValueError(f"{ckpt} was made with other settings: {c['config']}")
        encoder.load_state_dict(c["encoder"])
        copier.load_state_dict(c["copier"])
        opt.load_state_dict(c["opt"])
        start, step = c["epoch"], c["step"]
        print(f"[pretrain] resuming after epoch {start}", flush=True)

    def loader(ds, shuffle, bs, gen=None):
        return torch.utils.data.DataLoader(ds, bs, shuffle=shuffle, drop_last=shuffle, num_workers=workers,
                                           pin_memory=cuda, generator=gen, prefetch_factor=4 if workers else None)

    def prepare(x, gen=None):
        x = x.to(device, non_blocking=True).float().div_(255)
        if gen is not None:
            x = photometric_jitter(x, jitter, gen)
        return ((x - mean) / std).contiguous(memory_format=layout)

    def heldout() -> float:
        encoder.eval()
        cos, parts = 0.0, 0
        with torch.no_grad(), torch.autocast(**amp):
            for x in loader(val, False, min(batch, 256)):
                x = prepare(x)
                cos, parts = cos + copier(x, encoder(x)[-2:], cosine=True).item(), parts + 1
        return cos / parts

    row: Dict[str, Any] = {}
    if start == 0 and warm is not None:
        miss, extra = encoder.load_state_dict(warm["encoder"], strict=False)
        if extra or any(not k.startswith(tuple(f"{b}." for b in new_blocks)) for k in miss):
            raise ValueError(f"warm start: missing {miss[:5]}, unexpected {extra[:5]}")
        copier.load_state_dict(warm["copier"])
        with torch.autocast(**amp):
            # only blocks the old run really lacks: a trained one must not be reset. Measured on training images, cropped
            # and jittered as in training, so that the held-out images set no parameter.
            fresh = [b for b in new_blocks if any(k.startswith(f"{b}.") for k in miss)]
            g = torch.Generator().manual_seed(seed + 7)
            some = loader(train, True, min(batch, 256), torch.Generator().manual_seed(seed + 7))
            match_identity(encoder, fresh, (prepare(x, g) for x in itertools.islice(some, 8)))
        row = {"epoch": 0, "heldout_cosine": heldout()}
        with open(run_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print("[pretrain] before training: " + json.dumps(row), flush=True)
        if min_start_cosine is not None and not row["heldout_cosine"] >= min_start_cosine:
            raise ValueError(f"held-out cosine {row['heldout_cosine']:.4f} at the start, expected {min_start_cosine}")
    elif start == 0:  # teacher statistics on the held-out images, once
        with torch.autocast(**amp):
            for x in loader(val, False, min(batch, 256)):
                copier.measure(prepare(x))
    # epochs already trained before this run, over every warm start in the chain
    before = warm.get("epochs_seen", warm["epoch"]) if warm else 0
    for epoch in range(start, epochs):
        encoder.train()
        # a warm start goes on counting, so that it does not repeat the order and crops of the run it starts from
        gen = torch.Generator().manual_seed(seed * 100003 + epoch + before)
        t0, waited, seen, tot = time.time(), 0.0, 0, torch.zeros((), device=device)
        batches = iter(loader(train, True, micro, gen))
        for _ in range(per_epoch):
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            opt.zero_grad(set_to_none=True)  # before the forward passes: the old gradients are freed first
            for _ in range(accum):
                t_wait = time.time()
                x = next(batches)
                waited += time.time() - t_wait
                x = prepare(x, gen)
                with torch.autocast(**amp):
                    loss = copier(x, encoder(x)[-2:]) / accum
                loss.backward()
                tot += loss.detach()
            torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            opt.step()
            seen, step = seen + 1, step + 1
            if seen % 500 == 0:
                print(f"[pretrain] epoch {epoch + 1} step {seen}/{per_epoch} loss {tot.item() / seen:.4f} "
                      f"{seen * batch / (time.time() - t0):.0f} images/s", flush=True)
            if max_steps and step >= max_steps:
                break
        del batches
        train_loss = tot.item() / seen  # waits for the GPU, so the clock below is honest
        spent = time.time() - t0
        row = {"epoch": epoch + 1, "loss": train_loss, "heldout_cosine": heldout(), "seconds": spent,
               "images_per_s": seen * batch / spent, "data_wait": waited / spent, "lr": opt.param_groups[0]["lr"],
               "peak_gib": torch.cuda.max_memory_allocated() / 2 ** 30 if cuda else 0.0}
        with open(run_dir / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        print("[pretrain] " + json.dumps(row), flush=True)
        stop = bool(max_steps and step >= max_steps)
        if stop:  # smoke test: no weights left that could be taken for a real run
            break
        if (epoch + 1) % keep_every == 0 or epoch + 1 == epochs:
            _save({"encoder": encoder_name, "state_dict": encoder_state(encoder), "epoch": epoch + 1, "config": cfg},
                  run_dir / f"encoder_e{epoch + 1:03d}.pt")
        _save({"encoder": encoder.state_dict(), "copier": copier.state_dict(), "opt": opt.state_dict(),
               "epoch": epoch + 1, "epochs_seen": before + epoch + 1, "step": step, "config": cfg}, ckpt)
    return row
