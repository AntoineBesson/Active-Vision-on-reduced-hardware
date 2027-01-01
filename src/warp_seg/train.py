"""Training and dev evaluation of WarpDINOv3SegNet (plan Task 4; guardrails 1, 5, 6).

One recipe for every variant: AdamW (wd 0.01, none on norms/biases/gammas/tokens), backbone LR
``1e-4`` with layer decay ``0.85`` from the top block down, stem/decoder/new layers ``1e-3``,
linear warm-up over 5 epochs then cosine to 0, BF16 autocast, batch 8, gradient clip 1.0.
Cross-entropy (255 ignored) on the logits brought back to the full frame (unwarped for W), so
every variant is trained on the same frame-space loss. Multi-height runs draw the warped height
per batch from ``heights`` (guardrail 5) with a seeded schedule, so a resumed run repeats it.

Resumable per epoch (``ckpt_last.pt``); a job cut by the time limit is submitted again unchanged.
Only ``U`` and ``W1`` are trainable here; ``W2`` (alpha ramp, regulariser, per-sample density)
comes with Task 5.
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import IGNORE, augment_batch, random_crop_batch
from .distill import kd_loss, warp_teacher
from .frontend import unwarp_logits

__all__ = ["TrainConfig", "param_groups", "lr_factor", "height_for_step", "frame_logits", "run_training",
           "evaluate", "gate1", "CITYSCAPES_CLASSES", "HEIGHTS"]

HEIGHTS = (384, 416, 448, 512, 576)
CITYSCAPES_CLASSES = ("road", "sidewalk", "building", "wall", "fence", "pole", "traffic light", "traffic sign",
                      "vegetation", "terrain", "sky", "person", "rider", "car", "truck", "bus", "train",
                      "motorcycle", "bicycle")


@dataclass
class TrainConfig:
    name: str
    mode: str = "U"
    head: str = "fpn4"
    depth: int = 12
    heights: Sequence[int] = HEIGHTS  # one entry = single-height run
    # Gate 0b candidate: > 1 = ViT at the height, detail stem + decoder at stem_scale x it (HiResStemNet)
    stem_scale: float = 1.0
    frame_hw: Tuple[int, int] = (1024, 2048)
    epochs: int = 160
    batch: int = 8
    lr_backbone: float = 1e-4
    lr_head: float = 1e-3
    layer_decay: float = 0.85
    weight_decay: float = 0.01
    warmup_epochs: float = 5.0
    grad_clip: float = 1.0
    zoom: Tuple[float, float] = (0.5, 1.5)
    flip: bool = True
    jitter: float = 0.25
    bf16: bool = True
    seed: int = 0
    pretrained: bool = True
    eval_every: int = 20  # epochs; dev mIoU at eval_height for monitoring (not a gate read)
    # Task 5 (warps). W3 = W2 with geometry_aware False; W4 = W2 with loss "ohem".
    geometry_aware: bool = True
    loss: str = "ce"  # "ce" | "ohem"
    ohem_thresh: float = 0.7
    ohem_min_kept: int = 131072  # per batch (~1/128 of 8 frames)
    alpha_hold_epochs: float = 5.0  # W2: alpha = 0 (identity warp) for these epochs ...
    alpha_full_epoch: float = 20.0  # ... then linear to 1 at this epoch (guardrail 4)
    front_lr_mult: float = 0.1  # W2 saliency net LR = lr_head x this
    # W2 regulariser weights: mean squared step of log density, and entropy deficit
    # log(n) - H(density / sum), both axes. None = default for the loss: (0.1, 0.01) with
    # "ce" (~3% of the late-training CE of ~0.055 for a 2.1x horizon warp), and 10x that with
    # "ohem", whose loss is ~15-19x larger, so the penalty-to-loss ratio stays comparable.
    lam_smooth: Optional[float] = None
    lam_ent: Optional[float] = None
    # Task 6: loss + lam_kd * T^2 KL(teacher || student); 0 = no distillation
    lam_kd: float = 0.0
    kd_temp: float = 2.0
    teacher: str = ""  # sha256 of the teacher weights behind the cache
    eval_height: int = 512
    # Convolutional network (plan 2026-12-22): encoder set = ConvSegNet; its encoder trains at lr_backbone
    encoder: str = ""
    dec_ch: int = 128
    encoder_weights: str = ""  # file of scripts.pretrain_encoder replacing the ImageNet weights, and its sha256
    encoder_sha256: str = ""
    # + lam_feat * (1 - cosine) between its features and a frozen DINOv3's (timm name); 0 = off
    lam_feat: float = 0.0
    feat_teacher: str = ""
    # "sgd-crop" (control run C3): SGD momentum 0.9 with poly decay, random scale 0.5-2 and random crops, as
    # PIDNet and most small conv nets are trained; "adamw" is the recipe of every earlier run
    recipe: str = "adamw"
    crop: Tuple[int, int] = (1024, 1024)  # sgd-crop only; heights then only matter for evaluation
    # Self-training (warp_seg.extra): this many teacher-labelled extra images in every batch; sha256 of their index
    extra_per_batch: int = 0
    extra_sha256: str = ""
    # > 0: also keep a running average of the weights with this decay, written to weights_ema.pt
    ema: float = 0.0
    max_steps: Optional[int] = None  # smoke tests
    notes: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.mode not in ("U", "W1", "W2"):
            raise ValueError(f"mode {self.mode!r} not in U, W1, W2")
        if self.loss not in ("ce", "ohem"):
            raise ValueError(f"loss {self.loss!r} not in ce, ohem")
        if self.recipe not in ("adamw", "sgd-crop"):
            raise ValueError(f"recipe {self.recipe!r} not in adamw, sgd-crop")
        self.crop = tuple(int(v) for v in self.crop)
        if self.recipe == "sgd-crop" and (not self.encoder or self.mode != "U" or self.lam_feat > 0
                                          or any(v % 32 for v in self.crop)):
            raise ValueError("sgd-crop: ConvSegNet, mode U, no feature teacher, crop sizes multiples of 32")
        if (self.extra_per_batch > 0) != bool(self.extra_sha256) or not 0 <= self.extra_per_batch < self.batch:
            raise ValueError("extra images: fewer than the batch, and with the sha256 of their index")
        if not 0.0 <= self.ema < 1.0:
            raise ValueError(f"ema {self.ema} must be in [0, 1)")
        scale = 10.0 if self.loss == "ohem" else 1.0
        if self.lam_smooth is None:
            self.lam_smooth = 0.1 * scale
        if self.lam_ent is None:
            self.lam_ent = 0.01 * scale
        self.lam_smooth, self.lam_ent = float(self.lam_smooth), float(self.lam_ent)
        if self.head not in ("fpn4", "fpn2"):
            raise ValueError(f"head {self.head!r}: eomt is not trainable with cross-entropy (use fpn4 or fpn2)")
        if self.lam_kd < 0 or self.kd_temp <= 0:
            raise ValueError(f"lam_kd {self.lam_kd} must be >= 0 and kd_temp {self.kd_temp} > 0")
        if (self.lam_kd > 0) != bool(self.teacher):
            raise ValueError("lam_kd > 0 and a teacher go together")
        if (self.lam_feat > 0) != bool(self.feat_teacher) or (self.lam_feat > 0 and not self.encoder):
            raise ValueError("lam_feat > 0, a feat_teacher and an encoder go together")
        if self.encoder and self.mode == "W2":
            raise ValueError("the convolutional network has modes U and W1 only")
        self.heights = [int(h) for h in self.heights]
        if any(h % 16 for h in self.heights):
            raise ValueError(f"heights {self.heights} must be multiples of 16")
        if self.encoder and any(h % 32 for h in self.heights):
            raise ValueError(f"heights {self.heights} must be multiples of 32 for the convolutional network")
        self.frame_hw = tuple(int(v) for v in self.frame_hw)
        self.zoom = tuple(float(v) for v in self.zoom)


def warp_hw(height: int, frame_hw: Tuple[int, int]) -> Tuple[int, int]:
    """The frame's aspect at ``height`` (1:2 for Cityscapes), width rounded to a multiple of 16."""
    w = int(round(height * frame_hw[1] / frame_hw[0] / 16)) * 16
    return int(height), w


def param_groups(model: nn.Module, cfg: TrainConfig) -> List[Dict[str, Any]]:
    """AdamW groups: pretrained ViT parts at ``lr_backbone * decay**(depth - i)`` (patch embedding and
    prefix tokens one step below block 0) or a pretrained conv encoder at ``lr_backbone``, everything else (stem, decoder, zero-init scale
    projection, warp front end) at ``lr_head``. No weight decay on 1-D tensors and tokens."""
    depth = model.vit.depth if hasattr(model, "vit") else 0
    groups: Dict[Tuple[float, float], List[nn.Parameter]] = {}
    names: Dict[Tuple[float, float], List[str]] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if n.startswith("vit.vit."):
            sub = n[len("vit.vit."):]
            if sub.startswith("blocks."):
                layer = int(sub.split(".")[1]) + 1
            elif sub.startswith("norm.") or sub.startswith("fc_norm.") or sub.startswith("head."):
                layer = depth
            else:  # patch_embed, cls_token, reg_token, pos/rope params
                layer = 0
            lr = cfg.lr_backbone * cfg.layer_decay ** (depth - layer)
        elif n.startswith("encoder."):  # ConvSegNet: pretrained, one learning rate
            lr = cfg.lr_backbone
        elif n.startswith("front."):  # W2 saliency net (guardrail 4: 0.1x LR)
            lr = cfg.lr_head * cfg.front_lr_mult
        else:
            lr = cfg.lr_head
        no_wd = p.ndim <= 1 or n.endswith("_token") or ".gamma" in n
        key = (lr, 0.0 if no_wd else cfg.weight_decay)
        groups.setdefault(key, []).append(p)
        names.setdefault(key, []).append(n)
    return [{"params": ps, "lr": k[0], "base_lr": k[0], "weight_decay": k[1], "names": names[k]}
            for k, ps in sorted(groups.items(), key=lambda kv: kv[0])]


def lr_factor(step: int, total: int, warmup: int) -> float:
    """Linear warm-up from 0 over ``warmup`` steps, then cosine to 0 at ``total``."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    t = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, t)))


def height_for_step(heights: Sequence[int], seed: int, step: int) -> int:
    """Seeded per-step height: the same run, resumed or not, sees the same heights."""
    if len(heights) == 1:
        return int(heights[0])
    return int(heights[random.Random(seed * 1_000_003 + step).randrange(len(heights))])


def frame_logits(model: nn.Module, frame: torch.Tensor):
    """(B, C, H, W) logits on the frame grid (bilinear upsample for U, ``u1`` unwarp for W) and
    the front end's output (its ``dens`` feeds the W2 regulariser)."""
    logits, w = model.logits(frame)
    if w.grid is None:
        return F.interpolate(logits, size=frame.shape[-2:], mode="bilinear", align_corners=False), w
    return unwarp_logits(logits, w.grid), w


def ohem_ce(logits: torch.Tensor, target: torch.Tensor, thresh: float = 0.7, min_kept: int = 131072,
            ignore: int = IGNORE) -> torch.Tensor:
    """OHEM cross-entropy: mean loss of the pixels whose target probability is at most
    ``max(thresh, p_k)``, ``p_k`` the ``min_kept``-th smallest. Ignored pixels never count."""
    ce = F.cross_entropy(logits, target, ignore_index=ignore, reduction="none")
    ce_v = ce[target != ignore]
    n = int(ce_v.numel())
    if n == 0:
        return logits.sum() * 0.0
    if not bool(torch.isfinite(ce_v.detach()).all()):
        return ce_v.mean()  # NaN/inf propagates: the step's finiteness check fails fast
    p = torch.exp(-ce_v.detach())
    k = min(int(min_kept), n)
    mask = p <= float(thresh)
    if int(mask.sum()) >= k:  # the usual case: enough hard pixels, no k-th value needed
        return ce_v[mask].mean()
    kth = torch.kthvalue(p, k).values
    return ce_v[p <= kth].mean()


def density_reg(dens) -> Tuple[torch.Tensor, torch.Tensor]:
    """W2 anti-collapse terms on per-sample densities ``((B, n_y), (B, n_x))``: smoothness (mean
    squared step of the log density) and entropy deficit ``log n - H(d / sum d)`` (0 when uniform)."""
    sm, en = 0.0, 0.0
    for d in dens:
        d = d.float().clamp(min=1e-6)
        sm = sm + (torch.log(d).diff(dim=-1) ** 2).mean()
        p = d / d.sum(dim=-1, keepdim=True)
        en = en + (math.log(d.shape[-1]) + (p * torch.log(p)).sum(dim=-1)).mean()
    return sm, en


def alpha_at(epoch_f: float, cfg: "TrainConfig") -> float:
    """W2 warm-up: 0 until ``alpha_hold_epochs``, then linear to 1 at ``alpha_full_epoch``."""
    span = max(1e-6, cfg.alpha_full_epoch - cfg.alpha_hold_epochs)
    return float(min(1.0, max(0.0, (epoch_f - cfg.alpha_hold_epochs) / span)))


def _save_atomic(obj: Any, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(model: nn.Module, dataset, heights: Sequence[int], device: str, frame_hw: Tuple[int, int],
             bf16: bool = True, workers: int = 4, limit: Optional[int] = None,
             log: Callable[[str], None] = print) -> Dict[str, Any]:
    """Dataset-level mIoU (in %) on ``dataset`` at each warped height; the model's height is restored."""
    from eval.metrics import ConfusionMatrix

    was_training, hw0 = model.training, tuple(getattr(model, "input_hw", model.warp_hw))
    model.eval()
    use_bf16 = bf16 and str(device).startswith("cuda")
    out: Dict[str, Any] = {}
    loader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=workers,
                                         pin_memory=str(device).startswith("cuda"))
    for h in heights:
        model.set_warp_hw(warp_hw(h, frame_hw))
        cm = ConfusionMatrix(len(CITYSCAPES_CLASSES), IGNORE, CITYSCAPES_CLASSES)
        t0 = time.time()
        for i, (img, lab) in enumerate(loader):
            if limit is not None and i >= limit:
                break
            x = img.to(device, non_blocking=True).float().div_(255)
            if tuple(x.shape[-2:]) != tuple(frame_hw):
                raise ValueError(f"frame {tuple(x.shape[-2:])} != model frame {frame_hw}")
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                pred = model(x)
            cm.update(pred[0].cpu().numpy(), lab[0].numpy())
        m = cm.compute()
        out[str(h)] = {"miou": 100 * m["miou"],
                       "per_class_iou": {k: 100 * v for k, v in m["per_class_iou"].items()},
                       "frames": m["num_frames"], "seconds": round(time.time() - t0, 1)}
        log(f"  dev @{h}: mIoU {out[str(h)]['miou']:.2f} ({m['num_frames']} frames)")
    model.set_warp_hw(hw0)
    model.train(was_training)
    return out


def _current_config(old: Dict[str, Any]) -> Dict[str, Any]:
    """A saved run's config with the fields added since then at their defaults, so it can resume."""
    return {**json.loads(json.dumps(asdict(TrainConfig(name="")))), **old}


@torch.no_grad()
def update_ema(avg: Dict[str, torch.Tensor], model: nn.Module, decay: float, step: int) -> None:
    """One step of the average of every weight and BatchNorm statistic; the first steps use a shorter memory."""
    d = min(decay, (1 + step) / (10 + step))
    now = model.state_dict()
    # the warp's ramp (W2) is a schedule, not a weight: copied like the counters
    keys = [k for k, v in avg.items() if v.is_floating_point() and k != "front.alpha"]
    torch._foreach_lerp_([avg[k] for k in keys], [now[k] for k in keys], 1 - d)
    for k in avg.keys() - set(keys):
        avg[k].copy_(now[k])


def run_training(cfg: TrainConfig, model: nn.Module, train_set, dev_set, out_dir: Path, device: str,
                 workers: int = 8, log: Callable[[str], None] = print,
                 feat: Optional[nn.Module] = None) -> Dict[str, Any]:
    """Train ``model`` on ``train_set``; writes ``run.json``, ``log.jsonl``, ``ckpt_last.pt`` (each
    epoch), ``dev_monitor.jsonl`` (every ``eval_every`` epochs) and ``weights.pt`` at the end.
    ``feat``: the ``FeatureDistiller`` of ``lam_feat`` runs; its projections train and resume with the
    model but are not part of ``weights.pt``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_json = out_dir / "run.json"
    conf = json.loads(json.dumps(asdict(cfg)))
    train_cities = getattr(train_set, "cities", None)
    dev_cities = getattr(dev_set, "cities", None)
    if run_json.exists():
        prev = json.loads(run_json.read_text())
        old = _current_config(prev["config"])
        strip = lambda d: {k: v for k, v in d.items() if k not in ("max_steps", "notes")}  # noqa: E731
        if (strip(old) != strip(conf)
                or prev.get("train_cities") != train_cities
                or prev.get("dev_cities") != dev_cities):
            raise SystemExit(f"{out_dir} holds another run ({old.get('name')}): use another folder")
    run_json.write_text(json.dumps({"config": conf, "train_cities": train_cities,
                                    "dev_cities": dev_cities,
                                    "n_train": len(train_set), "n_dev": len(dev_set)}, indent=1))
    if (out_dir / "weights.pt").exists():
        log(f"[train_warp_seg] {cfg.name}: already finished")
        return {"done": True}

    if cfg.lam_kd > 0 and getattr(train_set, "teacher_dir", None) is None:
        raise SystemExit("lam_kd > 0 needs a train set with a teacher cache")
    if (cfg.lam_feat > 0) != (feat is not None):
        raise SystemExit("lam_feat > 0 and a FeatureDistiller go together")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    model = model.to(device)
    model.set_warp_hw(warp_hw(cfg.heights[0], cfg.frame_hw))
    groups = param_groups(model, cfg)
    if feat is not None:
        feat = feat.to(device)
        for wd, bias in ((0.0, True), (cfg.weight_decay, False)):  # no decay on biases, as in param_groups
            named = [(n, p) for n, p in feat.named_parameters() if (p.ndim <= 1) == bias]
            groups.append({"params": [p for _, p in named], "lr": cfg.lr_head, "base_lr": cfg.lr_head,
                           "weight_decay": wd, "names": [f"feat.{n}" for n, _ in named]})
    trained = [p for g in groups for p in g["params"]]
    crops = cfg.recipe == "sgd-crop"
    groups = [{k: v for k, v in g.items() if k != "names"} for g in groups]
    opt = torch.optim.SGD(groups, momentum=0.9) if crops else torch.optim.AdamW(groups, betas=(0.9, 0.999))
    if crops:
        model.raw_input = True
    use_bf16 = cfg.bf16 and str(device).startswith("cuda")
    per_epoch = len(train_set) // cfg.batch
    if per_epoch < 1:
        raise SystemExit(f"{len(train_set)} samples cannot fill a batch of {cfg.batch}")
    total = per_epoch * cfg.epochs
    warmup = int(round(cfg.warmup_epochs * per_epoch))
    start_epoch = 0
    avg = {k: v.detach().clone() for k, v in model.state_dict().items()} if cfg.ema > 0 else None
    ckpt = out_dir / "ckpt_last.pt"
    if ckpt.exists():
        state = torch.load(ckpt, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        if feat is not None:
            feat.load_state_dict(state["feat"])
        if avg is not None:
            avg = {k: state["ema"][k].to(v.device) for k, v in avg.items()}
        start_epoch = int(state["epoch"])
        log(f"[train_warp_seg] {cfg.name}: resuming after epoch {start_epoch}")
    step = start_epoch * per_epoch
    gen = torch.Generator().manual_seed(cfg.seed + 1)
    t_start = time.time()
    stopped_early = False
    with open(out_dir / "log.jsonl", "a", encoding="utf-8") as logf:
        for epoch in range(start_epoch, cfg.epochs):
            gen.manual_seed(cfg.seed * 7919 + epoch)
            if cfg.extra_per_batch:
                order = dict(batch_sampler=list(train_set.batches(cfg.seed, epoch)))
            else:
                order = dict(batch_size=cfg.batch, shuffle=True, drop_last=True)
            loader = torch.utils.data.DataLoader(
                train_set, **order, num_workers=workers,
                generator=torch.Generator().manual_seed(cfg.seed * 1000 + epoch),
                pin_memory=str(device).startswith("cuda"), persistent_workers=False,
                prefetch_factor=4 if workers > 0 else None)
            model.train()
            t_ep, wait, loss_sum, n = time.time(), 0.0, torch.zeros((), device=device), 0
            t_data = time.time()
            for i, (img, lab, *teach) in enumerate(loader):
                if i >= per_epoch:
                    break
                wait += time.time() - t_data
                h = height_for_step(cfg.heights, cfg.seed, step)
                model.set_warp_hw(warp_hw(h, cfg.frame_hw))
                f = (1 - step / total) ** 0.9 if crops else lr_factor(step, total, warmup)
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * f
                img, lab = img.to(device, non_blocking=True), lab.to(device, non_blocking=True)
                if tuple(img.shape[-2:]) != cfg.frame_hw:
                    raise ValueError(f"frames are {tuple(img.shape[-2:])}, the model expects {cfg.frame_hw}")
                if crops:
                    x, y, theta = random_crop_batch(img, lab, gen, cfg.crop, cfg.zoom, cfg.flip, cfg.jitter)
                else:
                    x, y, theta = augment_batch(img, lab, gen, cfg.zoom, cfg.flip, cfg.jitter, return_theta=True)
                opt.zero_grad(set_to_none=True)
                if cfg.mode == "W2":
                    alpha = alpha_at(step / per_epoch, cfg)
                    model.front.alpha.fill_(alpha)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    if feat is not None:
                        model.keep_features = True
                    logits, wout = frame_logits(model, x)
                    ft = None
                    if feat is not None:  # taken off the model at once: nothing of this step outlives it
                        kept, model.kept, model.keep_features = model.kept, None, False
                        ft = feat(*kept)
                        del kept
                logits = logits.float()  # one FP32 copy for both losses
                if cfg.loss == "ohem":
                    seg = ohem_ce(logits, y, cfg.ohem_thresh, cfg.ohem_min_kept)
                else:
                    seg = F.cross_entropy(logits, y, ignore_index=IGNORE)
                loss = seg
                if wout.dens is not None:
                    r_sm, r_en = density_reg(wout.dens)
                    loss = seg + cfg.lam_smooth * r_sm + cfg.lam_ent * r_en
                if cfg.lam_kd > 0:
                    probs, inside = warp_teacher(*(t.to(device, non_blocking=True) for t in teach), theta,
                                                 tuple(v // 4 for v in cfg.crop) if crops else None)
                    # kd_loss is a mean over the frames that have a soft teacher; the cross-entropy is a mean over the
                    # whole batch. Scaled by their share, a real frame weighs the same with and without extra images.
                    kd = kd_loss(logits, probs, inside, y, cfg.kd_temp, IGNORE) * (1 - cfg.extra_per_batch / cfg.batch)
                    loss = loss + cfg.lam_kd * kd
                if ft is not None:
                    loss = loss + cfg.lam_feat * ft
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(trained, float("inf") if crops else cfg.grad_clip)
                opt.step()
                if avg is not None:
                    update_ema(avg, model, cfg.ema, step)
                loss_sum = loss_sum + loss.detach()  # stays on the GPU: no sync per step
                n += 1
                step += 1
                if step % 50 == 0 or i == per_epoch - 1 or (cfg.max_steps is not None and step >= cfg.max_steps):
                    if not torch.isfinite(loss_sum):
                        raise FloatingPointError(f"non-finite loss by step {step} (height {h})")
                    rec = {"step": step, "epoch": epoch, "loss": float(loss.detach()), "seg_loss": float(seg.detach()),
                           "grad_norm": float(gn), "height": h,
                           "lr_head": cfg.lr_head * f, "data_wait_s": round(wait, 2),
                           "elapsed_s": round(time.time() - t_start, 1)}
                    if cfg.lam_kd > 0:
                        rec["kd_loss"] = float(kd.detach())
                    if ft is not None:
                        rec["feat_loss"] = float(ft.detach())
                    if wout.dens is not None:
                        dy, dx = (d.detach().float() for d in wout.dens)
                        rec.update({"alpha": float(model.front.alpha), "reg_smooth": float(r_sm.detach()),
                                    "reg_ent": float(r_en.detach()), "dy_max": float(dy.max()),
                                    "dy_min": float(dy.min()), "dx_max": float(dx.max()), "dx_min": float(dx.min())})
                    if str(device).startswith("cuda"):
                        rec["max_mem_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
                        rec["max_res_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
                    logf.write(json.dumps(rec) + "\n")
                    logf.flush()
                if cfg.max_steps is not None and step >= cfg.max_steps:
                    break
                t_data = time.time()
            if not torch.isfinite(loss_sum):
                raise FloatingPointError(f"non-finite loss in epoch {epoch + 1} (step {step})")
            ep_s = time.time() - t_ep
            log(f"[train_warp_seg] {cfg.name} epoch {epoch + 1}/{cfg.epochs}: loss {float(loss_sum) / max(n, 1):.4f}, "
                f"{ep_s:.0f} s ({wait:.0f} s waiting for data)")
            epoch_finished = n == per_epoch
            stop = cfg.max_steps is not None and step >= cfg.max_steps
            if epoch_finished:
                _save_atomic({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1,
                              "step": step, **({"feat": feat.state_dict()} if feat is not None else {}),
                              **({"ema": avg} if avg is not None else {})}, ckpt)
            if cfg.eval_every and epoch_finished and ((epoch + 1) % cfg.eval_every == 0) and not stop:
                mon = evaluate(model, dev_set, [cfg.eval_height], device, cfg.frame_hw, cfg.bf16,
                               workers=min(workers, 4), log=log)
                with open(out_dir / "dev_monitor.jsonl", "a", encoding="utf-8") as mf:
                    mf.write(json.dumps({"epoch": epoch + 1, "step": step, **mon}) + "\n")
            if stop:
                stopped_early = step < total
                break
    if stopped_early:
        log(f"[train_warp_seg] {cfg.name}: stopped early at step {step}/{total} (max_steps={cfg.max_steps}); "
            f"weights.pt not written")
        return {"done": False, "steps": step, "stopped_early": True}
    model.set_warp_hw(warp_hw(cfg.heights[0], cfg.frame_hw))
    if avg is not None:  # before weights.pt, which marks the run as finished
        _save_atomic({"state_dict": avg, "config": conf, "steps": step}, out_dir / "weights_ema.pt")
    _save_atomic({"state_dict": model.state_dict(), "config": conf, "steps": step}, out_dir / "weights.pt")
    log(f"[train_warp_seg] {cfg.name}: done, {step} steps, {(time.time() - t_start) / 3600:.2f} h")
    return {"done": True, "steps": step}


def gate1(multi: Dict[str, Any], single: Dict[str, Any], threshold: float = 70.0, curve: Sequence[int] = HEIGHTS,
          read_height: int = 512, max_drop: float = 0.3, max_gap: float = 1.0) -> Dict[str, Any]:
    """Plan Task 4's pre-registered Gate 1 on dev-city results (``{height: {"miou": %}}``):
    (1) multi-height U at ``read_height`` >= ``threshold``; (2) its curve over ``curve`` never
    drops by more than ``max_drop`` from one height to the next; (3) multi-height U at
    ``read_height`` within ``max_gap`` of the single-height control."""
    m = {int(k): v["miou"] for k, v in multi.items()}
    s = {int(k): v["miou"] for k, v in single.items()}
    pts = [m[h] for h in curve]
    steps = [b - a for a, b in zip(pts, pts[1:])]
    r1 = m[read_height] >= threshold
    r2 = all(d >= -max_drop for d in steps)
    r3 = m[read_height] >= s[read_height] - max_gap
    return {"rule1_miou_at_read": {"value": m[read_height], "threshold": threshold, "pass": r1},
            "rule2_monotone": {"curve": dict(zip(curve, pts)), "steps": steps, "max_drop": max_drop, "pass": r2},
            "rule3_vs_single": {"multi": m[read_height], "single": s[read_height],
                                "gap": m[read_height] - s[read_height], "max_gap": max_gap, "pass": r3},
            "pass": bool(r1 and r2 and r3)}
