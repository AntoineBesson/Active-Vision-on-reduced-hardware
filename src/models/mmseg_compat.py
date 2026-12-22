"""Run MMSegmentation-family models (DDRNet, GCNet, RDRNet, SCTNet, ...) without installing
mmcv / mmengine / mmseg.

The envelope baselines (plan section 8, criterion 2) are published as MMSegmentation code plus
checkpoints. Installing mmcv with its compiled ops on the cluster is fragile, and vendoring each
repository's code would copy third-party files (some without a licence) into this repo. Instead,
:func:`load_mmseg_model` executes the *upstream* source files from a local clone (``mmseg_root``,
the ``mmseg`` package folder of that clone) against small stand-ins for the few mmcv / mmengine /
mmseg names those files use at inference: ``ConvModule``, ``build_norm_layer``,
``build_activation_layer``, ``BaseModule``, ``resize``, the ``MODELS`` registry and a
``BaseDecodeHead`` with mmseg's parameter names (``conv_seg``). Parameter names match mmcv's,
so released checkpoints load with ``strict=True``.

Only inference is supported: losses are not built, ``init_weights`` does nothing.

    model = MMSegBackbone.from_checkpoint("~/avrh_ext/GCNet/mmsegmentation/mmseg",
                                          "~/avrh_weights/gcnet_s.pth")   # spec from the checkpoint
    logits = model(images)   # (B, 3, H, W) RGB in [0, 1] -> (B, 19, ceil(H/8), ceil(W/8))

The model spec (``model = dict(...)``) is read from the checkpoint's ``meta['cfg']`` config text
with a restricted literal evaluator (no code from the checkpoint is executed), or passed in.
"""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import normalize, pad_to_multiple

__all__ = ["ConvModule", "build_norm_layer", "build_activation_layer", "parse_config_text",
           "load_mmseg_model", "MMSegBackbone", "switch_to_deploy", "load_checkpoint_restricted"]


# --------------------------------------------------------------------------------------------
# stand-ins for mmcv / mmengine / mmseg names
# --------------------------------------------------------------------------------------------

class BaseModule(nn.Module):
    """``mmengine.model.BaseModule``: an ``nn.Module`` that accepts ``init_cfg``."""

    def __init__(self, init_cfg: Any = None):
        super().__init__()
        # SCTNet reads init_cfg.type in its constructor; "Pretrained" leads to the no-op init_weights below
        self.init_cfg = types.SimpleNamespace(type="Pretrained") if init_cfg is None else init_cfg

    def init_weights(self) -> None:  # weights come from the checkpoint
        pass


class _BatchNormXd(nn.modules.batchnorm._BatchNorm):
    """``mmengine.model.utils._BatchNormXd`` (isinstance checks only)."""

    def _check_input_dim(self, input):  # noqa: D401
        return


_NORM_ABBR = {"BN": "bn", "BN2d": "bn", "SyncBN": "bn", "GN": "gn", "LN": "ln", "IN": "in", "IN2d": "in"}


def build_norm_layer(cfg: Mapping[str, Any], num_features: int, postfix: Union[int, str] = "") -> Tuple[str, nn.Module]:
    """mmcv's ``build_norm_layer``: ``(name, layer)``, name ``bn``/``gn``/... + postfix."""
    cfg = dict(cfg)
    kind = cfg.pop("type")
    requires_grad = cfg.pop("requires_grad", True)
    if kind in ("BN", "BN2d", "SyncBN"):
        layer: nn.Module = nn.BatchNorm2d(num_features, **cfg)
    elif kind == "GN":
        layer = nn.GroupNorm(num_channels=num_features, **cfg)
    elif kind == "LN":
        layer = nn.LayerNorm(num_features, **cfg)
    elif kind in ("IN", "IN2d"):
        layer = nn.InstanceNorm2d(num_features, **cfg)
    else:
        raise KeyError(f"norm type {kind!r} not supported by the mmseg stand-ins")
    for p in layer.parameters():
        p.requires_grad = requires_grad
    return _NORM_ABBR[kind] + str(postfix), layer


_ACTS = {"ReLU": nn.ReLU, "ReLU6": nn.ReLU6, "LeakyReLU": nn.LeakyReLU, "PReLU": nn.PReLU, "GELU": nn.GELU,
         "Sigmoid": nn.Sigmoid, "Tanh": nn.Tanh, "SiLU": nn.SiLU, "Swish": nn.SiLU, "Hardswish": nn.Hardswish,
         "HSwish": nn.Hardswish, "HSigmoid": nn.Hardsigmoid, "Hardsigmoid": nn.Hardsigmoid}


def build_activation_layer(cfg: Mapping[str, Any]) -> nn.Module:
    cfg = dict(cfg)
    kind = cfg.pop("type")
    if kind not in _ACTS:
        raise KeyError(f"activation {kind!r} not supported by the mmseg stand-ins")
    if kind in ("GELU", "Sigmoid", "Tanh", "PReLU"):
        cfg.pop("inplace", None)
    return _ACTS[kind](**cfg)


def build_conv_layer(cfg: Optional[Mapping[str, Any]], *args, **kwargs) -> nn.Module:
    kind = "Conv2d" if cfg is None else dict(cfg).get("type", "Conv2d")
    if kind not in ("Conv", "Conv2d"):
        raise KeyError(f"conv type {kind!r} not supported by the mmseg stand-ins")
    return nn.Conv2d(*args, **kwargs)


class ConvModule(nn.Module):
    """mmcv's ``ConvModule`` (conv / norm / activation in ``order``), same parameter names:
    ``conv``, the norm under its abbreviation (``bn``), ``activate``."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size, stride=1, padding=0, dilation=1,
                 groups: int = 1, bias: Union[bool, str] = "auto", conv_cfg=None, norm_cfg=None,
                 act_cfg=dict(type="ReLU"), inplace: bool = True, with_spectral_norm: bool = False,
                 padding_mode: str = "zeros", order: Sequence[str] = ("conv", "norm", "act")):
        super().__init__()
        if with_spectral_norm:
            raise NotImplementedError("spectral norm is not supported by the mmseg stand-ins")
        self.order = tuple(order)
        self.with_norm = norm_cfg is not None
        self.with_activation = act_cfg is not None
        if bias == "auto":
            bias = not self.with_norm
        self.conv = build_conv_layer(conv_cfg, in_channels, out_channels, kernel_size, stride=stride,
                                     padding=padding, dilation=dilation, groups=groups, bias=bias,
                                     padding_mode=padding_mode)
        self.norm_name = None
        if self.with_norm:
            norm_ch = out_channels if self.order.index("norm") > self.order.index("conv") else in_channels
            self.norm_name, norm = build_norm_layer(norm_cfg, norm_ch)
            self.add_module(self.norm_name, norm)
        if self.with_activation:
            act = dict(act_cfg)
            if act["type"] not in ("Tanh", "PReLU", "Sigmoid", "HSigmoid", "Swish", "GELU"):
                act.setdefault("inplace", inplace)
            self.activate = build_activation_layer(act)

    @property
    def norm(self) -> Optional[nn.Module]:
        return getattr(self, self.norm_name) if self.norm_name else None

    def forward(self, x: torch.Tensor, activate: bool = True, norm: bool = True) -> torch.Tensor:
        for layer in self.order:
            if layer == "conv":
                x = self.conv(x)
            elif layer == "norm" and norm and self.with_norm:
                x = self.norm(x)
            elif layer == "act" and activate and self.with_activation:
                x = self.activate(x)
        return x


def resize(input: torch.Tensor, size=None, scale_factor=None, mode: str = "nearest", align_corners=None,
           warning: bool = True) -> torch.Tensor:
    """``mmseg.models.utils.resize`` without its warnings."""
    if isinstance(size, torch.Size):
        size = tuple(int(x) for x in size)
    return F.interpolate(input, size, scale_factor, mode, align_corners)


class _Registry:
    """``mmseg.registry.MODELS``: records classes; ``build`` covers activations and is a no-op
    (``None``) for losses, which inference never uses."""

    def __init__(self) -> None:
        self.classes: Dict[str, type] = {}

    def register_module(self, name: Optional[str] = None, force: bool = False, module=None):
        def deco(cls):
            self.classes[name or cls.__name__] = cls
            return cls
        return deco(module) if module is not None else deco

    def build(self, cfg: Any) -> Optional[nn.Module]:
        if cfg is None:
            return None
        kind = dict(cfg).get("type")
        if kind in _ACTS:
            return build_activation_layer(cfg)
        if isinstance(kind, str) and ("Loss" in kind or kind.startswith("Ohem")):
            return None
        if kind in self.classes:
            args = dict(cfg)
            args.pop("type")
            return self.classes[kind](**args)
        raise KeyError(f"cannot build {kind!r} with the mmseg stand-ins")


class BaseDecodeHead(BaseModule):
    """``mmseg``'s ``BaseDecodeHead`` for inference: same attributes and ``conv_seg`` /
    ``dropout`` layers; no loss, sampler or input transforms beyond the single-input case."""

    def __init__(self, in_channels, channels, *, num_classes, out_channels=None, threshold=None,
                 dropout_ratio=0.1, conv_cfg=None, norm_cfg=None, act_cfg=dict(type="ReLU"), in_index=-1,
                 input_transform=None, loss_decode=None, ignore_index=255, sampler=None, align_corners=False,
                 init_cfg=None, **kwargs):
        super().__init__(init_cfg)
        if input_transform is not None:
            raise NotImplementedError("input_transform is not supported by the mmseg stand-ins")
        self.in_channels = in_channels
        self.in_index = in_index
        self.input_transform = input_transform
        self.channels = channels
        self.dropout_ratio = dropout_ratio
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.act_cfg = act_cfg
        self.ignore_index = ignore_index
        self.align_corners = align_corners
        self.num_classes = num_classes
        self.out_channels = num_classes if out_channels is None else out_channels
        self.threshold = threshold
        self.conv_seg = nn.Conv2d(channels, self.out_channels, kernel_size=1)
        self.dropout = nn.Dropout2d(dropout_ratio) if dropout_ratio > 0 else None

    def _transform_inputs(self, inputs):
        return inputs[self.in_index] if isinstance(inputs, (list, tuple)) else inputs

    def cls_seg(self, feat: torch.Tensor) -> torch.Tensor:
        if self.dropout is not None:
            feat = self.dropout(feat)
        return self.conv_seg(feat)


def _no_init(*args, **kwargs):  # mmcv weight initialisers: the checkpoint overwrites every weight
    return None


def _accuracy(*args, **kwargs):  # mmseg.models.losses.accuracy (training only)
    raise NotImplementedError("losses are not available in the mmseg stand-ins")


@contextlib.contextmanager
def _stand_ins(mmseg_root: Path) -> Iterator[_Registry]:
    """Install fake ``mmcv``/``mmengine``/``mmseg`` modules in ``sys.modules`` for the duration of
    the block. ``mmseg.models.utils`` is filled from the clone's own ``basic_block.py`` and
    ``ppm.py`` (whatever of them exists), run against the stand-ins."""
    registry = _Registry()
    # mmcv.runner, mmcv.cnn.utils.weight_init and mmseg.models.builder: the mmcv 1.x names SCTNet's code uses
    names = ["mmcv", "mmcv.cnn", "mmcv.cnn.utils", "mmcv.cnn.utils.weight_init", "mmcv.runner", "mmengine",
             "mmengine.model", "mmengine.model.utils", "mmengine.runner", "mmseg", "mmseg.models.builder", "mmseg.registry",
             "mmseg.utils", "mmseg.models", "mmseg.models.utils", "mmseg.models.losses",
             "mmseg.models.decode_heads", "mmseg.models.decode_heads.decode_head"]
    saved = {n: sys.modules.get(n) for n in names}
    mods = {n: types.ModuleType(n) for n in names}
    cnn = mods["mmcv.cnn"]
    cnn.ConvModule, cnn.build_norm_layer, cnn.build_activation_layer = ConvModule, build_norm_layer, build_activation_layer
    cnn.build_conv_layer = build_conv_layer
    cnn.Conv2d = nn.Conv2d
    for k in ("constant_init", "kaiming_init", "trunc_normal_init", "normal_init"):
        setattr(mods["mmcv.cnn.utils.weight_init"], k, _no_init)
    mods["mmcv.runner"].BaseModule = BaseModule
    mods["mmengine.runner"].CheckpointLoader = None  # PIDNet's init_weights only
    mods["mmseg.models.builder"].BACKBONES = mods["mmseg.models.builder"].HEADS = registry
    mods["mmengine.model"].BaseModule = BaseModule
    mods["mmengine.model"].Sequential = nn.Sequential
    mods["mmengine.model"].ModuleList = nn.ModuleList
    mods["mmengine.model.utils"]._BatchNormXd = _BatchNormXd
    mods["mmseg.registry"].MODELS = registry
    for k in ("OptConfigType", "ConfigType", "OptMultiConfig", "MultiConfig", "SampleList", "OptSampleList"):
        setattr(mods["mmseg.utils"], k, Any)
    mu = mods["mmseg.models.utils"]
    mu.resize = resize
    mods["mmseg.models.losses"].accuracy = _accuracy
    mods["mmseg.models.decode_heads.decode_head"].BaseDecodeHead = BaseDecodeHead
    for parent, child in (("mmcv", "runner"), ("mmcv.cnn", "utils"), ("mmcv.cnn.utils", "weight_init"),
                          ("mmengine", "runner"), ("mmseg.models", "builder"), ("mmcv", "cnn"), ("mmengine", "model"), ("mmseg", "registry"), ("mmseg", "utils"),
                          ("mmseg", "models"), ("mmseg.models", "utils"), ("mmseg.models", "losses"),
                          ("mmseg.models", "decode_heads"), ("mmseg.models.decode_heads", "decode_head")):
        setattr(mods[parent], child, mods[f"{parent}.{child}"])
    setattr(mods["mmengine.model"], "utils", mods["mmengine.model.utils"])
    sys.modules.update(mods)
    try:
        for fname in ("basic_block.py", "ppm.py"):
            path = mmseg_root / "models" / "utils" / fname
            if path.exists():
                ns = _exec_file(path, f"mmseg.models.utils.{path.stem}")
                for k, v in vars(ns).items():
                    if isinstance(v, type) and issubclass(v, nn.Module):
                        setattr(mu, k, v)
        yield registry
    finally:
        for n, m in saved.items():
            if m is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = m


def _exec_file(path: Path, name: str) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _find_class_file(folder: Path, cls: str) -> Path:
    pat = re.compile(rf"^class\s+{re.escape(cls)}\s*\(", re.M)
    hits = [p for p in sorted(folder.glob("*.py")) if pat.search(p.read_text(errors="ignore"))]
    if not hits:
        raise FileNotFoundError(f"no file under {folder} defines class {cls}")
    return hits[0]


# --------------------------------------------------------------------------------------------
# config text -> model spec (no code execution)
# --------------------------------------------------------------------------------------------

def parse_config_text(text: str) -> Dict[str, Any]:
    """Evaluate the top-level assignments of an mmengine config text with a restricted literal
    evaluator: literals, ``dict(...)``/``list``/``tuple``, names assigned earlier, unary minus and
    ``+ - * / //`` on numbers. Anything else (calls, attributes, ``_base_`` inheritance) is skipped
    for that assignment. Returns ``{name: value}``."""
    tree = ast.parse(text)
    env: Dict[str, Any] = {}

    def ev(node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, (ast.List, ast.Tuple)):
            vals = [ev(e) for e in node.elts]
            return vals if isinstance(node, ast.List) else tuple(vals)
        if isinstance(node, ast.Dict):
            return {ev(k): ev(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.Name):
            if node.id in env:
                return env[node.id]
            if node.id in ("True", "False", "None"):
                return {"True": True, "False": False, "None": None}[node.id]
            raise ValueError(f"unknown name {node.id}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict" and not node.args:
            return {kw.arg: ev(kw.value) for kw in node.keywords if kw.arg is not None}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv)):
            a, b = ev(node.left), ev(node.right)
            ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
                   ast.Div: lambda: a / b, ast.FloorDiv: lambda: a // b}
            return ops[type(node.op)]()
        raise ValueError(f"unsupported expression {type(node).__name__}")

    for stmt in tree.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            try:
                env[stmt.targets[0].id] = ev(stmt.value)
            except (ValueError, KeyError, TypeError, ZeroDivisionError):
                continue
    return env


def spec_from_checkpoint(ckpt: Mapping[str, Any]) -> Dict[str, Any]:
    meta = ckpt.get("meta") or {}
    text = meta.get("cfg") if isinstance(meta, Mapping) else None
    if not isinstance(text, str):
        raise KeyError("checkpoint has no meta['cfg'] config text: pass the model spec explicitly")
    cfg = parse_config_text(text)
    if "model" not in cfg:
        raise KeyError("the checkpoint's config text has no parsable `model = dict(...)`")
    return cfg["model"]


# --------------------------------------------------------------------------------------------
# checkpoints: tensors only, never arbitrary code
# --------------------------------------------------------------------------------------------

class _Stub:
    """Placeholder for a pickled object of a class we do not import (mmengine's HistoryBuffer,
    message-hub state, ...): it swallows its constructor arguments and state."""

    def __init__(self, *args, **kwargs):
        self.args, self.kwargs = args, kwargs

    def __setstate__(self, state):
        self.state = state

    def __call__(self, *args, **kwargs):
        return _Stub(*args, **kwargs)


_SAFE_PREFIXES = ("torch", "collections", "numpy", "_codecs")


def load_checkpoint_restricted(path: Union[str, Path]) -> Dict[str, Any]:
    """Load an mmengine / mmseg checkpoint without running pickled code: ``weights_only=True``
    first; if the file holds other objects (mmengine's ``HistoryBuffer`` in ``message_hub``,
    ``builtins.getattr`` references), a restricted unpickler maps every class outside torch /
    collections / numpy to an inert stub. Tensors and plain containers come back intact."""
    import pickle

    path = Path(path).expanduser()
    try:
        return torch.load(str(path), map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001 - fall back to the restricted unpickler below
        pass

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module.split(".")[0] in _SAFE_PREFIXES and module.split(".")[0] != "numpy":
                return super().find_class(module, name)
            if module.startswith("numpy") and (name in ("dtype", "ndarray", "_reconstruct", "scalar")
                                               or module.endswith("multiarray")):
                return super().find_class(module, name)
            return _Stub

    restricted = types.SimpleNamespace(Unpickler=_Unpickler, load=lambda f, **kw: _Unpickler(f, **kw).load(),
                                       __name__="restricted_pickle")
    return torch.load(str(path), map_location="cpu", weights_only=False, pickle_module=restricted)


# --------------------------------------------------------------------------------------------
# building and wrapping
# --------------------------------------------------------------------------------------------

def load_mmseg_model(mmseg_root: Union[str, Path], spec: Mapping[str, Any]) -> Tuple[nn.Module, nn.Module]:
    """Build ``(backbone, decode_head)`` from an ``EncoderDecoder`` spec, running the clone's own
    backbone and head files against the stand-ins. Auxiliary heads are not built."""
    root = Path(mmseg_root).expanduser()
    if not (root / "models" / "backbones").is_dir():
        raise FileNotFoundError(f"{root} is not an mmseg package folder (no models/backbones)")
    spec = dict(spec)
    if spec.get("type", "EncoderDecoder") != "EncoderDecoder":
        raise NotImplementedError(f"segmentor {spec.get('type')!r}: only EncoderDecoder is supported")
    bb_cfg, head_cfg = dict(spec["backbone"]), dict(spec["decode_head"])
    with _stand_ins(root):
        bb_cls = bb_cfg.pop("type")
        head_cls = head_cfg.pop("type")
        bb_mod = _exec_file(_find_class_file(root / "models" / "backbones", bb_cls), f"mmseg.models.backbones.{bb_cls}")
        head_mod = _exec_file(_find_class_file(root / "models" / "decode_heads", head_cls),
                              f"mmseg.models.decode_heads.{head_cls}")
        for k in ("init_cfg", "pretrained"):
            bb_cfg.pop(k, None)
        head_cfg.pop("loss_decode", None)
        head_cfg.pop("sampler", None)
        backbone = getattr(bb_mod, bb_cls)(**bb_cfg)
        head = getattr(head_mod, head_cls)(**head_cfg)
    return backbone, head


def switch_to_deploy(model: nn.Module) -> int:
    """Merge multi-path blocks into single convolutions (GCNet, RDRNet), in place. Only the outermost
    ``switch_to_deploy()`` on each path is called: upstream's versions already merge their inner blocks, and
    calling those again fails. Returns how many were switched."""
    n = 0
    for child in list(model.children()):
        fn = getattr(child, "switch_to_deploy", None)
        if callable(fn):
            fn()
            n += 1
        else:
            n += switch_to_deploy(child)
    return n


class MMSegBackbone(nn.Module):
    """An mmseg ``EncoderDecoder`` (backbone + decode head) behind the ``SegmentationBackbone``
    contract: RGB in ``[0, 1]`` in, logits at ``output_stride`` out. Normalisation and channel
    order follow the spec's ``data_preprocessor`` (mmseg normalises 0-255 images)."""

    align_corners = False
    output_stride = 8

    def __init__(self, backbone: nn.Module, head: nn.Module, mean: Sequence[float], std: Sequence[float],
                 bgr_to_rgb: bool = True, size_divisor: int = 32, name: str = "mmseg"):
        super().__init__()
        self.backbone, self.decode_head = backbone, head
        self.num_classes = int(head.out_channels)
        self.align_corners = bool(getattr(head, "align_corners", False))
        self.size_divisor = int(size_divisor)
        self.name = name
        # mmseg normalises 0-255 pixels; our frames are in [0, 1]
        self.mean = tuple(float(v) / 255.0 for v in mean)
        self.std = tuple(float(v) / 255.0 for v in std)
        # bgr_to_rgb True: files are read BGR and flipped, so the network sees RGB (ours already is)
        self.flip_channels = not bgr_to_rgb
        self.register_buffer("_mean", torch.tensor(self.mean).view(1, -1, 1, 1), persistent=False)
        self.register_buffer("_std", torch.tensor(self.std).view(1, -1, 1, 1), persistent=False)
        self.weights_info: Dict[str, Any] = {"source": None}
        self.eval()

    @classmethod
    def from_spec(cls, mmseg_root: Union[str, Path], spec: Mapping[str, Any], **kwargs) -> "MMSegBackbone":
        backbone, head = load_mmseg_model(mmseg_root, spec)
        pre = dict(spec.get("data_preprocessor") or {})
        mean = pre.get("mean", [123.675, 116.28, 103.53])
        std = pre.get("std", [58.395, 57.12, 57.375])
        name = f"{dict(spec['backbone'])['type']}+{dict(spec['decode_head'])['type']}"
        return cls(backbone, head, mean, std, bgr_to_rgb=bool(pre.get("bgr_to_rgb", True)), name=name, **kwargs)

    @classmethod
    def from_checkpoint(cls, mmseg_root: Union[str, Path], checkpoint: Union[str, Path],
                        spec: Optional[Mapping[str, Any]] = None, strict: bool = True, **kwargs) -> "MMSegBackbone":
        path = Path(checkpoint).expanduser()
        ckpt = load_checkpoint_restricted(path)
        spec = dict(spec) if spec is not None else spec_from_checkpoint(ckpt)
        model = cls.from_spec(mmseg_root, spec, **kwargs)
        report = model.load_state(ckpt.get("state_dict", ckpt), strict=strict)
        model.weights_info = {"source": str(path), "file": path.name, "load": report}
        return model

    def load_state(self, state: Mapping[str, torch.Tensor], strict: bool = True) -> Dict[str, Any]:
        """Load ``backbone.*`` / ``decode_head.*`` keys; auxiliary heads and the head's training-only
        branches (``decode_head.aux_*``) are dropped and reported."""
        state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
        own = self.state_dict()
        keep = {k: v for k, v in state.items() if k in own}
        dropped = sorted(k for k in state if k not in own)
        bad = [k for k in dropped if not (k.startswith("auxiliary_head.") or ".aux" in k or "loss" in k)]
        missing = sorted(k for k in own if k not in keep)
        if strict and (bad or missing):
            raise RuntimeError(f"checkpoint does not fit: unexpected {bad[:8]} missing {missing[:8]}")
        shape_bad = [k for k, v in keep.items() if tuple(v.shape) != tuple(own[k].shape)]
        if shape_bad:
            raise RuntimeError(f"shape mismatch for {shape_bad[:8]}")
        self.load_state_dict(keep, strict=False)
        return {"loaded": len(keep), "dropped": dropped, "missing": missing}

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = images.flip(1) if self.flip_channels else images
        x = pad_to_multiple(normalize(x, self._mean, self._std), self.size_divisor)
        out = self.decode_head(self.backbone(x))
        if isinstance(out, (list, tuple)):  # several maps at eval: the first with one channel per class
            out = next(o for o in out if o.shape[1] == self.num_classes)  # (SCTNet returns (features, logits))
        return out

    def describe(self) -> Dict[str, Any]:
        return {"type": f"mmseg:{self.name}", "num_classes": self.num_classes, "output_stride": self.output_stride,
                "align_corners": self.align_corners,
                "normalization": {"mean": list(self.mean), "std": list(self.std), "flip_channels": self.flip_channels},
                "params": sum(p.numel() for p in self.parameters()), "weights": self.weights_info}
