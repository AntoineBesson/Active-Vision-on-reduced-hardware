#!/usr/bin/env python3
"""T4 latency of every envelope model, in PyTorch and as a TensorRT engine (plan section 8, criterion 2).

    python -m scripts.envelope_latency --session env-s1 --parts pidnet_s        # on a Colab T4
    python -m scripts.envelope_latency --report results/warp_seg/envelope_t4    # table from the JSON files

Every model is cut at the same place:

    frame (1, 3, 1024, 2048) FP16 on the GPU -> ``pre`` -> ``core`` -> (1, 1024, 2048) labels

* ``pre``: the antialiased resize to the input size (all baselines and U), or our warp front end (W1, W2). It is
  always PyTorch in a CUDA graph (TensorRT has no antialiased resize).
* ``core``: normalisation, network, logits upsampled to the frame (or unwarped), argmax.

Two levels per case: ``torch`` = pre + core in one CUDA graph, FP16, BatchNorm folded (the pre-registered
protocol, as ``gate0_warp_dinov3.py``); ``trt`` = the pre graph, then core as a TensorRT FP16 engine on the same
CUDA stream. A core that cannot be captured is timed eager and labelled so; one that cannot become an engine
keeps its error, and its PyTorch time is what the TensorRT table must show, labelled (plan: deployment check).

Weights are random (latency depends on shapes, not values); only the LightlyTrain EoMT and YOLO26 packages load
their own public files. So this script says nothing on accuracy, including any loss from FP16 engines.

A part is one model at all its input sizes, timed in interleaved rounds with the anchors (PIDNet-S at 0.75 and
1.0). Each part writes ``<out>/<session>/<part>.json``; engines are cached in ``--engine-dir`` (keyed by GPU,
driver, TensorRT version and the ONNX file's hash) so later sessions skip the slow builds.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import hashlib
import json
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import REPO_ROOT, ensure_src_on_path  # noqa: E402

ensure_src_on_path()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scripts.gate0_warp_dinov3 import FRAME, FULL, HEIGHTS, QUICK, _interleaved, count_bn, fold_bn  # noqa: E402

SCALES = (0.25, 0.375, 0.5, 0.75, 1.0)
ANCHORS = ("pidnet_s@0.75", "pidnet_s@1")
OURS = ("ours_U", "ours_W1", "ours_W2")
CONV_WIDTHS, CONV_HEIGHTS = (128, 96), (640, 768, 896)  # ConvSegNet, plan of 2026-12-22
MODELS_FILE = REPO_ROOT / "configs" / "envelope_baselines.json"
SPECS_FILE = REPO_ROOT / "configs" / "envelope_mmseg_specs.json"


# --------------------------------------------------------------------------- #
# Models: name + size -> (pre, core, info)
# --------------------------------------------------------------------------- #
class Core(nn.Module):
    """Small image -> labels: network, logits to the frame size, argmax."""

    def __init__(self, net: nn.Module, logits: Callable[[torch.Tensor], torch.Tensor], align_corners: bool = False,
                 stride: Optional[int] = None, mean=None, std=None):
        super().__init__()
        # buffers, not constants made per frame: a CPU-to-GPU copy in the forward blocks CUDA-graph capture
        if mean is not None:
            self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.net, self._logits, self.align_corners, self.stride = net, logits, align_corners, stride

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self._logits(x)
        if self.stride is not None:  # our wrappers: the harness's own rule
            from models.utils import upsample_logits

            up = upsample_logits(logits, FRAME, self.stride, self.align_corners, input_size=tuple(x.shape[-2:]))
        else:
            up = F.interpolate(logits, size=FRAME, mode="bilinear", align_corners=self.align_corners)
        return up.argmax(1).to(torch.int32)


class OursCore(nn.Module):
    """Our model after its front end. Fixed geometry (U, W1) is baked in; W2's comes in as inputs."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, image, log_scale, coords, token_log_scale, gy=None, gx=None):
        from warp_seg.frontend import WarpOut

        front = self.net.front
        grid = None if gy is None else (gy, gx)
        try:
            self.net.front = _Fixed(WarpOut(image, log_scale, coords, token_log_scale, grid))
            return self.net(image).to(torch.int32)
        finally:
            self.net.front = front


class _Fixed(nn.Module):
    def __init__(self, out):
        super().__init__()
        self.out = out

    def forward(self, _frame):
        return self.out


def _first(out):
    return out[0] if isinstance(out, (list, tuple)) else out


def _entry(name: str) -> Dict[str, Any]:
    for e in json.loads(MODELS_FILE.read_text())["models"]:
        if e["name"] == name:
            return e
    raise ValueError(f"unknown model {name!r}")


def all_parts() -> List[str]:
    return [e["name"] for e in json.loads(MODELS_FILE.read_text())["models"]] + list(OURS)


def conv_parts() -> List[str]:
    """Our convolutional candidates, ``conv_<U|W1>_<encoder>_<decoder width>``; not in ``all_parts``."""
    from warp_seg.convseg import ENCODERS

    return [f"conv_{m}_{e}_{w}" for w in CONV_WIDTHS for e in ENCODERS for m in ("U", "W1")]


def sizes(part: str, quick: bool = False) -> Tuple[float, ...]:
    if part.startswith("conv_"):
        return CONV_HEIGHTS[:1] if quick else CONV_HEIGHTS
    if part in OURS:
        return (384, 512) if quick else HEIGHTS
    return (0.5, 1.0) if quick else SCALES


def _plain_bn(module: nn.Module) -> nn.Module:
    """SyncBatchNorm -> BatchNorm2d (same maths on one GPU), so that it can be folded and counted."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SyncBatchNorm):
            bn = nn.BatchNorm2d(child.num_features, eps=child.eps, momentum=child.momentum, affine=child.affine,
                                track_running_stats=child.track_running_stats)
            bn.load_state_dict(child.state_dict())
            setattr(module, name, bn.eval())
        else:
            _plain_bn(child)
    return module


def _deployed(core: Core, fold: Callable[[], None], in_hw: Tuple[int, int], tol: float = 2e-3) -> Core:
    """Run ``fold`` (deployment form: merged paths, folded BatchNorms) and check that the logits did not change:
    tracing a module can silently drop a branch, which would time a different network."""
    x = torch.rand(1, 3, *in_hw)
    with torch.no_grad():
        before = core._logits(x)
        fold()
        after = core._logits(x)
    err = float((before - after).abs().max() / before.abs().max().clamp(min=1e-6))
    if before.shape != after.shape or not err < tol:
        raise RuntimeError(f"folding changed the logits (relative error {err:.1e})")
    core.fold_error = err
    return core


def _baseline_core(e: Mapping[str, Any], in_hw: Tuple[int, int], ext: Path) -> Core:
    from models.utils import IMAGENET_MEAN, IMAGENET_STD

    kind = e["kind"]
    if kind == "mmseg":
        from models.mmseg_compat import MMSegBackbone, switch_to_deploy

        root = ext / e["root"].split("avrh_ext/", 1)[1]
        net = _plain_bn(MMSegBackbone.from_spec(root, json.loads(SPECS_FILE.read_text())[e["name"]]).eval())

        def fold():
            switch_to_deploy(net)
            net.backbone = fold_bn(net.backbone)
            for name, child in list(net.decode_head.named_children()):  # the head itself tests its input's type,
                if any(isinstance(m, nn.BatchNorm2d) for m in child.modules()) and not isinstance(child, nn.BatchNorm2d):
                    setattr(net.decode_head, name, fold_bn(child))  # which tracing would freeze: fold its children
            head = net.decode_head
            if type(head).__name__ == "SCTHead":  # conv1 -> bn2, two plain children of the head
                from torch.nn.utils.fusion import fuse_conv_bn_eval

                head.conv1, head.bn2 = fuse_conv_bn_eval(head.conv1, head.bn2), nn.Identity()

        return _deployed(Core(net, net, net.align_corners, net.output_stride), fold, (256, 512))
    if kind == "dfine":
        from dfine_seg.model.dfine import build_model

        net = build_model(e["size"], 19, False, "cpu", img_size=list(in_hw), task="sem_seg").eval()
        core = Core(net, lambda x: core.net(x)["sem_seg_logits"])

        def fold():
            net.deploy()
            core.net = fold_bn(net)

        return _deployed(core, fold, in_hw)
    if kind == "eomt":
        import lightly_train

        local = Path(e["checkpoint"]).expanduser()
        net = lightly_train.load_model(str(local) if local.exists() else "dinov3/vits16-eomt-cityscapes",
                                       device="cpu").eval()
        core = Core(net, lambda x: net._forward_logits(core.norm(x)), mean=net.image_normalize["mean"],
                    std=net.image_normalize["std"])
        return core
    if kind == "yolo_sem":
        from ultralytics import YOLO

        net = YOLO(Path(e["checkpoint"]).name).model.float().eval()
        for p in net.parameters():
            p.requires_grad_(False)
        core = Core(net, lambda x: _first(core.net(x)))

        def fold():
            core.net = net.fuse(verbose=False)

        return _deployed(core, fold, (256, 512))
    if kind == "efficientvit":
        repo = str(ext / "efficientvit")
        if repo not in sys.path:
            sys.path.insert(0, repo)
        from efficientvit.seg_model_zoo import create_efficientvit_seg_model

        net = create_efficientvit_seg_model(e["model"], pretrained=False).eval()
        core = Core(net, lambda x: core.net(core.norm(x)), mean=IMAGENET_MEAN, std=IMAGENET_STD)

        def fold():
            core.net = fold_bn(net)
            # upstream computes the attention sums and the upsampling in FP32 and leaves the way back to FP16 to
            # autocast; in a plain FP16 model that cast is ours to add
            for m in core.net.modules():
                if hasattr(m, "relu_linear_att"):
                    m.relu_linear_att = lambda q, f=m.relu_linear_att: f(q).to(q.dtype)
                elif type(m).__name__ == "UpSampleLayer":
                    m.register_forward_hook(lambda _m, xs, out: out.to(xs[0].dtype))

        return _deployed(core, fold, (256, 512))
    from models.registry import build_backbone  # our ports: PIDNet-S, BiSeNetV2, SegFormer

    net = build_backbone({"type": kind, "allow_random_init": True}).eval()

    def fold():
        net.net = fold_bn(net.net)

    return _deployed(Core(net, net, net.align_corners, net.output_stride), fold, (256, 512))


def _move_plain_tensors(net: nn.Module, like: torch.Tensor) -> None:
    """D-FINE keeps its position embeddings as plain attributes, which ``.to()`` misses."""
    for m in net.modules():
        for k in [k for k, v in vars(m).items() if k.startswith("pos_embed") and torch.is_tensor(v)]:
            v = getattr(m, k)
            setattr(m, k, v.to(like.device, like.dtype if v.is_floating_point() else v.dtype))


def build(part: str, size: float, device: str, dtype: torch.dtype, ext: Path):
    """``(pre, core, info)``; ``pre(frame)`` returns the tuple of ``core``'s inputs."""
    if part in OURS or part.startswith("conv_"):
        h = int(size)
        if part in OURS:
            from warp_seg.model import WarpDINOv3SegNet

            net: nn.Module = WarpDINOv3SegNet(mode=part[5:], warp_hw=(h, 2 * h))
        else:
            from warp_seg.convseg import ConvSegNet

            mode, rest = part[5:].split("_", 1)
            encoder, width = rest.rsplit("_", 1)
            net = ConvSegNet(mode=mode, warp_hw=(h, 2 * h), encoder=encoder, dec_ch=int(width))
        net = net.eval().fuse_bn().to(device=device, dtype=dtype).eval()
        core: nn.Module = OursCore(net)
        front = net.front

        def pre(frame):
            w = front(frame)
            out = (w.image, w.log_scale, w.coords, w.token_log_scale)
            return out if w.grid is None else (*out, *w.grid)

        in_hw = (h, 2 * h)
    else:
        in_hw = tuple(max(1, round(v * size)) for v in FRAME)
        core = _baseline_core(_entry(part), in_hw, ext).to(device=device, dtype=dtype).eval()
        _move_plain_tensors(core, torch.zeros((), device=device, dtype=dtype))

        def pre(frame):
            from foveation.ops import downsample

            return (downsample(frame, size),)

    params = {id(p): p.numel() for p in core.parameters()}
    return pre, core, {"model": part, "size": size, "input_hw": list(in_hw), "params_m": sum(params.values()) / 1e6,
                       "bn_left": count_bn(core), "fold_error": getattr(core, "fold_error", None)}


# --------------------------------------------------------------------------- #
# TensorRT
# --------------------------------------------------------------------------- #
class CastIn(nn.Module):
    """ONNX view of a core: FP16 inputs (what ``pre`` hands over), FP32 inside; TensorRT picks FP16 itself."""

    def __init__(self, core: nn.Module):
        super().__init__()
        self.core = core

    def forward(self, *xs):
        return self.core(*[x.float() if x.is_floating_point() else x for x in xs])


def export_onnx(core: nn.Module, inputs: Tuple[torch.Tensor, ...], path: Path) -> List[str]:
    """Export an FP32 core; returns the names of the inputs the graph really uses."""
    import onnx

    names = [f"in{i}" for i in range(len(inputs))]
    with torch.no_grad():
        torch.onnx.export(CastIn(core), tuple(inputs), str(path), input_names=names, output_names=["labels"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
    model = onnx.load(str(path))
    try:  # folds the shape arithmetic some models trace (TensorRT wants static resizes)
        from onnxsim import simplify

        simplified, ok = simplify(model)
        model = simplified if ok else model
    except Exception as e:
        print(f"    onnxsim skipped: {type(e).__name__}: {str(e)[:120]}", flush=True)
    onnx.save(model, str(path))
    used = {i for n in model.graph.node for i in n.input}
    keep = [i for i in model.graph.input if i.name in used]
    if len(keep) != len(model.graph.input):  # e.g. U ignores the grid: an unused input is an error for TensorRT
        del model.graph.input[:]
        model.graph.input.extend(keep)
        onnx.save(model, str(path))
    return [i.name for i in keep]


def build_engine(onnx_path: Path, engine_dir: Path, gpu_key: str, parse_only: bool = False) -> Tuple[bytes, Dict[str, Any]]:
    import tensorrt as trt

    digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
    key = hashlib.sha256(f"{gpu_key}|{trt.__version__}|{digest}".encode()).hexdigest()[:20]
    cached = engine_dir / f"{key}.engine"
    if cached.exists() and not parse_only:
        return cached.read_bytes(), {"engine_cached": True, "engine_key": key}
    t0 = time.time()
    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network()
    parser = trt.OnnxParser(network, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError("ONNX parse: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors))[:600])
    if parse_only:
        return b"", {"parse_s": round(time.time() - t0, 1)}
    cfg = builder.create_builder_config()
    cfg.set_flag(trt.BuilderFlag.FP16)
    blob = builder.build_serialized_network(network, cfg)
    if blob is None:
        raise RuntimeError("TensorRT returned no engine (see the log)")
    blob = bytes(blob)
    engine_dir.mkdir(parents=True, exist_ok=True)
    tmp = cached.with_suffix(".tmp")
    tmp.write_bytes(blob)
    tmp.replace(cached)
    return blob, {"engine_cached": False, "engine_key": key, "build_s": round(time.time() - t0, 1)}


class Engine:
    """A TensorRT engine bound to fixed torch tensors, run on torch's current CUDA stream."""

    def __init__(self, blob: bytes, inputs: Dict[str, torch.Tensor]):
        import tensorrt as trt

        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(blob)
        if self.engine is None:
            raise RuntimeError("engine does not load on this GPU")
        self.ctx = self.engine.create_execution_context()
        self.tensors = dict(inputs)
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.OUTPUT:
                if self.engine.get_tensor_dtype(name) != trt.DataType.INT32:
                    raise RuntimeError(f"{name}: expected INT32 labels")
                self.tensors[name] = self.out = torch.zeros(shape, dtype=torch.int32, device="cuda")
            else:
                t = self.tensors[name]
                want = {torch.float16: trt.DataType.HALF, torch.float32: trt.DataType.FLOAT}[t.dtype]
                if tuple(t.shape) != shape or self.engine.get_tensor_dtype(name) != want or not t.is_contiguous():
                    raise RuntimeError(f"{name}: tensor {tuple(t.shape)} {t.dtype} does not fit the engine")
            self.ctx.set_tensor_address(name, self.tensors[name].data_ptr())

    def __call__(self) -> torch.Tensor:
        if not self.ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream):
            raise RuntimeError("engine execution failed")
        return self.out


# --------------------------------------------------------------------------- #
# Cases
# --------------------------------------------------------------------------- #
def torch_case(part: str, size: float, frame: torch.Tensor, ext: Path) -> Tuple[Callable, Dict[str, Any]]:
    from eval.gpu_timing import cuda_graph

    pre, core, rec = build(part, size, "cuda", torch.float16, ext)

    def fn(x):
        return core(*pre(x))

    with torch.no_grad():
        out = fn(frame)
    if list(out.shape) != [1, *FRAME]:
        raise RuntimeError(f"output {list(out.shape)}")
    try:
        run = cuda_graph(fn, frame)
        run.keep_alive = (pre, core)
        run()
        torch.cuda.synchronize()
        rec["level"] = "graph"
    except Exception as e:
        torch.cuda.synchronize()
        rec.update({"level": "eager", "graph_error": f"{type(e).__name__}: {str(e)[:300]}"})
        run = lambda: fn(frame)  # noqa: E731
    return run, rec


def trt_case(part: str, size: float, frame: torch.Tensor, ext: Path, work: Path, engine_dir: Path,
             gpu_key: str, parse_only: bool = False) -> Tuple[Optional[Callable], Dict[str, Any]]:
    from eval.gpu_timing import cuda_graph

    torch.manual_seed(0)  # same random weights in every session: same ONNX file, so the engine cache is found
    pre16, core16, _ = build(part, size, "cuda", torch.float16, ext)
    del core16
    # the FP16 front end that feeds the engine, captured in a CUDA graph
    run_pre = cuda_graph(lambda x: tuple(t.contiguous() for t in pre16(x)), frame)
    run_pre.keep_alive = pre16
    fed = run_pre()
    torch.cuda.synchronize()
    torch.manual_seed(0)
    _, core, rec = build(part, size, "cuda", torch.float32, ext)
    onnx_path = work / f"{part}_{size:g}.onnx"
    with torch.no_grad():
        want = CastIn(core)(*fed).cpu()  # FP32 PyTorch labels on the very same inputs
    names = export_onnx(core, fed, onnx_path)
    del core
    gc.collect()
    torch.cuda.empty_cache()
    try:
        blob, info = build_engine(onnx_path, engine_dir, gpu_key, parse_only)
    finally:
        onnx_path.unlink(missing_ok=True)
    rec.update(info)
    if parse_only:
        return None, {**rec, "level": "parsed"}
    engine = Engine(blob, {n: fed[int(n[2:])] for n in names})

    def run():
        run_pre()
        return engine()

    out = run()
    torch.cuda.synchronize()
    if list(out.shape) != [1, *FRAME]:
        raise RuntimeError(f"output {list(out.shape)}")
    # conversion check: share of pixels with FP32 PyTorch's label (random weights leave many near-ties)
    rec["label_agreement"] = round(float((out.cpu() == want).float().mean()), 4)
    rec["level"] = "trt_fp16"
    return run, rec


def run_part(part: str, levels: List[str], quick: bool, telemetry, cfg, ext: Path, work: Path, engine_dir: Path,
             gpu_key: str, max_live: int = 7, only_sizes: Optional[Tuple[float, ...]] = None) -> Dict[str, Any]:
    """Time one model: per level, its sizes and the anchors of that level in the same rounds."""
    torch.manual_seed(0)
    frame = torch.rand(1, 3, *FRAME, device="cuda").half()
    total = torch.cuda.get_device_properties(0).total_memory
    records: Dict[str, Dict[str, Any]] = {}
    for level in levels:
        todo = [f"{part}@{s:g}" for s in (only_sizes or sizes(part, quick))]
        sub = 0
        while todo:
            configs: Dict[str, Callable] = {}

            def add(case: str, key: str) -> None:
                name, size = case.split("@")
                t0 = time.time()
                try:
                    args = (name, float(size), frame, ext)
                    run, rec = (torch_case(*args) if level == "torch" else
                                trt_case(*args, work, engine_dir, gpu_key, parse_only=level == "parse"))
                    if run is not None:
                        configs[key] = run
                except Exception as e:
                    rec = {"model": name, "size": float(size), "error": f"{type(e).__name__}: {str(e)[:600]}"}
                    traceback.print_exc(limit=-3)
                rec.update({"backend": level, "subchunk": sub, "anchor": key.startswith("anchor/")})
                records[key] = rec
                print(f"  {key:<34} {rec.get('error') or rec['level']} {rec.get('label_agreement', '')} ({time.time() - t0:.0f} s)", flush=True)

            for a in ANCHORS if level != "parse" else ():
                add(a, f"anchor/{level}/{a}#{sub}")
            while todo:
                case = todo.pop(0)
                add(case, f"{level}/{case}")
                if len(configs) >= max_live or torch.cuda.memory_reserved() > 0.6 * total:
                    break
            timed = {} if not configs else _interleaved(configs, cfg["rounds"], cfg["iters"], cfg["warmup"], telemetry,
                                        cfg["round_warmup"])
            for name, t in timed.items():
                records[name].update({"timing": t, "median_ms": t["cuda_event"]["median_ms"],
                                      "p95_ms": t["cuda_event"]["p95_ms"]})
                print(f"    {name:<34} {records[name]['median_ms']:8.2f} ms", flush=True)
            del configs
            gc.collect()
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            sub += 1
    return records


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def load_parts(root: Path) -> List[Dict[str, Any]]:
    return [json.loads(p.read_text()) for p in sorted(Path(root).rglob("*.json"))]


def report(parts: List[Dict[str, Any]]) -> str:
    """One row per model and size: median over sessions of the median latency, both backends."""
    ms: Dict[Tuple[str, float], Dict[str, List[float]]] = {}
    notes: Dict[Tuple[str, float], set] = {}
    for p in parts:
        for r in p["cases"].values():
            if r.get("anchor"):
                continue
            k = (r["model"], r["size"])
            ms.setdefault(k, {})
            if "median_ms" in r:
                ms[k].setdefault(r["backend"], []).append(r["median_ms"])
                if r["level"] == "eager":
                    notes.setdefault(k, set()).add("PyTorch eager")
                if r.get("label_agreement", 1.0) < 0.95:
                    notes.setdefault(k, set()).add(f"check: engine agrees on {100 * r['label_agreement']:.0f}% of pixels")
            elif r.get("level") != "parsed":
                notes.setdefault(k, set()).add(f"no {r['backend']}: {r.get('error', '?')[:80]}")
    order = {n: i for i, n in enumerate(all_parts())}
    lines = [f"sessions: {', '.join(sorted({p['session'] for p in parts}))}; GPU: "
             f"{', '.join(sorted({str(p['environment'].get('gpu')) for p in parts}))}", "",
             f"{'model':<22} {'input':>6} {'PyTorch ms':>10} {'TensorRT ms':>11} {'n':>3}  note"]
    for k in sorted(ms, key=lambda k: (order.get(k[0], 99), k[1])):
        cell = [f"{statistics.median(ms[k][b]):.2f}" if ms[k].get(b) else "-" for b in ("torch", "trt")]
        n = max((len(v) for v in ms[k].values()), default=0)
        lines.append(f"{k[0]:<22} {k[1]:>6g} {cell[0]:>10} {cell[1]:>11} {n:>3}  {'; '.join(sorted(notes.get(k, ())))}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default="dev")
    p.add_argument("--parts", default="all", help="comma-separated models, or 'all'")
    p.add_argument("--sizes", default=None, help="comma-separated sizes to time instead of each part's own list")
    p.add_argument("--levels", default="torch,trt",
                   help="torch, trt; 'parse' = export and TensorRT's parser only, no engine (GPUs TensorRT refuses)")
    p.add_argument("--out", default=str(REPO_ROOT / "experiments" / "warp_seg" / "envelope_t4"))
    p.add_argument("--ext", default="~/avrh_ext", help="folder with the GCNet, SCTNet and efficientvit clones")
    p.add_argument("--engine-dir", default=None, help="engine cache (default: <out>/engines)")
    p.add_argument("--work", default="/tmp/avrh_onnx")
    p.add_argument("--quick", action="store_true", help="two sizes, few iterations (smoke test)")
    p.add_argument("--strict-t4", action="store_true")
    p.add_argument("--list", action="store_true", help="print the part names and exit")
    p.add_argument("--report", default=None, help="folder of part JSON files: print the table and exit")
    a = p.parse_args(argv)
    if a.list:
        print("\n".join(all_parts()))
        return
    if a.report:
        print(report(load_parts(Path(a.report))))
        return
    import faulthandler

    from eval.gpu_timing import GpuTelemetry, gpu_environment

    faulthandler.enable()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (Colab: Runtime -> Change runtime type -> T4 GPU)")
    env = gpu_environment()
    if a.strict_t4 and "T4" not in str(env.get("gpu")):
        raise SystemExit(f"--strict-t4: got {env.get('gpu')}")
    levels = a.levels.split(",")
    if "trt" in levels or "parse" in levels:
        import tensorrt

        env["tensorrt"] = tensorrt.__version__
    torch.backends.cudnn.benchmark = True
    parts = all_parts() if a.parts == "all" else a.parts.split(",")
    unknown = [x for x in parts if x not in (*all_parts(), *conv_parts())]
    if unknown:
        raise SystemExit(f"unknown parts {unknown}")
    out = Path(a.out).expanduser() / a.session
    out.mkdir(parents=True, exist_ok=True)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    engines = Path(a.engine_dir).expanduser() if a.engine_dir else Path(a.out).expanduser() / "engines"
    cfg = QUICK if a.quick else FULL
    done = []
    with GpuTelemetry(0.02) as tel:
        for part in parts:
            print(f"== {part}", flush=True)
            started = _dt.datetime.now().isoformat(timespec="seconds")
            cases = run_part(part, levels, a.quick, tel, cfg, Path(a.ext).expanduser(), work, engines,
                             f"{env.get('gpu')}|{env.get('driver')}",
                             only_sizes=tuple(float(v) for v in a.sizes.split(",")) if a.sizes else None)
            res = {"session": a.session, "part": part, "started": started,
                   "finished": _dt.datetime.now().isoformat(timespec="seconds"), "quick": a.quick, "protocol": cfg,
                   "frame": list(FRAME), "environment": env, "cases": cases}
            tmp = out / f"{part}.tmp"
            tmp.write_text(json.dumps(res, indent=1))
            tmp.replace(out / f"{part}.json")  # present = this part is finished
            done.append(res)
    print(report(done))


if __name__ == "__main__":
    main()
