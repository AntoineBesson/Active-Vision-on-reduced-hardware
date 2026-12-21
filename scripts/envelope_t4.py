#!/usr/bin/env python3
"""T4 latency of the envelope baselines (plan section 8, criterion 2), PyTorch FP16 and TensorRT FP16.

    python -m scripts.envelope_t4 --session env-s1 --engines torch          # PyTorch FP16, every model
    python -m scripts.envelope_t4 --session env-s1 --engines trt --models pidnet_s,sctnet_b_seg50
    python -m scripts.envelope_t4 --report experiments/warp_seg/envelope/*.json
    python -m scripts.envelope_t4 --dry-run --models pidnet_s,bisenetv2   # CPU build + output check

Latency depends on shapes, dtype and kernels, not on weight values: models run with random weights
where their code allows it (EoMT needs its released checkpoint to build). Batch 1, random FP16
1024x2048 frame, end to end to (1, 1024, 2048) labels: antialiased resize to the scale, the network,
logits back to the frame, argmax. The resize and the label step are PyTorch in both engines; only the
network differs ("torch": FP16, BN folded / re-parameterised, CUDA graph; "trt": the same network
compiled by Torch-TensorRT (dynamo IR, FP16, static shape), CUDA graph where capture works).

Protocol as Gate 0 (scripts/gate0_warp_dinov3.py): interleaved timing with a per-round warm-up, NVML
telemetry, CUDA graphs in memory-bounded chunks, anchors PIDNet-S 0.75 / 1.0 (PyTorch) in every chunk.
Our own model (U at heights 384-576) is timed in the same session, in both engines.

mmseg-family models (DDRNet, RDRNet, GCNet, SCTNet, PIDNet-M/L in mmseg form) need a clone of their
repository (``--gcnet-root``, ``--sctnet-root``: the ``mmseg`` package folder) and their model spec in
``configs/envelope_specs.json`` (written on the cluster by ``baseline_val_curves inspect --spec-out``).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import REPO_ROOT, ensure_src_on_path  # noqa: E402

ensure_src_on_path()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scripts.gate0_warp_dinov3 import _interleaved, count_bn, fold_bn  # noqa: E402

FRAME = (1024, 2048)
SCALES = (0.25, 0.375, 0.5, 0.75, 1.0)
HEIGHTS = (384, 416, 448, 512, 576)
SPECS_FILE = REPO_ROOT / "configs" / "envelope_specs.json"
FULL = dict(rounds=5, iters=40, warmup=20, round_warmup=5)
QUICK = dict(rounds=2, iters=8, warmup=3, round_warmup=2)
ROOTS: Dict[str, Optional[str]] = {"gcnet": None, "sctnet": None, "efficientvit": None}

#: name -> (builder kind, argument): the criterion 2 hull, D-FINE-seg (reported) and ours
MODELS: Dict[str, Tuple[str, Any]] = {
    "pidnet_s": ("ours_port", "pidnet_s"), "bisenetv2": ("ours_port", "bisenetv2"),
    "pidnet_m": ("ours_port", "pidnet_m"), "pidnet_l": ("ours_port", "pidnet_l"),
    "ddrnet23_slim": ("mmseg", "gcnet"), "ddrnet23": ("mmseg", "gcnet"), "rdrnet_s_simple": ("mmseg", "gcnet"),
    "gcnet_s": ("mmseg", "gcnet"), "gcnet_m": ("mmseg", "gcnet"),
    "sctnet_s_seg50": ("mmseg", "sctnet"), "sctnet_s_seg75": ("mmseg", "sctnet"),
    "sctnet_b_seg50": ("mmseg", "sctnet"), "sctnet_b_seg75": ("mmseg", "sctnet"),
    "sctnet_b_seg100": ("mmseg", "sctnet"),
    "segformer_b0": ("ours_port", "segformer_b0"), "segformer_b2": ("ours_port", "segformer_b2"),
    "eomt_dinov3_vits16": ("eomt", "dinov3/vits16-eomt-cityscapes"),
    "yolo26n_sem": ("yolo", "n"), "yolo26s_sem": ("yolo", "s"), "yolo26m_sem": ("yolo", "m"),
    "efficientvit_seg_b0": ("efficientvit", "b0"), "efficientvit_seg_b1": ("efficientvit", "b1"),
    "efficientvit_seg_b2": ("efficientvit", "b2"),
    "dfine_n": ("dfine", "n"), "dfine_s": ("dfine", "s"),
    "ours_U": ("ours", "U"),
}
# SCTNet SegXX checkpoints share one architecture per size: time each architecture once
ARCH_ALIAS = {"sctnet_s_seg75": "sctnet_s_seg50", "sctnet_b_seg75": "sctnet_b_seg50", "sctnet_b_seg100": "sctnet_b_seg50"}


def _resize(frame: torch.Tensor, scale: float) -> torch.Tensor:
    if scale == 1.0:
        return frame
    size = (max(1, round(FRAME[0] * scale)), max(1, round(FRAME[1] * scale)))
    return F.interpolate(frame, size=size, mode="bilinear", align_corners=False, antialias=True)


def _labels(logits: torch.Tensor, in_hw: Tuple[int, int], divisor: int) -> torch.Tensor:
    """Logits covering the input padded to ``divisor`` -> (1, H, W) labels on the frame (same steps
    for every model)."""
    ph = -(-in_hw[0] // divisor) * divisor
    pw = -(-in_hw[1] // divisor) * divisor
    if tuple(logits.shape[-2:]) != (ph, pw):
        logits = F.interpolate(logits, size=(ph, pw), mode="bilinear", align_corners=False)
    logits = logits[..., : in_hw[0], : in_hw[1]]
    return F.interpolate(logits, size=FRAME, mode="bilinear", align_corners=False).argmax(1)


class _First(nn.Module):
    """Wrap a net whose eval forward returns a tuple / list / dict: keep the main logits tensor."""

    def __init__(self, net: nn.Module, key: Optional[str] = None):
        super().__init__()
        self.net, self.key = net, key

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        if self.key is not None:
            return out[self.key]
        while isinstance(out, (list, tuple)):
            out = out[0]
        return out


class _Normalize(nn.Module):
    def __init__(self, net: nn.Module, mean, std, divisor: int = 32):
        super().__init__()
        self.net, self.divisor = net, divisor
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        from models.utils import pad_to_multiple

        return self.net(pad_to_multiple((x - self.mean) / self.std, self.divisor))


# --------------------------------------------------------------------------------------------
# builders: (core module on the resized [0, 1] input, divisor of its padding, info)
# --------------------------------------------------------------------------------------------

def _build_ours_port(kind: str, scale: float):
    from models.registry import build_backbone

    net = build_backbone({"type": kind, "allow_random_init": True}).eval()
    bn0 = count_bn(net)
    if hasattr(net, "net"):
        net.net = fold_bn(net.net)
    div = getattr(net, "size_divisor", 32)
    return _First(net), div, {"bn_before": bn0, "bn_after": count_bn(net)}


def _build_mmseg(name: str, root_key: str, scale: float):
    from models.mmseg_compat import MMSegBackbone, switch_to_deploy

    root = ROOTS.get(root_key)
    if not root:
        raise RuntimeError(f"--{root_key}-root not given")
    specs = json.loads(SPECS_FILE.read_text()) if SPECS_FILE.exists() else {}
    spec = specs.get(ARCH_ALIAS.get(name, name)) or specs.get(name)
    if spec is None:
        raise RuntimeError(f"no spec for {name} in {SPECS_FILE.name}")
    net = MMSegBackbone.from_spec(root, spec).eval()
    n_dep = switch_to_deploy(net)  # GCNet / RDRNet: the authors' re-parameterised inference form
    bn0 = count_bn(net)
    net.backbone, net.decode_head = fold_bn(net.backbone), fold_bn(net.decode_head)
    return net, net.size_divisor, {"deploy_switched": n_dep, "bn_before": bn0, "bn_after": count_bn(net)}


def _build_yolo(size: str, scale: float):
    from ultralytics import YOLO

    net = YOLO(f"yolo26{size}-sem.yaml").model.eval()
    bn0 = count_bn(net)
    net = net.fuse(verbose=False)
    return _First(net), 32, {"bn_before": bn0, "bn_after": count_bn(net)}


def _build_efficientvit(size: str, scale: float):
    root = ROOTS.get("efficientvit")
    if not root:
        raise RuntimeError("--efficientvit-root not given")
    if root not in sys.path:
        sys.path.insert(0, root)
    from efficientvit.models.efficientvit.seg import efficientvit_seg_b0, efficientvit_seg_b1, efficientvit_seg_b2

    from models.utils import IMAGENET_MEAN, IMAGENET_STD

    net = {"b0": efficientvit_seg_b0, "b1": efficientvit_seg_b1, "b2": efficientvit_seg_b2}[size](dataset="cityscapes")
    bn0 = count_bn(net)
    net = fold_bn(net.eval())
    return _Normalize(_First(net), IMAGENET_MEAN, IMAGENET_STD), 32, {"bn_before": bn0, "bn_after": count_bn(net)}


def _build_dfine(size: str, scale: float):
    from dfine_seg.model.dfine import build_model

    in_hw = (max(1, round(FRAME[0] * scale)), max(1, round(FRAME[1] * scale)))
    net = build_model(size, 19, False, "cpu", img_size=list(in_hw), task="sem_seg").eval()
    bn0 = count_bn(net)
    net.deploy()
    net = fold_bn(net)
    return _First(net, key="sem_seg_logits"), 1, {"bn_before": bn0, "bn_after": count_bn(net), "pos_embed_fix": True}


def _build_eomt(model_name: str, scale: float):
    import lightly_train

    model = lightly_train.load_model(model_name, device="cpu").eval()
    mean, std = model.image_normalize["mean"], model.image_normalize["std"]

    class _Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.m = model
            self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
            self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)

        def forward(self, x):
            return self.m._forward_logits((x - self.mean) / self.std)[:, :-1]

    return _Core(), 16, {"note": "released checkpoint (needed to build), its own square-window tiling"}


BUILD = {"ours_port": lambda name, arg, s: _build_ours_port(arg, s), "mmseg": lambda name, arg, s: _build_mmseg(name, arg, s),
         "yolo": lambda name, arg, s: _build_yolo(arg, s), "efficientvit": lambda name, arg, s: _build_efficientvit(arg, s),
         "dfine": lambda name, arg, s: _build_dfine(arg, s), "eomt": lambda name, arg, s: _build_eomt(arg, s)}


def _move(core: nn.Module, device: str, half: bool) -> nn.Module:
    core = core.to(device)
    if half:
        core = core.half()
    for m in core.modules():  # D-FINE: precomputed position embeddings are plain attributes
        for k in [k for k, v in vars(m).items() if k.startswith("pos_embed") and torch.is_tensor(v)]:
            setattr(m, k, getattr(m, k).to(device=device, dtype=torch.float16 if half else torch.float32))
    return core.eval()


def _compile_trt(core: nn.Module, example: torch.Tensor) -> nn.Module:
    import torch_tensorrt

    return torch_tensorrt.compile(core, ir="dynamo", inputs=[example], enabled_precisions={torch.float16},
                                  min_block_size=1, truncate_double=True)


def build_case(name: str, scale: float, engine: str, frame: torch.Tensor, device: str = "cuda"):
    """-> (fn(frame) -> labels, net to keep alive, info)."""
    kind, arg = MODELS[name]
    half = device == "cuda"
    if kind == "ours":
        from warp_seg.model import WarpDINOv3SegNet

        h = int(scale)
        net = WarpDINOv3SegNet(mode=arg, warp_hw=(h, 2 * h), head="fpn4", depth=12).eval().fuse_bn()
        net = _move(net, device, half)
        info = {"model": f"warp_dinov3_{arg}", "height": h, "scale": h / FRAME[0]}
        if engine == "trt":
            net = _compile_trt(net, frame)
        return (lambda fr: net(fr)), net, info
    core, div, info = BUILD[kind](name, arg, scale)
    core = _move(core, device, half)
    x = _resize(frame, scale)
    in_hw = tuple(x.shape[-2:])
    if engine == "trt":
        core = _compile_trt(core, x.contiguous())
    info.update({"model": name, "scale": scale, "input_hw": list(in_hw), "divisor": div})

    def fn(fr: torch.Tensor) -> torch.Tensor:
        return _labels(core(_resize(fr, scale)), in_hw, div)

    return fn, core, info


# --------------------------------------------------------------------------------------------

def case_list(models: List[str], engines: List[str], scales: List[float], heights: List[int]):
    out = []
    for e in engines:
        for m in models:
            for s in (heights if MODELS[m][0] == "ours" else scales):
                out.append((m, float(s), e))
    return out


def run(cases, cfg, telemetry, use_graph: bool, max_graphs: int, memory_fraction: float = 0.6) -> Dict[str, Any]:
    from eval.gpu_timing import cuda_graph

    torch.manual_seed(0)
    frame = torch.rand(1, 3, *FRAME, device="cuda").half()
    total = torch.cuda.get_device_properties(0).total_memory
    records: Dict[str, Dict[str, Any]] = {}
    anchors = [("pidnet_s", 0.75, "torch"), ("pidnet_s", 1.0, "torch")]
    tag = f"{cases[0][2]}-{cases[0][0]}-" if cases else ""  # unique across resumed processes
    i, sub = 0, 0
    while i < len(cases):
        configs: Dict[str, Callable] = {}

        def add(case, label):
            m, s, e = case
            rec: Dict[str, Any] = {"name": label, "engine": e, "subchunk": sub}
            t0 = time.time()
            try:
                fn, keep, info = build_case(m, s, e, frame)
                rec.update(info)
                rec["build_s"] = round(time.time() - t0, 1)
                with torch.no_grad():
                    out = fn(frame)
                torch.cuda.synchronize()
                rec["output_ok"] = list(out.shape) == [1, *FRAME]
            except Exception as ex:  # noqa: BLE001 - record and go on
                rec["error"] = f"{type(ex).__name__}: {str(ex)[:400]}"
                records[label] = rec
                print(f"  {label:<44} FAILED {rec['error'][:160]}", flush=True)
                return
            call = None
            if use_graph:
                try:
                    replay = cuda_graph(fn, frame)
                    replay.keep_alive = (fn, keep)
                    replay()
                    torch.cuda.synchronize()
                    call, rec["level"] = replay, "graph"
                except Exception as ex:  # noqa: BLE001
                    rec["graph_error"] = f"{type(ex).__name__}: {str(ex)[:200]}"
                    torch.cuda.synchronize()
            if call is None:
                call, rec["level"] = (lambda: fn(frame)), "eager"
            configs[label] = call
            records[label] = rec
            print(f"  {label:<44} {rec['level']} ({rec['build_s']} s build)", flush=True)

        for a in anchors:
            add(a, f"anchor/{a[0]}/{a[1]:g}@{tag}{sub}")
        while i < len(cases):
            m, s, e = cases[i]
            add(cases[i], f"{e}/{m}/{s:g}")
            i += 1
            if len(configs) >= max_graphs or torch.cuda.memory_reserved() > memory_fraction * total:
                break
        if configs:
            timed = _interleaved(configs, cfg["rounds"], cfg["iters"], cfg["warmup"], telemetry, cfg["round_warmup"])
            for label, t in timed.items():
                records[label]["timing"] = t
                records[label]["median_ms"] = t["cuda_event"]["median_ms"]
                records[label]["p95_ms"] = t["cuda_event"]["p95_ms"]
        del configs
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        sub += 1
    return records


def report(sessions: List[Dict[str, Any]]) -> str:
    import statistics

    by: Dict[str, List[float]] = {}
    lvl: Dict[str, str] = {}
    errs: Dict[str, str] = {}
    for s in sessions:
        for label, r in s["cases"].items():
            if "median_ms" in r:
                key = label.split("@")[0]
                by.setdefault(key, []).append(r["median_ms"])
                lvl[key] = r.get("level", "?")
            elif r.get("error"):
                errs[label] = r["error"]
    lines = [f"{'case':<44} {'level':<6} {'median ms':>9}  (median over {len(sessions)} session(s))"]
    for k in sorted(by, key=lambda k: (k.split("/")[0], k.split("/")[1], float(k.split("/")[2]))):
        lines.append(f"{k:<44} {lvl[k]:<6} {statistics.median(by[k]):9.2f}")
    if errs:
        lines += ["", "not timed:"] + [f"  {k}: {v[:200]}" for k, v in sorted(errs.items())]
    return "\n".join(lines)


def dry_run(models: List[str], scales: List[float]) -> int:
    """CPU, FP32, random weights: build each model and check one forward gives frame-size labels."""
    frame = torch.rand(1, 3, *FRAME)
    bad = 0
    for m in models:
        s = HEIGHTS[0] if MODELS[m][0] == "ours" else scales[0]
        try:
            fn, _, info = build_case(m, s, "torch", frame, device="cpu")
            with torch.no_grad():
                y = fn(frame)
            ok = list(y.shape) == [1, *FRAME]
            print(f"  {m:<24} {'ok' if ok else 'BAD shape ' + str(list(y.shape))}", flush=True)
            bad += not ok
        except Exception as ex:  # noqa: BLE001
            print(f"  {m:<24} FAILED {type(ex).__name__}: {str(ex)[:200]}", flush=True)
            bad += 1
    return bad


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default="dev")
    p.add_argument("--out", default=str(REPO_ROOT / "experiments" / "warp_seg" / "envelope"))
    p.add_argument("--models", default=",".join(MODELS))
    p.add_argument("--engines", default="torch,trt")
    p.add_argument("--scales", default=",".join(f"{s:g}" for s in SCALES))
    p.add_argument("--heights", default=",".join(str(h) for h in HEIGHTS))
    p.add_argument("--gcnet-root", default=None, help="mmseg package folder of a GCNet repository clone")
    p.add_argument("--sctnet-root", default=None, help="mmseg package folder of an SCTNet repository clone")
    p.add_argument("--efficientvit-root", default=None, help="clone of mit-han-lab/efficientvit")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--eager", action="store_true", help="no CUDA graphs")
    p.add_argument("--max-graphs", type=int, default=6)
    p.add_argument("--strict-t4", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report", nargs="*")
    a = p.parse_args(argv)
    ROOTS.update({"gcnet": a.gcnet_root, "sctnet": a.sctnet_root, "efficientvit": a.efficientvit_root})
    models = [m.strip() for m in a.models.split(",") if m.strip()]
    unknown = [m for m in models if m not in MODELS]
    if unknown:
        raise SystemExit(f"unknown models {unknown}; known: {list(MODELS)}")
    scales = [float(s) for s in a.scales.split(",")]
    if a.report is not None:
        files = [Path(f) for f in a.report] or sorted(Path(a.out).glob("envelope_*.json"))
        print(report([json.loads(f.read_text()) for f in files]))
        return
    if a.dry_run:
        raise SystemExit(1 if dry_run(models, scales) else 0)

    import faulthandler

    from eval.gpu_timing import GpuTelemetry, gpu_environment

    faulthandler.enable()
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (Colab: Runtime -> Change runtime type -> T4 GPU)")
    env = gpu_environment()
    if a.strict_t4 and "T4" not in str(env.get("gpu", "")):
        raise SystemExit(f"--strict-t4: got {env.get('gpu')}")
    torch.backends.cudnn.benchmark = True
    cfg = QUICK if a.quick else FULL
    engines = [e.strip() for e in a.engines.split(",") if e.strip()]
    heights = [int(h) for h in a.heights.split(",")]
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"envelope_{a.session}.json"
    result: Dict[str, Any] = {"session": a.session, "started": _dt.datetime.now().isoformat(timespec="seconds"),
                              "environment": env, "protocol": cfg, "frame": list(FRAME), "cases": {}}
    try:
        import torch_tensorrt

        result["torch_tensorrt"] = torch_tensorrt.__version__
    except Exception:  # noqa: BLE001
        result["torch_tensorrt"] = None
    if path.exists():  # resume: keep the cases already timed in this session
        result["cases"] = json.loads(path.read_text()).get("cases", {})
    cases = [c for c in case_list(models, engines, scales, heights)
             if "median_ms" not in result["cases"].get(f"{c[2]}/{c[0]}/{c[1]:g}", {})]
    print(f"{len(cases)} cases to time", flush=True)
    with GpuTelemetry(interval_s=0.02) as tel:
        # one model at a time per engine so partial results are saved often
        groups: Dict[Tuple[str, str], list] = {}
        for c in cases:
            groups.setdefault((c[2], c[0]), []).append(c)
        for (e, m), cs in groups.items():
            print(f"== {e} {m}", flush=True)
            try:
                result["cases"].update(run(cs, cfg, tel, not a.eager, a.max_graphs))
            except Exception as ex:  # noqa: BLE001
                traceback.print_exc()
                result["cases"][f"{e}/{m}/error"] = {"error": f"{type(ex).__name__}: {ex}"}
            path.write_text(json.dumps(result, indent=1, default=str))
    result["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(result, indent=1, default=str))
    print(f"wrote {path}")
    print(report([result]))


if __name__ == "__main__":
    main()
