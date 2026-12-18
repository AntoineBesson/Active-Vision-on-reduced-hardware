#!/usr/bin/env python3
"""Gate 0 of the WarpDINOv3SegNet plan (Task 3): T4 latency before any training.

    python -m scripts.gate0_warp_dinov3 --session g0-s1            # on a Colab T4
    python -m scripts.gate0_warp_dinov3 --session dev --quick      # smoke run, any CUDA GPU

Latency depends on shapes, dtype and kernels, not on weight values, so every
model runs with random weights (as ``scripts/latency_floor.py``), batch 1, on a
random FP16 ``1024x2048`` frame, end to end to ``(1, 1024, 2048)`` labels.
Every case is captured in a CUDA graph; a case whose capture fails is timed
eager and labelled ``level: eager`` (plan guardrail on D-FINE-seg).

Same protocol for every model (plan guardrail 5): FP16, BatchNorm folded
(``--no-fuse`` for the unfused level), ``eval.gpu_timing.interleaved_benchmark``
with a per-round warm-up, NVML telemetry. Cases are timed in chunks (one CUDA
graph pool each, freed between chunks); the anchors ``PIDNet-S`` at scales
0.75 and 1.0 (BN-fused) run in every chunk, so chunks can be compared through
paired differences if clocks drift between them.

Chunks (``--parts``):

* ``baselines``  PIDNet-S and BiSeNetV2 full frame at 5 scales, BN-fused, plus
                 the unfused scale 0.75 / 1.0 points (continuity with
                 ``results/latency_floor``);
* ``dfine``      D-FINE-seg-N / -S (``pip install dfine-seg``), scales 0.5, 0.75, 1.0;
* ``heads384`` / ``heads512``  W2 at 384x768 / 512x1024 with decoder
                 ``fpn4`` / ``fpn2`` / ``eomt`` and neck depth 12 / 10 / 8;
* ``curves``     U, W1, W2 (fpn4, depth 12) at heights 384, 416, 448, 512, 576.

Writes ``<out>/gate0_<session>.json``; ``--report`` prints the Gate 0 table
from one or more of those files (the decision itself is Antoine's, per the plan).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gc
import inspect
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

FRAME = (1024, 2048)
FF_SCALES = (0.25, 0.375, 0.5, 0.75, 1.0)
HEIGHTS = (384, 416, 448, 512, 576)
HEADS = ("fpn4", "fpn2", "eomt")
DEPTHS = (12, 10, 8)
ANCHORS = (("pidnet_s", 0.75), ("pidnet_s", 1.0))
PARTS = ("baselines", "dfine", "heads384", "heads512", "curves")
FULL = dict(rounds=5, iters=40, warmup=20, round_warmup=5)
QUICK = dict(rounds=2, iters=8, warmup=3, round_warmup=2)


# --------------------------------------------------------------------------- #
# BatchNorm folding for models we do not own
# --------------------------------------------------------------------------- #
def fold_bn(module: nn.Module) -> nn.Module:
    """Fold every Conv -> BatchNorm pair that ``torch.fx`` can see, best effort.

    Tries ``torch.fx.experimental.optimization.fuse`` (exact: it only folds a
    BatchNorm whose input is a convolution used nowhere else) on ``module``;
    where tracing fails (control flow on shapes), recurses into the children.
    BatchNorms that precede their convolution (pre-activation heads) stay."""
    from torch.fx.experimental.optimization import fuse

    module.eval()
    try:
        return fuse(module)
    except Exception:
        for name, child in list(module.named_children()):
            if any(isinstance(m, nn.BatchNorm2d) for m in child.modules()):
                setattr(module, name, fold_bn(child))
        return module


def count_bn(module: nn.Module) -> int:
    return sum(isinstance(m, nn.BatchNorm2d) for m in module.modules())


#: dtype of the CPU paths: FP32 for ``--dry-run`` (output check), FP16 for ``--cpu-smoke``
CPU_DTYPE = {"dtype": torch.float32}


def _to(net: nn.Module, device: str) -> nn.Module:
    """FP16 on the GPU (the timed form); ``CPU_DTYPE`` on the CPU."""
    return (net.cuda().half() if device == "cuda" else net.to(device=device, dtype=CPU_DTYPE["dtype"])).eval()


def _sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


# --------------------------------------------------------------------------- #
# Case builders: each returns (fn(frame) -> labels, info)
# --------------------------------------------------------------------------- #
def _baseline(kind: str, scale: float, fused: bool, device: str = "cuda") -> Tuple[Callable, nn.Module, Dict[str, Any]]:
    from foveation.ops import downsample
    from models.registry import build_backbone
    from models.utils import upsample_logits

    net = build_backbone({"type": kind, "allow_random_init": True}).eval()
    bn0 = count_bn(net)
    if fused:
        net.net = fold_bn(net.net)
    net = _to(net, device)

    def fn(frame: torch.Tensor) -> torch.Tensor:
        small = downsample(frame, scale)
        logits = net(small)
        return upsample_logits(logits, FRAME, net.output_stride, net.align_corners,
                               input_size=tuple(small.shape[-2:])).argmax(1)

    return fn, net, {"model": kind, "scale": scale, "bn_fused": fused, "bn_before": bn0, "bn_after": count_bn(net)}


def _dfine(size: str, scale: float, fused: bool, device: str = "cuda") -> Tuple[Callable, nn.Module, Dict[str, Any]]:
    import torch.nn.functional as F
    from dfine_seg.model.dfine import build_model
    from foveation.ops import downsample

    # Fixed input size -> the encoder precomputes its sin-cos position embeddings once (D-FINE's own
    # inference path). They are plain attributes, not buffers, so .to()/.half() miss them: move and
    # cast them here. Otherwise every forward builds them on the CPU and copies them over, which
    # CUDA-graph capture refuses ("Cannot copy between CPU and CUDA tensors"), and they stay FP32
    # ("expected mat1 and mat2 to have the same dtype").
    in_hw = (max(1, round(FRAME[0] * scale)), max(1, round(FRAME[1] * scale)))  # = downsample's size
    net = build_model(size, 19, False, "cpu", img_size=list(in_hw), task="sem_seg").eval()
    bn0 = count_bn(net)
    if fused:
        net.deploy()  # the authors' reparameterisation for inference
        net = fold_bn(net)
    net = _to(net, device)
    dtype = next(net.parameters()).dtype
    n_pe = 0
    for m in net.modules():
        for k in [k for k, v in vars(m).items() if k.startswith("pos_embed") and torch.is_tensor(v)]:
            setattr(m, k, getattr(m, k).to(device=device, dtype=dtype))
            n_pe += 1
    if n_pe == 0:
        raise RuntimeError("D-FINE-seg: no precomputed pos_embed found (dfine-seg version changed?)")

    def fn(frame: torch.Tensor) -> torch.Tensor:
        small = downsample(frame, scale)  # frames are in [0, 1], what the D-FINE-seg net takes
        logits = net(small)["sem_seg_logits"]  # at the model input resolution
        if logits.shape[-2:] != FRAME:
            logits = F.interpolate(logits, size=FRAME, mode="bilinear", align_corners=False)
        return logits.argmax(1)

    return fn, net, {"model": f"dfine_seg_{size}", "scale": scale, "bn_fused": fused, "bn_before": bn0,
                     "bn_after": count_bn(net)}


def _ours(mode: str, height: int, head: str, depth: int, fused: bool,
          device: str = "cuda") -> Tuple[Callable, nn.Module, Dict[str, Any]]:
    from warp_seg.model import WarpDINOv3SegNet

    net = WarpDINOv3SegNet(mode=mode, warp_hw=(height, 2 * height), head=head, depth=depth).eval()
    if fused:
        net.fuse_bn()
    net = _to(net, device)
    info = dict(net.describe())
    info.update({"model": "warp_dinov3", "height": height, "scale": height / FRAME[0], "bn_fused": fused,
                 "bn_after": count_bn(net)})
    return net, net, info


def case_specs(part: str, quick: bool) -> List[Dict[str, Any]]:
    """The cases of a chunk (without the anchors), as builder arguments."""
    specs: List[Dict[str, Any]] = []
    if part == "baselines":
        scales = (0.25, 1.0) if quick else FF_SCALES
        for kind in ("pidnet_s", "bisenetv2"):
            for s in scales:
                specs.append({"name": f"ff/{kind}/{s:g}", "kind": "baseline", "args": (kind, s, True)})
            for s in (0.75, 1.0):
                specs.append({"name": f"ff_unfused/{kind}/{s:g}", "kind": "baseline", "args": (kind, s, False)})
    elif part == "dfine":
        for size in (("n",) if quick else ("n", "s")):
            for s in ((1.0,) if quick else (0.5, 0.75, 1.0)):
                specs.append({"name": f"dfine/{size}/{s:g}", "kind": "dfine", "args": (size, s, True)})
    elif part in ("heads384", "heads512"):
        h = int(part[-3:])
        heads, depths = (("fpn4", "eomt"), (12,)) if quick else (HEADS, DEPTHS)
        for head in heads:
            for d in depths:
                specs.append({"name": f"heads/W2/{h}/{head}/L{d}", "kind": "ours", "args": ("W2", h, head, d, True)})
    elif part == "curves":
        heights = (384, 512) if quick else HEIGHTS
        for mode in ("U", "W1", "W2"):
            for h in heights:
                specs.append({"name": f"curves/{mode}/{h}/fpn4/L12", "kind": "ours", "args": (mode, h, "fpn4", 12, True)})
    else:
        raise ValueError(f"unknown part {part!r}; known: {PARTS}")
    return specs


BUILDERS = {"baseline": _baseline, "dfine": _dfine, "ours": _ours}


# --------------------------------------------------------------------------- #
# Timing
# --------------------------------------------------------------------------- #
def _cpu_interleaved(configs, rounds, iters, warmup, round_warmup):
    """Host-clock stand-in for :func:`_interleaved` (``--cpu-smoke``): same record layout."""
    import numpy as np

    from eval.cost import latency_stats

    out = {}
    with torch.no_grad():
        for n, fn in configs.items():
            for _ in range(warmup + round_warmup):
                fn()
            ts = []
            for _ in range(max(1, rounds * iters)):
                t0 = time.perf_counter()
                fn()
                ts.append((time.perf_counter() - t0) * 1e3)
            out[n] = {"cuda_event": latency_stats(ts), "host": latency_stats(ts),
                      "round_medians_ms": [float(np.median(ts))]}
    return out


def _interleaved(configs, rounds, iters, warmup, telemetry, round_warmup):
    from eval.gpu_timing import interleaved_benchmark

    if "round_warmup" in inspect.signature(interleaved_benchmark).parameters:  # PR 15 (audit B-07)
        return interleaved_benchmark(configs, rounds=rounds, iters_per_round=iters, warmup=warmup,
                                     telemetry=telemetry, round_warmup=round_warmup)
    # before PR 15: run the untimed per-round warm-up here, then one timed round at a time
    import numpy as np

    from eval.cost import latency_stats
    from eval.gpu_timing import time_frames

    names = list(configs)
    with torch.no_grad():
        for n in names:
            for _ in range(warmup):
                configs[n]()
    torch.cuda.synchronize()
    ev = {n: [] for n in names}
    host = {n: [] for n in names}
    per_round = {n: [] for n in names}
    wins = {n: [] for n in names}
    for _ in range(rounds):
        for n in names:
            with torch.no_grad():
                for _ in range(round_warmup):
                    configs[n]()
            t0 = time.monotonic()
            e, h = time_frames(configs[n], iters)
            wins[n].append((t0, time.monotonic()))
            ev[n] += e
            host[n] += h
            per_round[n].append(float(np.median(e)))
    out = {}
    for n in names:
        rec = {"cuda_event": latency_stats(ev[n]), "host": latency_stats(host[n]), "round_medians_ms": per_round[n]}
        if telemetry is not None:
            rec["telemetry"] = telemetry.windows(wins[n])
        out[n] = rec
    return out


def build_case(spec: Dict[str, Any], frame: torch.Tensor, use_graph: bool,
               device: str = "cuda") -> Tuple[Optional[Callable], Dict[str, Any]]:
    from eval.gpu_timing import cuda_graph

    rec: Dict[str, Any] = {"name": spec["name"]}
    try:
        fn, net, info = BUILDERS[spec["kind"]](*spec["args"], device=device)
    except Exception as e:  # e.g. dfine-seg not installed
        rec.update({"error": f"build: {type(e).__name__}: {e}"})
        return None, rec
    rec.update(info)
    rec["params_m"] = sum(p.numel() for p in net.parameters()) / 1e6
    with torch.no_grad():
        try:
            out = fn(frame)
            _sync(device)
            rec["output_shape"] = list(out.shape)
            rec["output_ok"] = list(out.shape) == [1, *FRAME]
        except Exception as e:
            rec.update({"error": f"forward: {type(e).__name__}: {e}"})
            return None, rec
    if use_graph and device == "cuda":
        try:
            replay = cuda_graph(fn, frame)
            # the graph reads the model's weights in place: keep the model alive as long as the graph.
            # (eval.gpu_timing.cuda_graph keeps only the graph and its input; without this the weights
            # were freed when this function returned -> illegal memory access / segfault on replay)
            replay.keep_alive = (fn, net)
            replay()
            torch.cuda.synchronize()
            rec["level"] = "graph"
            return replay, rec
        except Exception as e:
            rec["graph_error"] = f"{type(e).__name__}: {str(e)[:300]}"
            _sync(device)
    rec["level"] = "eager"
    return (lambda: fn(frame)), rec


def run_chunk(part: str, quick: bool, fused_default: bool, use_graph: bool, telemetry, cfg,
              memory_fraction: float = 0.6, max_graphs: int = 6, device: str = "cuda") -> Dict[str, Any]:
    """Capture and time one part. Each CUDA graph keeps a private memory pool, so, as in
    ``scripts/latency_floor.py`` (``time_part``), captured graphs are timed as soon as the
    reserved memory passes ``memory_fraction`` of the GPU, then released, and the next
    sub-chunk starts with the anchors captured again (paired differences stay possible).
    Without this cap the first Colab run segfaulted (exit -11) on the 16-graph baselines chunk."""
    torch.manual_seed(0)
    cuda = device == "cuda"
    # [0, 1], as the baselines' wrappers expect; FP16 on the GPU, CPU_DTYPE in --cpu-smoke
    frame = torch.rand(1, 3, *FRAME, device=device).to(torch.float16 if cuda else CPU_DTYPE["dtype"])
    anchors = [{"name": f"anchor/{k}/{s:g}", "kind": "baseline", "args": (k, s, True)} for k, s in ANCHORS]
    specs = case_specs(part, quick)
    if not fused_default:
        flip = lambda sp: {**sp, "args": tuple(False if a is True else a for a in sp["args"])}  # noqa: E731
        anchors, specs = [flip(a) for a in anchors], [flip(sp) for sp in specs]
    total = torch.cuda.get_device_properties(0).total_memory if cuda else 0
    records: Dict[str, Dict[str, Any]] = {}
    i, sub = 0, 0
    while i < len(specs) or sub == 0:
        configs: Dict[str, Callable] = {}
        names: List[str] = []

        def add(sp: Dict[str, Any], name: str) -> None:
            fn, rec = build_case(sp, frame, use_graph, device)
            rec["subchunk"] = sub
            records[name] = rec
            status = rec.get("error") or f"{rec.get('level')} ok"
            print(f"  built {name:<40} {status}", flush=True)
            if fn is not None:
                configs[name] = fn
                names.append(name)

        for a in anchors:
            add(a, a["name"] if sub == 0 else f"{a['name']}@{sub}")
        n_cases = 0
        while i < len(specs):
            add(specs[i], specs[i]["name"])
            i += 1
            n_cases += 1
            if len(configs) >= max_graphs or (cuda and use_graph
                                                and torch.cuda.memory_reserved() > memory_fraction * total):
                break
        # replay every callable once, in order, named: if a replay crashes, the log says which
        for name in names:
            print(f"  replay check {name}", flush=True)
            with torch.no_grad():
                configs[name]()
            _sync(device)
        t0 = time.time()
        if cuda:
            timed = _interleaved(configs, cfg["rounds"], cfg["iters"], cfg["warmup"], telemetry, cfg["round_warmup"])
        else:
            timed = _cpu_interleaved(configs, cfg["rounds"], cfg["iters"], cfg["warmup"], cfg["round_warmup"])
        for name, t in timed.items():
            records[name]["timing"] = t
            records[name]["median_ms"] = t["cuda_event"]["median_ms"]  # eval.cost.latency_stats keys
            records[name]["p95_ms"] = t["cuda_event"]["p95_ms"]
        mem = f"{torch.cuda.memory_reserved() / 2**30:.1f} GiB reserved, " if cuda else ""
        print(f"  timed sub-chunk {sub}: {len(configs)} cases ({n_cases} + anchors), {mem}{time.time() - t0:.0f} s",
              flush=True)
        del configs, timed
        gc.collect()
        if cuda:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        sub += 1
    return {"part": part, "cases": records}


def dry_run(parts: List[str], quick: bool) -> Dict[str, Any]:
    """Build every case on the CPU (FP32), BN-folded, and check one forward gives
    ``(1, 1024, 2048)`` labels. No timing: catches a broken case before a Colab
    session is spent on it."""
    torch.manual_seed(0)
    frame = torch.rand(1, 3, *FRAME)
    out: Dict[str, Any] = {}
    for part in parts:
        for sp in case_specs(part, quick):
            try:
                fn, net, info = BUILDERS[sp["kind"]](*sp["args"], device="cpu")
                with torch.no_grad():
                    y = fn(frame)
                out[sp["name"]] = {"ok": list(y.shape) == [1, *FRAME], "shape": list(y.shape),
                                   "bn_after": info.get("bn_after")}
            except Exception as e:
                out[sp["name"]] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            print(f"  {sp['name']:<34} {out[sp['name']]}", flush=True)
    return out


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def load_sessions(paths: List[Path]) -> List[Dict[str, Any]]:
    return [json.loads(Path(p).read_text()) for p in paths]


def report(sessions: List[Dict[str, Any]]) -> str:
    """Median over sessions of each case's median (ms), with level and a Gate 0 note."""
    import statistics

    by: Dict[str, List[float]] = {}
    meta: Dict[str, Dict[str, Any]] = {}
    for s in sessions:
        for chunk in s["chunks"]:
            for name, r in chunk["cases"].items():
                if "median_ms" in r:
                    by.setdefault(name, []).append(r["median_ms"])
                    meta.setdefault(name, r)
    anchors = {k: statistics.median(v) for k, v in by.items() if k.startswith("anchor/")}
    ref075 = statistics.median([v for k, vs in by.items() if k in ("anchor/pidnet_s/0.75", "ff/pidnet_s/0.75") for v in vs] or [float("nan")])
    ref100 = statistics.median([v for k, vs in by.items() if k in ("anchor/pidnet_s/1", "ff/pidnet_s/1") for v in vs] or [float("nan")])
    lines = [f"sessions: {len(sessions)}; PIDNet-S BN-fused: s=0.75 {ref075:.2f} ms, s=1.0 {ref100:.2f} ms", "",
             f"{'case':<36} {'level':<6} {'median ms':>9} {'params M':>8}  note"]
    for name in sorted(by, key=lambda n: (n.split("/")[0], statistics.median(by[n]))):
        if name.startswith("anchor/"):
            continue
        r = meta[name]
        ms = statistics.median(by[name])
        note = ""
        if r.get("model") == "warp_dinov3":
            h = r.get("height")
            ref = ref075 if h is not None and h <= 448 else ref100
            tag = "< PIDNet-S 0.75" if h is not None and h <= 448 else "< PIDNet-S 1.0"
            note = f"{tag}: {'yes' if ms < ref else 'NO'} ({ms - ref:+.2f} ms)"
        lines.append(f"{name:<36} {r.get('level', '?'):<6} {ms:9.2f} {r.get('params_m', 0):8.1f}  {note}")
    errs = {n: r.get("error") for s in sessions for c in s["chunks"] for n, r in c["cases"].items() if r.get("error")}
    if errs:
        lines += ["", "not timed:"] + [f"  {n}: {e}" for n, e in sorted(errs.items())]
    if anchors:
        lines += ["", "anchors (drift check across chunks): " + ", ".join(f"{k} {v:.2f}" for k, v in sorted(anchors.items()))]
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--session", default="dev")
    p.add_argument("--out", default=str(REPO_ROOT / "experiments" / "warp_seg" / "gate0"))
    p.add_argument("--parts", default=",".join(PARTS))
    p.add_argument("--quick", action="store_true", help="few cases, few iterations (smoke test)")
    p.add_argument("--no-fuse", action="store_true", help="time without folding BatchNorm (all models)")
    p.add_argument("--eager", action="store_true", help="no CUDA graphs")
    p.add_argument("--strict-t4", action="store_true", help="refuse to run on anything but a Tesla T4")
    p.add_argument("--max-graphs", type=int, default=6, help="CUDA graphs alive at once (anchors included)")
    p.add_argument("--telemetry-interval", type=float, default=0.02, help="NVML sampling period (s), plan guardrail 5")
    p.add_argument("--report", nargs="*", help="print the Gate 0 table from these gate0_*.json files and exit")
    p.add_argument("--dry-run", action="store_true", help="build every case on the CPU and check its output; no timing")
    p.add_argument("--cpu-smoke", action="store_true",
                   help="run the whole timed path on the CPU in FP16 (1 iteration per case); fails if any case has no time")
    args = p.parse_args(argv)
    parts = [x.strip() for x in args.parts.split(",") if x.strip()]

    if args.cpu_smoke:
        # the whole timed path (build, BN folding, FP16 forward, replay check, timing, JSON, report) on the
        # CPU in FP16, one iteration per case: the Colab run's bugs, without a GPU
        CPU_DTYPE["dtype"] = torch.float16
        smoke = dict(rounds=1, iters=1, warmup=0, round_warmup=0)
        res = {"session": "cpu-smoke", "chunks": [run_chunk(pt, args.quick, not args.no_fuse, False, None, smoke,
                                                             max_graphs=args.max_graphs, device="cpu")
                                                   for pt in parts]}
        text = report([res])
        print(text)
        bad = [n for c in res["chunks"] for n, r in c["cases"].items() if "median_ms" not in r]
        print(f"cpu smoke: {len(bad)} case(s) without a time" + (f": {bad}" if bad else ""))
        if bad:
            raise SystemExit(1)
        return
    if args.dry_run:
        res = dry_run(parts, args.quick)
        bad = [n for n, r in res.items() if not r["ok"]]
        print(f"{len(res) - len(bad)}/{len(res)} cases ok" + (f"; failing: {bad}" if bad else ""))
        return

    if args.report is not None:
        files = [Path(f) for f in args.report] or sorted(Path(args.out).glob("gate0_*.json"))
        print(report(load_sessions(files)))
        return

    import faulthandler

    from eval.gpu_timing import GpuTelemetry, gpu_environment

    faulthandler.enable()  # a native crash (segfault) prints the Python stack instead of a bare exit -11
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (Colab: Runtime -> Change runtime type -> T4 GPU)")
    env = gpu_environment()
    is_t4 = "T4" in str(env.get("gpu", ""))
    if args.strict_t4 and not is_t4:
        raise SystemExit(f"--strict-t4: got {env.get('gpu')}")
    torch.backends.cudnn.benchmark = True
    cfg = QUICK if args.quick else FULL
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Any] = {
        "session": args.session, "started": _dt.datetime.now().isoformat(timespec="seconds"),
        "environment": env, "t4": is_t4, "quick": args.quick, "bn_fused": not args.no_fuse,
        "cuda_graph": not args.eager, "protocol": cfg, "frame": list(FRAME), "chunks": [],
    }
    path = out_dir / f"gate0_{args.session}.json"
    result["telemetry_interval_s"] = args.telemetry_interval
    with GpuTelemetry(interval_s=args.telemetry_interval) as tel:
        for part in parts:
            print(f"== {part}", flush=True)
            try:
                result["chunks"].append(run_chunk(part, args.quick, not args.no_fuse, not args.eager, tel, cfg,
                                                  max_graphs=args.max_graphs))
            except Exception as e:
                traceback.print_exc()
                result["chunks"].append({"part": part, "cases": {}, "error": f"{type(e).__name__}: {e}"})
            path.write_text(json.dumps(result, indent=1))  # keep partial results
    result["finished"] = _dt.datetime.now().isoformat(timespec="seconds")
    path.write_text(json.dumps(result, indent=1))
    print(f"wrote {path}")
    print(report([result]))


if __name__ == "__main__":
    main()
