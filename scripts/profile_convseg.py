#!/usr/bin/env python3
"""Where the T4 time of our convolutional network goes (RepVGG-A1, width 128, mode U), part by part.

    python -m scripts.profile_convseg --out DIR --session p1 --strict-t4        # Colab T4, resumable per step
    python -m scripts.profile_convseg --report DIR/p1                           # tables, no GPU needed

Random weights: speed does not depend on them. Same clock as every latency of the project: FP16, batch 1, a 1024x2048
frame on the GPU to 1024x2048 labels, CUDA graphs, interleaved rounds, times corrected for heat with PIDNet-S.

* ``cuts``   PyTorch: the network stopped after each part; the cost of a part is the difference between two stops.
* ``sizes``  PyTorch: the whole network at every input height, to find sizes the T4 runs unusually well or badly.
* ``variants``  PyTorch: the whole network with one change each (``VARIANTS``).
* ``trt``    TensorRT FP16: whole network and variants, plus TensorRT's own time per layer.
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.common import ensure_src_on_path  # noqa: E402

ensure_src_on_path()

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from scripts import envelope_latency as el  # noqa: E402
from scripts.convnet_gate1 import REF  # noqa: E402
from scripts.gate0_warp_dinov3 import FRAME, FULL, QUICK, _interleaved  # noqa: E402

HEIGHTS = (640, 896)  # points A and B
SWEEP = tuple(range(576, 961, 32))
VARIANTS = {
    "base": "the trained network (X1)",
    "last512": "last encoder stage with 512 channels instead of 1280",
    "last256": "last encoder stage with 256 channels instead of 1280",
    "dec96": "decoder width 96",
    "halfout": "classes chosen at 512x1024, labels doubled",
    "skip4": "extra 1/4 branch, 64 channels, prediction at 1/4",
}
PARTS = ("norm", "stem", "stage0", "stage1", "stage2", "stage3", "context", "dec16", "dec8", "dec4", "cls", "output")


# --------------------------------------------------------------------------- #
# The deployed network as a chain of named parts
# --------------------------------------------------------------------------- #
class _Blocks(nn.Module):
    def __init__(self, convs: List[nn.Module], act: nn.Module):
        super().__init__()
        self.convs, self.act = nn.ModuleList(convs), act

    def forward(self, x):
        for c in self.convs:
            x = self.act(c(x))
        return x


class _Norm(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", mean.clone())
        self.register_buffer("std", std.clone())

    def forward(self, x):
        return (x - self.mean) / self.std


class _Merge(nn.Module):
    def __init__(self, lat: nn.Module, fuse: nn.Module, red: Optional[nn.Module] = None):
        super().__init__()
        self.lat, self.fuse, self.red = lat, fuse, red

    def forward(self, skip, x):
        x = x if self.red is None else self.red(x)
        return self.fuse(self.lat(skip) + F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False))


class _Output(nn.Module):
    def __init__(self, half: bool):
        super().__init__()
        self.half = half

    def forward(self, logits):
        hw = tuple(v // 2 for v in FRAME) if self.half else FRAME
        lab = F.interpolate(logits, size=hw, mode="bilinear", align_corners=False).argmax(1)
        if self.half:
            lab = F.interpolate(lab[:, None].to(logits.dtype), size=FRAME, mode="nearest")[:, 0]
        return lab.to(torch.int32)


class PartNet(nn.Module):
    """``ConvSegNet`` in deployment form (``base`` gives exactly its labels), split into ``PARTS``."""

    def __init__(self, variant: str = "base", seed: int = 0):
        super().__init__()
        from warp_seg.convseg import ConvSegNet
        from warp_seg.model import conv_bn_act, fuse_conv_bn_sequential

        if variant not in VARIANTS:
            raise ValueError(f"variant {variant!r} not in {list(VARIANTS)}")
        torch.manual_seed(seed)
        width = 96 if variant == "dec96" else 128
        net = ConvSegNet(warp_hw=(640, 1280), encoder="repvgg_a1", dec_ch=width).eval().fuse_bn()
        convs: Dict[str, List[nn.Module]] = {}
        for name, m in net.encoder.named_modules():
            if isinstance(m, nn.Conv2d):
                convs.setdefault(name.split(".")[0], []).append(m)
        if list(convs) != ["stem", "stages_0", "stages_1", "stages_2", "stages_3"]:
            raise RuntimeError(f"unexpected encoder parts {list(convs)}")
        if variant.startswith("last"):
            ch = int(variant[4:])
            old = convs["stages_3"][-1]
            convs["stages_3"][-1] = nn.Conv2d(old.in_channels, ch, 3, stride=2, padding=1)
            net.context.reduce[0] = nn.Conv2d(ch, width, 1)
        relu = nn.ReLU()
        self.variant = variant
        self.norm = _Norm(net.mean, net.std)
        self.stem = _Blocks(convs["stem"], relu)
        for i in range(4):
            setattr(self, f"stage{i}", _Blocks(convs[f"stages_{i}"], relu))
        self.context = net.context
        self.dec16, self.dec8 = _Merge(net.lat16, net.fuse16), _Merge(net.lat8, net.fuse8)
        self.cls, self.dec4 = net.cls, None
        if variant == "skip4":
            seqs = [fuse_conv_bn_sequential(nn.Sequential(conv_bn_act(i, 64, k)).eval())[0]
                    for i, k in ((64, 1), (64, 3), (width, 1))]
            self.dec4, self.cls = _Merge(*seqs), nn.Conv2d(64, 19, 1)
        self.output = _Output(variant == "halfout")
        self.eval()

    def order(self) -> Tuple[str, ...]:
        return tuple(p for p in PARTS if getattr(self, p) is not None)

    def forward(self, image: torch.Tensor, stop: Optional[str] = None) -> torch.Tensor:
        f: Dict[str, torch.Tensor] = {}
        x = image
        for p in self.order():
            m = getattr(self, p)
            x = m(f[{"dec16": "stage2", "dec8": "stage1", "dec4": "stage0"}[p]], x) if p.startswith("dec") else m(x)
            f[p] = x
            if p == stop:
                break
        return x


def resize(frame: torch.Tensor, h: int) -> torch.Tensor:
    return F.interpolate(frame, size=(h, 2 * h), mode="bilinear", align_corners=False, antialias=True)


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #
def _anchor(frame: torch.Tensor) -> Callable:
    pre, core, _ = el.build("pidnet_s", 1.0, "cuda", torch.float16, Path("."))
    return _captured(lambda x: core(*pre(x)), frame, (pre, core))


def _captured(fn: Callable, frame: torch.Tensor, keep: Any) -> Callable:
    from eval.gpu_timing import cuda_graph

    run = cuda_graph(fn, frame)
    run.keep_alive = keep
    return run


def _time(cases: Dict[str, Callable[[], Callable]], tel, cfg, frame, max_live: int = 6) -> Dict[str, Any]:
    """Heat-corrected PyTorch medians; the anchor runs in the same rounds as every group of cases."""
    out, todo = {}, list(cases)
    while todo:
        now, todo = todo[:max_live], todo[max_live:]
        runs = {"anchor": _anchor(frame), **{k: cases[k]() for k in now}}
        timed = _interleaved(runs, cfg["rounds"], cfg["iters"], cfg["warmup"], tel, cfg["round_warmup"])
        heat = REF["torch"] / timed["anchor"]["cuda_event"]["median_ms"]
        for k in now:
            raw = timed[k]["cuda_event"]["median_ms"]
            out[k] = {"ms": raw * heat, "raw_ms": raw, "heat": heat}
            print(f"  {k:<24} {raw * heat:7.2f} ms", flush=True)
        del runs
        gc.collect()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
    return out


def run_cuts(h: int, tel, cfg) -> Dict[str, Any]:
    frame = torch.rand(1, 3, *FRAME, device="cuda").half()
    net = PartNet().to("cuda", torch.float16)
    cases = {"resize": lambda: _captured(lambda x: resize(x, h), frame, None)}
    for p in net.order():
        cases[p] = lambda p=p: _captured(lambda x: net(resize(x, h), stop=p), frame, net)
    return _time(cases, tel, cfg, frame)


def run_whole(what: Dict[str, Tuple[str, int]], tel, cfg) -> Dict[str, Any]:
    frame = torch.rand(1, 3, *FRAME, device="cuda").half()

    def case(variant, h):
        net = PartNet(variant).to("cuda", torch.float16)
        return _captured(lambda x: net(resize(x, h)), frame, net)

    return _time({k: (lambda v=v, h=h: case(v, h)) for k, (v, h) in what.items()}, tel, cfg, frame)


def part_of(layer: str) -> str:
    """The part a TensorRT layer belongs to: the first part named in it (fused layers keep all their names)."""
    if "Reformat" in layer.split("+")[0]:
        return "reformat"
    if "Topk" in layer:  # TensorRT's name for the arg-max over the 19 classes
        return "output"
    hit = re.search(r"/(" + "|".join(PARTS) + r")/", layer)
    return hit.group(1) if hit else "other"


def _layer_times(engine, iters: int = 50) -> Dict[str, float]:
    import tensorrt as trt

    class Profiler(trt.IProfiler):
        def __init__(self):
            trt.IProfiler.__init__(self)
            self.ms: Dict[str, float] = {}

        def report_layer_time(self, layer_name, ms):
            self.ms[layer_name] = self.ms.get(layer_name, 0.0) + ms
            return True

    engine()  # warm, untimed
    torch.cuda.synchronize()
    prof = Profiler()
    engine.ctx.profiler = prof
    for _ in range(iters):
        engine()
        torch.cuda.synchronize()
    return {k: v / iters for k, v in prof.ms.items()}


def run_trt(variant: str, h: int, tel, cfg, work: Path, engines: Path, gpu_key: str) -> Dict[str, Any]:
    frame = torch.rand(1, 3, *FRAME, device="cuda").half()
    run_pre = _captured(lambda x: resize(x, h).contiguous(), frame, None)
    fed = run_pre()
    torch.cuda.synchronize()
    core = PartNet(variant).cuda()
    with torch.no_grad():
        want = core(fed.float()).cpu()
    path = work / f"{variant}_{h}.onnx"
    names = el.export_onnx(core, (fed,), path)
    del core
    gc.collect()
    torch.cuda.empty_cache()
    blob, info = el.build_engine(path, engines, gpu_key)
    engine = el.Engine(blob, {names[0]: fed})
    agree = float((engine().cpu() == want).float().mean())

    def run():
        run_pre()
        return engine()

    an_blob = _anchor_engine(frame, work, engines, gpu_key)
    timed = _interleaved({"anchor": an_blob, "net": run, "resize": run_pre}, cfg["rounds"], cfg["iters"], cfg["warmup"],
                         tel, cfg["round_warmup"])
    heat = REF["trt"] / timed["anchor"]["cuda_event"]["median_ms"]
    med = {k: v["cuda_event"]["median_ms"] * heat for k, v in timed.items()}
    print(f"  trt/{variant}@{h}  {med['net']:.2f} ms, labels agree {100 * agree:.1f}%", flush=True)
    try:  # the per-layer view is a bonus: never lose the measured time over it
        layers = _layer_times(engine)
    except Exception as e:
        print(f"    no layer times: {type(e).__name__}: {str(e)[:200]}", flush=True)
        layers = {}
    return {"ms": med["net"], "resize_ms": med["resize"], "heat": heat, "label_agreement": agree, **info,
            "layers": layers}


def _anchor_engine(frame, work, engines, gpu_key) -> Callable:
    return el.trt_case("pidnet_s", 1.0, frame, Path("."), work, engines, gpu_key)[0]


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def report(root: Path) -> str:
    got = {p.stem: json.loads(p.read_text())["result"] for p in sorted(Path(root).glob("*.json"))}
    lines = []
    for h in HEIGHTS:
        cuts = got.get(f"cuts_{h}")
        if cuts:
            total, prev = cuts["output"]["ms"], 0.0
            lines += [f"PyTorch parts at {h} (total {total:.2f} ms)"]
            for k in ("resize", *PARTS):
                if k in cuts:
                    d = cuts[k]["ms"] - prev
                    prev = cuts[k]["ms"]
                    lines.append(f"  {k:<10} {d:6.2f} ms {100 * d / total:5.1f}%")
        trt = got.get(f"trt_base_{h}")
        if trt:
            by: Dict[str, float] = {}
            for k, v in trt["layers"].items():
                by[part_of(k)] = by.get(part_of(k), 0.0) + v * trt["heat"]
            lines += [f"TensorRT parts at {h} (total {trt['ms']:.2f} ms with the resize; layers timed one by one)",
                      f"  {'resize':<10} {trt['resize_ms']:6.2f} ms"]
            lines += [f"  {k:<10} {by[k]:6.2f} ms" for k in (*PARTS, "reformat", "other") if k in by]
    var = got.get("variants", {})
    if var:
        lines.append("Variants, PyTorch / TensorRT ms (change against base)")
        for h in HEIGHTS:
            for v in VARIANTS:
                cell = []
                for new, base in ((var.get(f"{v}@{h}"), var.get(f"base@{h}")),
                                  (got.get(f"trt_{v}_{h}"), got.get(f"trt_base_{h}"))):
                    cell.append(f"{new['ms']:6.2f} ({new['ms'] - base['ms']:+.2f})" if new and base else "      -       ")
                lines.append(f"  {h} {v:<8} {cell[0]}  {cell[1]}  {VARIANTS[v]}")
    if "sizes" in got:
        lines.append("Whole network by height, PyTorch: ms, ms per megapixel of input")
        for k, r in got["sizes"].items():
            h = int(k.split("@")[1])
            lines.append(f"  {h:>5} {r['ms']:6.2f} {r['ms'] / (2 * h * h / 1e6):6.2f}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="experiments/warp_seg/profile_t4")
    p.add_argument("--session", default="dev")
    p.add_argument("--steps", default="all", help="comma-separated names of --list")
    p.add_argument("--list", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--strict-t4", action="store_true")
    p.add_argument("--work", default="/tmp/avrh_onnx")
    p.add_argument("--report", default=None)
    a = p.parse_args(argv)
    names = [f"cuts_{h}" for h in HEIGHTS] + ["variants", "sizes"] + [f"trt_{v}_{h}" for v in VARIANTS for h in HEIGHTS]
    if a.list:
        print("\n".join(names))
        return
    if a.report:
        print(report(Path(a.report)))
        return
    from eval.gpu_timing import GpuTelemetry, gpu_environment

    steps = names if a.steps == "all" else a.steps.split(",")
    if set(steps) - set(names):
        raise SystemExit(f"unknown steps {sorted(set(steps) - set(names))}")
    if not torch.cuda.is_available():
        raise SystemExit("needs a CUDA GPU (Colab: Runtime -> Change runtime type -> T4 GPU)")
    env = gpu_environment()
    if a.strict_t4 and "T4" not in str(env.get("gpu")):
        raise SystemExit(f"--strict-t4: got {env.get('gpu')}")
    torch.backends.cudnn.benchmark = True
    out, work = Path(a.out).expanduser() / a.session, Path(a.work)
    engines = Path(a.out).expanduser() / "engines"
    for d in (out, work):
        d.mkdir(parents=True, exist_ok=True)
    cfg, gpu_key = QUICK if a.quick else FULL, f"{env.get('gpu')}|{env.get('driver')}"
    with GpuTelemetry(0.02) as tel:
        for s in steps:
            f = out / f"{s}.json"
            if f.exists():
                print(f"{s}: already done", flush=True)
                continue
            print(f"== {s}", flush=True)
            if s.startswith("cuts_"):
                res = run_cuts(int(s[5:]), tel, cfg)
            elif s == "variants":
                res = run_whole({f"{v}@{h}": (v, h) for h in HEIGHTS for v in VARIANTS}, tel, cfg)
            elif s == "sizes":
                res = run_whole({f"base@{h}": ("base", h) for h in SWEEP}, tel, cfg)
            else:
                _, v, h = s.split("_")
                res = run_trt(v, int(h), tel, cfg, work, engines, gpu_key)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps({"step": s, "quick": a.quick, "environment": env, "result": res}, indent=1))
            tmp.replace(f)
            gc.collect()
            torch.cuda.empty_cache()
    print(report(out))


if __name__ == "__main__":
    main()
