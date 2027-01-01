#!/usr/bin/env python3
"""Gate 1 of the convolutional network plan (2026-12-22): which candidates are fast enough on the T4.

Reads the JSON files of ``scripts/envelope_latency.py`` (parts ``conv_*``), no GPU needed.

    python -m scripts.convnet_gate1 <folder>                # table and verdict
    python -m scripts.convnet_gate1 <folder> --survivors    # "part size,size" lines worth a TensorRT build

Rule, fixed before any timing. Both engines must pass, on times corrected for GPU heat:

* point A: height >= 640, PyTorch <= 11.3 ms, TensorRT <= 7.75 ms (YOLO26s at 768 high, 79.4 mIoU)
* point B: height >= 768, PyTorch <= 18.1 ms, TensorRT <= 11.4 ms (YOLO26s at 1024 high, 80.8 mIoU)

Heat: each time is multiplied by (PIDNet-S at full size in env-s1) / (PIDNet-S in the same rounds). The bars
are env-s1 times, so this puts both on the same clock.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.envelope_latency import load_parts  # noqa: E402

REF = {"torch": 19.28, "trt": 9.83}  # env-s1 medians of the PIDNet-S full-size anchor, ms
BARS = {"A": {"min_height": 640, "torch": 11.3, "trt": 7.75}, "B": {"min_height": 768, "torch": 18.1, "trt": 11.4}}
MIN_AGREEMENT = 0.99  # an engine that gives other labels than PyTorch timed another network
MARGIN = 1.03  # PyTorch times this close to a bar still get their TensorRT build

Key = Tuple[str, float]


def corrected(parts: List[Dict[str, Any]]) -> Dict[Key, Dict[str, Any]]:
    """(part, height) -> heat-corrected ms per engine; a failed or unusable measure is a note, never a time."""
    out: Dict[Key, Dict[str, Any]] = {}
    for p in parts:
        anchors = {(r["backend"], r["subchunk"]): r["median_ms"] for r in p["cases"].values()
                   if r.get("anchor") and r["model"] == "pidnet_s" and r["size"] == 1.0 and "median_ms" in r}
        for r in p["cases"].values():
            if r.get("anchor"):
                continue
            row = out.setdefault((r["model"], r["size"]), {"notes": []})
            eng, anchor = r["backend"], anchors.get((r["backend"], r["subchunk"]))
            if "median_ms" not in r:
                row["notes"].append(f"no {eng}: {r.get('error', '?')[:80]}")
            elif anchor is None:
                row["notes"].append(f"{eng}: no PIDNet-S anchor")
            elif r["level"] == "eager":
                row["notes"].append("PyTorch eager, not comparable")
            elif r.get("label_agreement", 1.0) < MIN_AGREEMENT:
                row["notes"].append(f"{eng}: engine agrees on {100 * r['label_agreement']:.0f}% of pixels")
            else:
                row[eng] = r["median_ms"] * REF[eng] / anchor
    return out


def passes(row: Dict[str, Any], height: float, bar: Dict[str, float], engines=("torch", "trt"),
           margin: float = 1.0) -> bool:
    return height >= bar["min_height"] and all(e in row and row[e] <= bar[e] * margin for e in engines)


def survivors(rows: Dict[Key, Dict[str, Any]], width: Optional[int] = None) -> Dict[str, List[float]]:
    """Cases fast enough in PyTorch. A width-96 case is left out when width 128 already passes, in both engines,
    every point the 96 could reach: the plan only narrows the decoder where it has to."""
    out: Dict[str, List[float]] = {}
    for (name, h), row in sorted(rows.items()):
        if not name.startswith("conv_") or (width and not name.endswith(f"_{width}")):
            continue
        could = [b for b in BARS.values() if passes(row, h, b, ("torch",), MARGIN)]
        wide = rows.get((name[:-3] + "_128", h), {}) if name.endswith("_96") else {}
        if any(not passes(wide, h, b) for b in could):
            out.setdefault(name, []).append(h)
    return out


def verdict(rows: Dict[Key, Dict[str, Any]]) -> str:
    lines = [f"{'network':<28} {'size':>6} {'PyTorch ms':>11} {'TensorRT ms':>12}  passes"]
    won: Dict[str, List[str]] = {k: [] for k in BARS}
    for (name, h), row in sorted(rows.items()):
        ok = [k for k, b in BARS.items() if name.startswith("conv_") and passes(row, h, b)]
        for k in ok:
            won[k].append(f"{name}@{h:g}")
        ms = [f"{row[e]:.2f}" if e in row else "-" for e in ("torch", "trt")]
        lines.append(f"{name:<28} {h:>6g} {ms[0]:>11} {ms[1]:>12}  {' '.join(ok) or '-'}"
                     + (f"  ({'; '.join(row['notes'])})" if row["notes"] else ""))
    lines += [""] + [f"point {k}: {', '.join(v) if v else 'nothing passes'}" for k, v in won.items()]
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder")
    p.add_argument("--survivors", action="store_true")
    p.add_argument("--width", type=int, default=None, help="with --survivors: this decoder width only")
    a = p.parse_args(argv)
    rows = corrected(load_parts(Path(a.folder)))
    if a.survivors:
        for name, hs in survivors(rows, a.width).items():
            print(name, ",".join(f"{h:g}" for h in hs))
    else:
        print(verdict(rows))


if __name__ == "__main__":
    main()
