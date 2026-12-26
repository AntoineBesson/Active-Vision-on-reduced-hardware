#!/usr/bin/env python3
"""Fetch the 19,998 extra Cityscapes images (``leftImg8bit_trainextra.zip``, 44 GB) without ever storing the zip:
each image is read out of the remote zip, re-encoded as JPEG at full size and kept (~9 GB in all).

    python -m scripts.get_trainextra login                  # once, by the account's owner: asks name and password
    python -m scripts.get_trainextra fetch --out ~/avrh_data/trainextra    # unattended, resumable

``login`` keeps neither the name nor the password. It writes the site's session cookies to ``~/.avrh_cityscapes_session``
(readable by the owner only); ``fetch`` deletes that file once every image is there. When the site ends the session,
``fetch`` stops with exit code 3: log in again and submit the same command. Files appear only when complete::

    OUT/images/<city>/<key>.jpg     OUT/skipped.jsonl (unreadable or black images)     OUT/images.json (at the end)

Needs ``requests``, ``remotezip`` and ``opencv``.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from scripts.get_val import PACKAGE_URL, LoginError, login  # noqa: E402

PACKAGE_ID = 4  # leftImg8bit_trainextra.zip
PREFIX, SUFFIX = "leftImg8bit/train_extra/", "_leftImg8bit.png"
SESSION = Path.home() / ".avrh_cityscapes_session"
FRAME_HW = (1024, 2048)


def cmd_login(a) -> None:
    user = input("Cityscapes username: ")
    password = getpass.getpass("Cityscapes password (not shown, not stored): ")
    try:  # one session per connection: a PHP site serves one request at a time per session
        cookies = [login(user, password) for _ in range(a.connections)]
    except LoginError as e:
        raise SystemExit(str(e))
    path = Path(a.session)
    path.unlink(missing_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(cookies, f)
    print(f"LOGIN_OK: {len(cookies)} sessions saved in {path}")


def target(out: Path, member: str) -> Path:
    city, name = member[len(PREFIX):].split("/")
    return out / "images" / city / f"{name[: -len(SUFFIX)]}.jpg"


def convert(png: bytes, quality: int, frame_hw=FRAME_HW) -> bytes:
    """PNG bytes -> JPEG bytes; ``ValueError`` for an image that must not be trained on."""
    a = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR)
    if a is None:
        raise ValueError("unreadable")
    if a.shape[:2] != tuple(frame_hw):
        raise ValueError(f"size {a.shape[:2]}")
    if a.mean() < 2:  # one black image is known in this package (troisdorf)
        raise ValueError("black")
    ok, buf = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("not encodable")
    return buf.tobytes()


def fetch(open_zip, sessions: list, out: Path, quality: int = 90, max_gb: float = 11.0, limit: int = 0,
          retries: int = 6, wait_s: float = 20.0, frame_hw=FRAME_HW) -> bool:
    """Every member of the remote zip into ``out`` with one thread per session. True when all are there."""
    out.mkdir(parents=True, exist_ok=True)
    skipped = out / "skipped.jsonl"
    with open_zip(sessions[0]) as z:
        members = sorted(n for n in z.namelist() if n.startswith(PREFIX) and n.endswith(SUFFIX))
    if not members:
        raise SystemExit(f"no member under {PREFIX!r}")
    members = members[:limit] if limit else members
    bad = {json.loads(s)["member"] for s in skipped.read_text().splitlines()} if skipped.exists() else set()
    todo = [m for m in members if m not in bad and not target(out, m).exists()]
    size = sum(f.stat().st_size for f in (out / "images").glob("*/*.jpg"))
    print(f"[trainextra] {len(members)} images, {len(todo)} to fetch, {size / 1e9:.2f} GB so far", flush=True)
    lock, state, t0 = threading.Lock(), {"next": 0, "done": 0, "size": size, "stop": ""}, time.time()

    def worker(cookies) -> None:
        z, m, fails = None, None, 0
        try:
            while True:
                if m is None:
                    with lock:
                        if state["stop"] or state["next"] >= len(todo):
                            return
                        m = todo[state["next"]]
                        state["next"] += 1
                try:
                    z = z or open_zip(cookies)
                    data = z.read(m)  # remotezip checks the CRC
                except Exception as e:  # network, or the site ended the session
                    z, fails = None, fails + 1
                    print(f"[trainextra] {type(e).__name__} on {m} (try {fails}/{retries})", flush=True)
                    if fails >= retries:
                        with lock:
                            state["stop"] = state["stop"] or "connection or session lost"
                        return
                    time.sleep(wait_s * fails)
                    continue
                fails = 0
                try:
                    jpg = convert(data, quality, frame_hw)
                except ValueError as e:
                    with lock, open(skipped, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"member": m, "why": str(e)}) + "\n")
                    m = None
                    continue
                dst = target(out, m)
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(f".{os.getpid()}.tmp")
                tmp.write_bytes(jpg)
                tmp.replace(dst)
                m = None
                with lock:
                    state["done"] += 1
                    state["size"] += len(jpg)
                    if state["size"] > max_gb * 1e9:
                        state["stop"] = state["stop"] or f"over the {max_gb} GB limit"
                    if state["done"] % 200 == 0:
                        rate = state["done"] / (time.time() - t0)
                        print(f"[trainextra] {state['done']}/{len(todo)}, {state['size'] / 1e9:.2f} GB, "
                              f"{(len(todo) - state['done']) / rate / 3600:.1f} h left", flush=True)
        except BaseException as e:  # disk full, a bug: stop the others too instead of losing one thread silently
            with lock:
                state["stop"] = state["stop"] or f"{type(e).__name__}: {e}"

    with ThreadPoolExecutor(len(sessions)) as pool:
        list(pool.map(worker, sessions))
    bad = {json.loads(s)["member"] for s in skipped.read_text().splitlines()} if skipped.exists() else set()
    left = [m for m in members if m not in bad and not target(out, m).exists()]
    if left:
        print(f"[trainextra] STOPPED: {state['stop']}; {len(left)} images left", flush=True)
        return False
    keys = sorted(f"{p.parent.name}/{p.stem}" for p in (out / "images").glob("*/*.jpg"))
    (out / "images.json").write_text(json.dumps({"images": len(keys), "skipped": sorted(bad), "jpeg_quality": quality,
                                                 "bytes": state["size"], "complete": not limit}, indent=1))
    print(f"[trainextra] FETCH_OK: {len(keys)} images, {len(bad)} skipped, {state['size'] / 1e9:.2f} GB", flush=True)
    return True


def cmd_fetch(a) -> None:
    from remotezip import RemoteZip

    session = Path(a.session)
    if not session.exists():
        print(f"{session} is missing: run `python -m scripts.get_trainextra login` first")
        sys.exit(3)
    sessions = json.loads(session.read_text())
    try:
        ok = fetch(lambda c: RemoteZip(PACKAGE_URL.format(PACKAGE_ID), cookies=c), sessions, Path(a.out).expanduser(),
                   a.quality, a.max_gb, a.limit)
    except Exception as e:  # the very first read of the zip failed
        print(f"[trainextra] cannot open the package ({type(e).__name__}): log in again")
        ok = False
    if not ok:
        sys.exit(3)
    if not a.limit:
        session.unlink()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("login")
    s.add_argument("--connections", type=int, default=4)
    s.set_defaults(fn=cmd_login)
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    f.add_argument("--quality", type=int, default=90)
    f.add_argument("--max-gb", type=float, default=11.0, help="stop before the home folder fills up")
    f.add_argument("--limit", type=int, default=0, help="first N images only (a trial)")
    f.set_defaults(fn=cmd_fetch)
    for q in (s, f):
        q.add_argument("--session", default=str(SESSION))
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
