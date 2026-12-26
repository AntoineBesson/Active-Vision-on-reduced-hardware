#!/usr/bin/env python3
"""Fetch the 19,998 extra Cityscapes images (``leftImg8bit_trainextra.zip``, 44 GB) without ever storing the zip:
each image is read out of the remote zip, re-encoded as JPEG at full size and kept (~6-8 GB in all).

    python -m scripts.get_trainextra login                  # once, by the account's owner: asks name and password
    python -m scripts.get_trainextra fetch --out ~/avrh_data/trainextra    # unattended, resumable

``login`` keeps neither the name nor the password. It writes the site's session cookies to ``~/.avrh_cityscapes_session``
(readable by the owner only); ``fetch`` deletes that file as soon as it has read it. ``fetch`` may be started before the
login: it waits for the session file, and when the site ends the session it waits for a new login (``--wait-hours``,
then exit code 3; starting it again goes on where it stopped). Files appear only when complete::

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
from collections import deque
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
    tmp = path.with_name(path.name + ".tmp")
    tmp.unlink(missing_ok=True)
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(cookies, f)
    tmp.replace(path)  # a waiting `fetch` never sees half a file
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


def _skipped(path: Path) -> set:
    return {json.loads(s)["member"] for s in path.read_text().splitlines()} if path.exists() else set()


def _members(open_zip, sessions: list) -> list:
    """The package's images, or [] when no session opens it (one may be dead while another works)."""
    for i, cookies in enumerate(sessions):
        try:
            with open_zip(cookies) as z:
                return sorted(n for n in z.namelist() if n.startswith(PREFIX) and n.endswith(SUFFIX))
        except Exception as e:
            print(f"[trainextra] session {i + 1}/{len(sessions)} cannot open the package: {type(e).__name__}", flush=True)
    return []


def fetch(open_zip, sessions: list, out: Path, quality: int = 85, max_gb: float = 8.5, limit: int = 0,
          retries: int = 6, wait_s: float = 20.0, frame_hw=FRAME_HW, project_after: int = 300) -> bool:
    """Every member of the remote zip into ``out`` with one thread per session. True when all are there, False when a new
    login is needed; ``SystemExit(4)`` for what a login cannot repair (disk, size limit, a bug).

    A session that fails ``retries`` times in a row retires and gives its image back; the others go on. After
    ``project_after`` images the final size is projected, so that a run that cannot fit stops early."""
    out.mkdir(parents=True, exist_ok=True)
    skipped = out / "skipped.jsonl"
    members = _members(open_zip, sessions)
    if not members:
        return False
    members = members[:limit] if limit else members
    bad = _skipped(skipped)
    todo = deque(m for m in members if m not in bad and not target(out, m).exists())
    n_todo, have = len(todo), [f.stat().st_size for f in (out / "images").glob("*/*.jpg")]
    print(f"[trainextra] {len(members)} images, {n_todo} to fetch, {sum(have) / 1e9:.2f} GB so far", flush=True)
    lock, t0 = threading.Lock(), time.time()
    state = {"done": 0, "size": sum(have), "stop": ""}

    def skip(m: str, why: str) -> None:
        with lock, open(skipped, "a", encoding="utf-8") as f:
            f.write(json.dumps({"member": m, "why": why}) + "\n")

    def store(m: str, jpg: bytes) -> None:
        dst = target(out, m)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_bytes(jpg)
        tmp.replace(dst)
        with lock:
            state["done"] += 1
            state["size"] += len(jpg)
            n = len(have) + state["done"]
            total = state["size"] / n * len(members)
            if state["size"] > max_gb * 1e9 or (state["done"] == project_after and total > max_gb * 1e9):
                state["stop"] = state["stop"] or f"{total / 1e9:.1f} GB expected in all, the limit is {max_gb} GB"
            if state["done"] % 200 == 0:
                rate = state["done"] / max(1e-6, time.time() - t0)
                print(f"[trainextra] {state['done']}/{n_todo}, {state['size'] / 1e9:.2f} GB of ~{total / 1e9:.1f}, "
                      f"{(n_todo - state['done']) / rate / 3600:.1f} h left", flush=True)

    def worker(cookies) -> None:
        z, fails, corrupt = None, 0, 0
        try:
            while True:
                with lock:
                    if state["stop"] or not todo:
                        return
                    m = todo.popleft()
                while True:
                    try:
                        z = z or open_zip(cookies)
                        data = z.read(m)  # remotezip checks the CRC
                        fails = corrupt = 0
                        break
                    except Exception as e:  # network, or the site ended this session
                        corrupt += z is not None and "CRC" in str(e)
                        if z is not None:
                            z.close()
                        z, fails, data = None, fails + 1, None
                        print(f"[trainextra] {type(e).__name__} on {m} (try {fails}/{retries})", flush=True)
                        if corrupt >= 3:  # the image itself is damaged on the site
                            fails = corrupt = 0
                            break
                        if fails >= retries:
                            with lock:
                                todo.append(m)
                            print("[trainextra] one session retires", flush=True)
                            return
                        time.sleep(wait_s * fails)
                if data is None:
                    skip(m, "damaged")
                    continue
                try:
                    jpg = convert(data, quality, frame_hw)
                except ValueError as e:
                    skip(m, str(e))
                    continue
                store(m, jpg)
        except BaseException as e:  # disk full, a bug: stop the others too instead of losing one thread silently
            with lock:
                state["stop"] = state["stop"] or f"{type(e).__name__}: {e}"
        finally:
            if z is not None:
                z.close()

    with ThreadPoolExecutor(len(sessions)) as pool:
        list(pool.map(worker, sessions))
    bad = _skipped(skipped)
    left = [m for m in members if m not in bad and not target(out, m).exists()]
    if state["stop"]:
        print(f"[trainextra] STOPPED: {state['stop']}; {len(left)} images left", flush=True)
        raise SystemExit(4)
    if left:
        print(f"[trainextra] every session is lost; {len(left)} images left", flush=True)
        return False
    n = len(list((out / "images").glob("*/*.jpg")))
    tmp = out / "images.json.tmp"
    tmp.write_text(json.dumps({"images": n, "skipped": sorted(bad), "jpeg_quality": quality, "bytes": state["size"],
                               "complete": not limit}, indent=1))
    tmp.replace(out / "images.json")
    print(f"[trainextra] FETCH_OK: {n} images, {len(bad)} skipped, {state['size'] / 1e9:.2f} GB", flush=True)
    return True


def take_login(session: Path, hours: float, poll_s: float = 15.0) -> list:
    """Wait for the session file, read it and delete it at once, so that no session stays on the shared disk.
    Exit code 3 when none comes within ``hours``."""
    end, told = time.time() + hours * 3600, False
    while not session.exists():
        if time.time() >= end:
            print("[trainextra] no login: start this again, then run scripts/cluster/trainextra_login.sh")
            sys.exit(3)
        if not told:
            print("[trainextra] WAITING_FOR_LOGIN (scripts/cluster/trainextra_login.sh)", flush=True)
            told = True
        time.sleep(min(poll_s, max(0.0, end - time.time())))
    text = session.read_text()
    session.unlink()
    return json.loads(text)


def cmd_fetch(a, open_zip=None, poll_s: float = 15.0, **kw) -> None:
    if open_zip is None:
        from remotezip import RemoteZip

        open_zip = lambda c: RemoteZip(PACKAGE_URL.format(PACKAGE_ID), cookies=c)  # noqa: E731
    # only a lost session leads to a new wait; every other error ends the job
    while not fetch(open_zip, take_login(Path(a.session), a.wait_hours, poll_s), Path(a.out).expanduser(), a.quality,
                    a.max_gb, a.limit, **kw):
        pass


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("login")
    s.add_argument("--connections", type=int, default=4)
    s.set_defaults(fn=cmd_login)
    f = sub.add_parser("fetch")
    f.add_argument("--out", required=True)
    f.add_argument("--quality", type=int, default=85)
    f.add_argument("--max-gb", type=float, default=8.5, help="stop before the home folder fills up")
    f.add_argument("--limit", type=int, default=0, help="first N images only (a trial)")
    f.add_argument("--wait-hours", type=float, default=0, help="wait this long for a login, each time one is needed")
    f.set_defaults(fn=cmd_fetch)
    for q in (s, f):
        q.add_argument("--session", default=str(SESSION))
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
