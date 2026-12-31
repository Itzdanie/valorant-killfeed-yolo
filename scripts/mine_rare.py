"""Find rare rows (ability, special, team, environment, low-confidence) in unseen clips.

    python scripts/mine_rare.py --weights runs/runB_real_ft/weights/best.pt
"""

import argparse
import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from kfd.events import detect_rows
from kfd.frames import CANON_H, CANON_W, feed_box, require_ffmpeg
from kfd.model import load_yolo

LOOKALIKES = {"weapon_sheriff"}
REASONS = ("ability", "special", "no_icon", "low_conf", "teamkill", "environment", "lookalike")


def feed_frames(path: str, width: int, height: int, step: float):
    x0, y0, x1, y1 = feed_box(width, height)
    w, h = x1 - x0, y1 - y0
    # convert to rgb24 before cropping, otherwise ffmpeg rounds the odd crop height on yuv420
    # and every frame read from the pipe drifts (this one took a while to find)
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps=1/{step},format=rgb24,crop={w}:{h}:{x0}:{y0}",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    k, n = 0, w * h * 3
    while True:
        buf = proc.stdout.read(n)
        if len(buf) < n:
            assert not buf, f"{path}: partial frame ({len(buf)} of {n} bytes); crop size mismatch"
            break
        crop = Image.fromarray(np.frombuffer(buf, np.uint8).reshape(h, w, 3)).resize((CANON_W, CANON_H), Image.BILINEAR)
        yield k * step, crop
        k += 1
    if proc.wait():
        print(f"warning: ffmpeg failed (exit {proc.returncode}), frames may be missing: {path}", flush=True)


def row_reason(r, low_conf: float) -> tuple[str | None, float]:
    icon_conf = max((d.conf for d in r.dets if d.cls == r.icon), default=0.0)
    if r.kind == "revive":
        return None, icon_conf
    if r.icon and r.icon.startswith("ability_"):
        return "ability", icon_conf
    if r.icon and r.icon.startswith("special_"):
        return "special", icon_conf
    if r.killer is None:
        return "environment", icon_conf
    if r.icon is None:
        return "no_icon", icon_conf
    if r.kind == "teamkill":
        return "teamkill", icon_conf
    if icon_conf < low_conf:
        return "low_conf", icon_conf
    if r.icon in LOOKALIKES:
        return "lookalike", icon_conf
    return None, icon_conf


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pools", type=Path, default=Path("data/clip_pools_rare.json"))
    ap.add_argument("--index", type=Path, default=Path("data/clip_index.csv"))
    ap.add_argument("--weights", type=Path, default=Path("runs/runB_real_ft/weights/best.pt"))
    ap.add_argument("--out", type=Path, default=Path("data/rare"))
    ap.add_argument("--step", type=float, default=1.0)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--low-conf", type=float, default=0.5)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips per pool (testing)")
    args = ap.parse_args()
    require_ffmpeg()

    with args.index.open(encoding="utf-8") as f:
        size = {r["clip_id"]: (int(r["width"]), int(r["height"])) for r in csv.DictReader(f)}
    pools = json.loads(args.pools.read_text(encoding="utf-8"))["pools"]
    model = load_yolo(args.weights)
    out_rows = []

    for pool, items in pools.items():
        items = items[: args.limit] if args.limit else items
        (args.out / "frames" / pool).mkdir(parents=True, exist_ok=True)
        for ci, it in enumerate(items):
            clip = it["clip_id"]
            for old in (args.out / "frames" / pool).glob(f"{clip}_t*.png"):
                old.unlink()
            frames = list(feed_frames(it["path"], *size[clip], args.step))
            seen: dict[tuple, dict] = {}
            cands = []
            for t, crop in frames:
                # per-class NMS here (Ultralytics' default), as when the rare set was mined
                _, rows = detect_rows(model, np.asarray(crop), args.conf, args.imgsz, agnostic=False)
                for r in rows:
                    sig = (r.killer, r.victim, r.kind)
                    s = seen.get(sig)
                    if s is None or t - s["t_last"] > 3 * args.step:
                        s = seen[sig] = {"t0": t, "t_last": t, "rows": []}
                        cands.append(s)
                    s["t_last"] = t
                    s["rows"].append((t, r))
            by_t = dict(frames)
            n_saved = 0
            for s in cands:
                reasons = [(row_reason(r, args.low_conf), t, r) for t, r in s["rows"]]
                flagged = [x for x in reasons if x[0][0]]
                # only keep it if it got flagged in at least half the frames it was seen in
                if not flagged or len(flagged) * 2 < len(reasons):
                    continue
                (reason, icon_conf), _, _ = min(flagged, key=lambda x: REASONS.index(x[0][0]))
                t_pick = min((t for t, _ in s["rows"] if t >= s["t0"] + args.step), default=s["t0"])
                r = next(r for t, r in s["rows"] if t == t_pick)
                name = f"{clip}_t{t_pick:07.2f}.png"
                by_t[t_pick].save(args.out / "frames" / pool / name)
                n_saved += 1
                out_rows.append({"pool": pool, "clip_id": clip, "t": t_pick, "file": f"{pool}/{name}", "reason": reason,
                                 "killer": r.killer, "icon": r.icon, "icon_conf": round(icon_conf, 3), "victim": r.victim,
                                 "kind": r.kind, "row_y": round(r.y, 1), "sightings": len(s["rows"])})
            print(f"[{pool} {ci + 1}/{len(items)}] {clip}: {len(frames)} frames, {n_saved} candidate rows", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "candidates.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]) if out_rows else ["pool"])
        w.writeheader()
        w.writerows(out_rows)
    counts = defaultdict(lambda: defaultdict(int))
    for r in out_rows:
        counts[r["pool"]][r["reason"]] += 1
    print(json.dumps({p: dict(c) for p, c in counts.items()}, indent=1))
    print(f"wrote {len(out_rows)} candidate rows to {(args.out / 'candidates.csv').resolve()}")


if __name__ == "__main__":
    main()
