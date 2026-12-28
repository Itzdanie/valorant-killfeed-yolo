"""Sample frames from every pooled clip: bg every 2 s, real every 1 s.

    python scripts/extract_frames.py
"""

import argparse
import csv
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from kfd.frames import extract_every, require_ffmpeg


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pools", type=Path, default=Path("data/clip_pools.json"))
    ap.add_argument("--out", type=Path, default=Path("data/frames"))
    ap.add_argument("--bg-step", type=float, default=2.0)
    ap.add_argument("--real-step", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    require_ffmpeg()

    pools = json.loads(args.pools.read_text(encoding="utf-8"))["pools"]
    if args.out.exists():
        shutil.rmtree(args.out)

    jobs = []
    for pool, items in pools.items():
        step = args.bg_step if pool == "bg" else args.real_step
        for it in items:
            jobs.append((pool, it, step))

    def run(job):
        pool, it, step = job
        outs = extract_every(it["path"], step, it["duration"], args.out / pool, it["clip_id"])
        return [(pool, it["clip_id"], it["session"], p) for p in outs]

    rows = []
    with ThreadPoolExecutor(args.workers) as ex:
        for res in ex.map(run, jobs):
            rows.extend(res)

    # sanity check: no clip should end up in two pools
    clip_pool = {}
    for pool, clip, _, _ in rows:
        assert clip_pool.setdefault(clip, pool) == pool, f"clip {clip} appears in two pools"

    man = args.out / "manifest.csv"
    with man.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pool", "clip_id", "session", "t", "path"])
        for pool, clip, sess, p in rows:
            t = float(p.stem.rsplit("_t", 1)[1])
            w.writerow([pool, clip, sess, f"{t:.2f}", p.relative_to(args.out).as_posix()])

    for pool in pools:
        n = sum(1 for r in rows if r[0] == pool)
        print(f"  {pool:10s} {n:5d} frames from {len(pools[pool])} clips")
    print(f"wrote {len(rows)} frames under {args.out.resolve()}\nwrote {man.resolve()}")


if __name__ == "__main__":
    main()
