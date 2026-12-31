"""Sample frames from every pooled clip: bg every 2 s, real every 1 s.

    python scripts/extract_frames.py
"""

import argparse
import csv
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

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
    # Write the new frames next to the old ones and only swap them in once every clip was read,
    # so a damaged clip or a crash leaves the old frames and manifest as they were.
    args.out = args.out.resolve()  # if it's a link, replace the folder it points to, not the link
    if args.out.exists() and not args.out.is_dir():
        raise SystemExit(f"--out {args.out} is a file, not a folder")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    # not tempfile.mkdtemp: its folder is owner-only, and would stay so as --out
    run_id = uuid4().hex[:8]
    staging = args.out.with_name(f".{args.out.name}.new-{run_id}")
    staging.mkdir()
    try:
        jobs = []
        for pool, items in pools.items():
            step = args.bg_step if pool == "bg" else args.real_step
            for it in items:
                jobs.append((pool, it, step))

        def run(job):
            pool, it, step = job
            outs = extract_every(it["path"], step, it["duration"], staging / pool, it["clip_id"])
            return [(pool, it["clip_id"], it["session"], p) for p in outs]

        rows = []
        with ThreadPoolExecutor(args.workers) as ex:
            for res in ex.map(run, jobs):
                rows.extend(res)

        # sanity check: no clip should end up in two pools
        clip_pool = {}
        for pool, clip, _, _ in rows:
            assert clip_pool.setdefault(clip, pool) == pool, f"clip {clip} appears in two pools"

        man = staging / "manifest.csv"
        with man.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["pool", "clip_id", "session", "t", "path"])
            for pool, clip, sess, p in rows:
                t = float(p.stem.rsplit("_t", 1)[1])
                w.writerow([pool, clip, sess, f"{t:.2f}", p.relative_to(staging).as_posix()])

        for pool in pools:
            n = sum(1 for r in rows if r[0] == pool)
            print(f"  {pool:10s} {n:5d} frames from {len(pools[pool])} clips")
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise

    backup = None
    if args.out.exists():
        backup = args.out.with_name(f".{args.out.name}.old-{run_id}")
        try:
            args.out.rename(backup)
        except OSError as e:  # on Windows: a file in it is open
            shutil.rmtree(staging, ignore_errors=True)
            raise SystemExit(f"could not replace {args.out} ({e.strerror}); the old frames are unchanged. "
                             "Close any program that is using that folder or a file in it, then run this again.")
    try:
        staging.rename(args.out)
    except BaseException:
        if backup is not None:
            backup.rename(args.out)
        shutil.rmtree(staging, ignore_errors=True)
        raise
    if backup is not None:
        shutil.rmtree(backup)
    man = args.out / "manifest.csv"

    print(f"wrote {len(rows)} frames under {args.out.resolve()}\nwrote {man.resolve()}")


if __name__ == "__main__":
    main()
