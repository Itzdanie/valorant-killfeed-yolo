"""Split the clips not used so far into rare_train / rare_test by session.

    python scripts/make_rare_pools.py
"""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

from kfd.frames import group_sessions, read_index


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, default=Path("data/clip_index.csv"))
    ap.add_argument("--used", type=Path, nargs="+", default=[Path("data/clip_pools.json")])
    ap.add_argument("--out", type=Path, default=Path("data/clip_pools_rare.json"))
    ap.add_argument("--gap-min", type=float, default=90.0)
    ap.add_argument("--min-dur", type=float, default=10.0)
    ap.add_argument("--max-dur", type=float, default=200.0)
    ap.add_argument("--test-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists; pools are fixed once made (use --force only before any labelling)")

    used = {}
    for f in args.used:
        for pool, items in json.loads(f.read_text(encoding="utf-8"))["pools"].items():
            for it in items:
                used[it["clip_id"]] = pool
    clips = sorted((c for c in read_index(args.index) if c.recorded), key=lambda c: c.recorded)
    t_used = [datetime.fromisoformat(c.recorded) for c in clips if c.clip_id in used]

    groups = group_sessions(clips, args.gap_min)

    def near_used(g) -> bool:
        lo, hi = datetime.fromisoformat(g[0].recorded), datetime.fromisoformat(g[-1].recorded)
        return any((lo - t).total_seconds() / 60 <= args.gap_min and (t - hi).total_seconds() / 60 <= args.gap_min
                   for t in t_used)

    free = [[c for c in g if args.min_dur <= c.duration <= args.max_dur] for g in groups if not near_used(g)]
    free = [g for g in free if g]
    rng = random.Random(args.seed)
    rng.shuffle(free)
    n_total = sum(len(g) for g in free)
    pools = {"rare_test": [], "rare_train": []}
    for k, g in enumerate(free):
        pool = "rare_test" if len(pools["rare_test"]) < args.test_frac * n_total else "rare_train"
        for c in g:
            pools[pool].append({"clip_id": c.clip_id, "path": c.path, "session": f"r{k:03d}",
                                "duration": c.duration, "recorded": c.recorded})

    # double-check: none of these clips were used before, and no session is split
    sess = {}
    for pool, items in pools.items():
        for it in items:
            assert it["clip_id"] not in used, f"{it['clip_id']} already in pool {used[it['clip_id']]}"
            assert sess.setdefault(it["session"], pool) == pool
    out = {"seed": args.seed, "gap_min": args.gap_min, "test_frac": args.test_frac,
           "created": datetime.now().isoformat(timespec="seconds"), "excluded_pool_files": [str(f) for f in args.used],
           "pools": pools}
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"{len(clips)} dated clips indexed, {len(used)} already used, {n_total} free clips in {len(free)} sessions")
    for p, items in pools.items():
        print(f"  {p:10s} {len(items):3d} clips, {len({i['session'] for i in items})} sessions, "
              f"{sum(i['duration'] for i in items) / 60:.0f} min")
    print(f"wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
