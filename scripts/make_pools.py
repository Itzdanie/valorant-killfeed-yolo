"""Assign clips to bg / real_train / real_val / real_test, whole sessions at a time. Fixed once made.

    python scripts/make_pools.py
"""

import argparse
import json
import random
from collections import Counter
from datetime import datetime
from pathlib import Path

from kfd.frames import group_sessions, read_index

POOLS = {"bg": 24, "real_train": 24, "real_val": 8, "real_test": 16}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, default=Path("data/clip_index.csv"))
    ap.add_argument("--out", type=Path, default=Path("data/clip_pools.json"))
    ap.add_argument("--gap-min", type=float, default=90.0)
    ap.add_argument("--per-session", type=int, default=3)
    ap.add_argument("--min-dur", type=float, default=20.0)
    ap.add_argument("--max-dur", type=float, default=120.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} exists; pools are fixed once assigned (use --force to overwrite)")

    rng = random.Random(args.seed)
    # Group before the length filter: a clip too short or long to use still links the two halves of its match.
    dated = sorted((c for c in read_index(args.index) if c.recorded), key=lambda c: c.recorded)
    groups = [[c for c in g if args.min_dur <= c.duration <= args.max_dur]
              for g in group_sessions(dated, args.gap_min)]
    groups = [g for g in groups if g]
    rng.shuffle(groups)

    # Hand whole sessions to whichever pool is furthest from its target, so one match
    # can never end up in both train and test.
    need = dict(POOLS)
    assign: dict[str, list[dict]] = {p: [] for p in POOLS}
    for g in groups:
        open_pools = [p for p in POOLS if need[p] > 0]
        if not open_pools:
            break
        pool = max(open_pools, key=lambda p: need[p] / POOLS[p])
        take = rng.sample(g, min(len(g), args.per_session, need[pool]))
        sid = f"s{groups.index(g):03d}"
        for c in sorted(take, key=lambda c: c.recorded):
            assign[pool].append({"clip_id": c.clip_id, "path": c.path, "session": sid,
                                 "recorded": c.recorded, "width": c.width, "height": c.height,
                                 "duration": c.duration})
        need[pool] -= len(take)

    # double-check nothing leaked
    seen_clip, seen_sess = {}, {}
    for p, items in assign.items():
        for it in items:
            assert it["clip_id"] not in seen_clip, f"clip {it['clip_id']} in {seen_clip.get(it['clip_id'])} and {p}"
            assert seen_sess.get(it["session"], p) == p, f"session {it['session']} spans pools"
            seen_clip[it["clip_id"]] = p
            seen_sess[it["session"]] = p

    out = {"seed": args.seed, "gap_min": args.gap_min, "per_session": args.per_session,
           "created": datetime.now().isoformat(timespec="seconds"), "pools": assign}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(f"{sum(len(g) for g in groups)} eligible clips in {len(groups)} sessions")
    for p, items in assign.items():
        months = Counter(i["recorded"][:7] for i in items)
        print(f"  {p:10s} {len(items):3d} clips, {len({i['session'] for i in items})} sessions, "
              f"{sum(i['duration'] for i in items)/60:.1f} min, months {dict(sorted(months.items()))}")
    print(f"wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
