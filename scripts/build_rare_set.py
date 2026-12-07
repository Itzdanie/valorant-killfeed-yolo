"""Choose mined rare-row frames to label and lay them out as train/val/test.

    python scripts/build_rare_set.py --max 185 25 104
"""

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

PRIORITY = ("ability", "special", "teamkill", "environment", "no_icon", "low_conf", "lookalike")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mined", type=Path, default=Path("data/rare"))
    ap.add_argument("--pools", type=Path, default=Path("data/clip_pools_rare.json"))
    ap.add_argument("--out", type=Path, default=Path("data/rare_real"))
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max", type=int, nargs=3, default=[0, 0, 0], metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    pools = json.loads(args.pools.read_text(encoding="utf-8"))["pools"]
    session = {it["clip_id"]: it["session"] for items in pools.values() for it in items}
    train_sess = sorted({it["session"] for it in pools["rare_train"]})
    rng = random.Random(args.seed)
    rng.shuffle(train_sess)
    val_sess = set(train_sess[: round(args.val_frac * len(train_sess))])

    frames: dict[str, dict] = {}
    with (args.mined / "candidates.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            split = "test" if r["pool"] == "rare_test" else ("val" if session[r["clip_id"]] in val_sess else "train")
            fr = frames.setdefault(r["file"], {"file": r["file"], "clip_id": r["clip_id"], "session": session[r["clip_id"]],
                                               "split": split, "reasons": set(), "icons": set()})
            fr["reasons"].add(r["reason"])
            if r["icon"]:
                fr["icons"].add(r["icon"])

    by_split = defaultdict(list)
    for fr in frames.values():
        fr["rank"] = min(PRIORITY.index(x) for x in fr["reasons"])
        by_split[fr["split"]].append(fr)
    if args.out.exists():
        shutil.rmtree(args.out)
    rows = []
    for split, cap in zip(("train", "val", "test"), args.max):
        lst = sorted(by_split[split], key=lambda f: f["file"])
        tie = {f["file"]: rng.random() for f in lst}  # seeded random order within a priority level
        lst.sort(key=lambda f: (f["rank"], tie[f["file"]]))
        keep = lst[:cap] if cap else lst
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        for fr in keep:
            shutil.copy2(args.mined / "frames" / fr["file"], args.out / "images" / split / Path(fr["file"]).name)
            rows.append({"split": split, "file": Path(fr["file"]).name, "clip_id": fr["clip_id"], "session": fr["session"],
                         "reasons": "+".join(sorted(fr["reasons"], key=PRIORITY.index)),
                         "pred_icons": "+".join(sorted(fr["icons"])),
                         "image": f"images/{split}/{Path(fr['file']).name}"})
        print(f"  {split:5s} {len(keep):4d} of {len(lst):4d} frames  "
              f"{dict(Counter(PRIORITY[f['rank']] for f in keep))}")

    # make sure no session or clip got split across train/val/test
    seen = {}
    for r in rows:
        for key in (r["session"], r["clip_id"]):
            assert seen.setdefault(key, r["split"]) == r["split"], f"{key} spans splits"
    with (args.out / "selection.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} frames under {args.out.resolve()}")


if __name__ == "__main__":
    main()
