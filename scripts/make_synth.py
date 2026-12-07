"""Build the synthetic YOLO dataset (train/val split by background session).

    python scripts/make_synth.py --n 5000 --out data/synth --seed 0
"""

import argparse
import csv
import json
import random
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from PIL import Image

from kfd.classes import CLASS_NAMES, extra_asset_files, write_dataset_yaml
from kfd.composite import CompositeParams, make_composite
from kfd.render import yolo_lines

_BG_BY_SPLIT: dict[str, list[dict]] = {}
_FRAMES = Path()
_OUT = Path()
_SEED = 0
_PARAMS = CompositeParams()


def _init(bg, frames, out, seed, params):
    global _BG_BY_SPLIT, _FRAMES, _OUT, _SEED, _PARAMS
    _BG_BY_SPLIT = {s: [b for b in bg if b["split"] == s] for s in ("train", "val")}
    _FRAMES, _OUT, _SEED, _PARAMS = frames, out, seed, params


def _make(job):
    i, split = job
    rng = random.Random(f"{_SEED}-{i}")
    b = rng.choice(_BG_BY_SPLIT[split])
    comp = make_composite(Image.open(_FRAMES / b["path"]), rng, _PARAMS)
    stem = f"synth_{i:05d}"
    comp.image.save(_OUT / "images" / split / f"{stem}.jpg", quality=95)
    w, h = comp.image.size
    lines = yolo_lines(comp.boxes, w, h)
    (_OUT / "labels" / split / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    meta = {"image": f"images/{split}/{stem}.jpg", "bg": b["path"], "bg_session": b["session"],
            "rows": comp.rows}
    return split, [bx.cls for bx in comp.boxes], meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--bg", type=Path, default=Path("data/bg_empty.csv"))
    ap.add_argument("--frames", type=Path, default=Path("data/frames"))
    ap.add_argument("--out", type=Path, default=Path("data/synth"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--p-revive", type=float, default=0.0,
                    help="fraction of rows drawn as revive rows (0 reproduces the first dataset)")
    ap.add_argument("--p-teamkill", type=float, default=0.0,
                    help="fraction of kill rows drawn as team kills (one team colour on both sides)")
    ap.add_argument("--p-numeral", type=float, default=None,
                    help="fraction of rows with a kill-streak numeral (default: the sampler's 0.06)")
    ap.add_argument("--p-ability", type=float, default=None,
                    help="fraction of rows with an ability kill icon (default: the sampler's 0.10)")
    ap.add_argument("--p-special", type=float, default=None,
                    help="fraction of rows with a special (spike, fall, door, ...) icon (default 0.03)")
    ap.add_argument("--extra-assets", type=Path, default=None,
                    help="folder of real-frame icon cutouts, <class>/*.png (scripts/cut_icons.py)")
    ap.add_argument("--p-extra", type=float, default=0.6,
                    help="chance a drawn icon with cutouts uses a cutout instead of the generator asset")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    # only pass settings that were actually changed, so a plain run still rebuilds synth_v1 exactly
    # (p_revive / p_teamkill count as unchanged at 0; the others whenever they're given)
    changed = {"p_revive": args.p_revive or None, "p_teamkill": args.p_teamkill or None,
               "p_numeral": args.p_numeral, "p_ability": args.p_ability, "p_special": args.p_special}
    spec = {k: v for k, v in changed.items() if v is not None}
    extra = extra_asset_files(args.extra_assets)
    extra_kw = {"extra": extra, "p_extra": args.p_extra} if extra else {}
    extra_log = {"extra_assets": str(args.extra_assets), "p_extra": args.p_extra,
                 "extra_counts": {k: len(v) for k, v in extra.items()}} if extra else {}
    params = CompositeParams(spec_kwargs={**spec, **extra_kw})
    spec_log = {**spec, **extra_log}

    with args.bg.open(encoding="utf-8") as f:
        bg = list(csv.DictReader(f))

    # grab background sessions for val until it holds about val_frac of the frames
    sess = Counter(b["session"] for b in bg)
    order = sorted(sess)
    random.Random(args.seed).shuffle(order)
    val_sess, acc = set(), 0
    for s in order:
        if acc >= args.val_frac * len(bg):
            break
        val_sess.add(s)
        acc += sess[s]
    for b in bg:
        b["split"] = "val" if b["session"] in val_sess else "train"
    assert not ({b["session"] for b in bg if b["split"] == "train"} & val_sess)

    if args.out.exists():
        shutil.rmtree(args.out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (args.out / sub).mkdir(parents=True)

    n_val = round(args.n * args.val_frac)
    jobs = [(i, "val" if i < n_val else "train") for i in range(args.n)]
    counts = {"train": Counter(), "val": Counter()}
    n_img = Counter()
    empty = Counter()
    with ProcessPoolExecutor(args.workers, initializer=_init,
                             initargs=(bg, args.frames, args.out, args.seed, params)) as ex, \
            (args.out / "meta.jsonl").open("w", encoding="utf-8") as mf:
        for k, (split, classes, meta) in enumerate(ex.map(_make, jobs, chunksize=16)):
            counts[split].update(classes)
            n_img[split] += 1
            empty[split] += not classes
            mf.write(json.dumps(meta) + "\n")
            if (k + 1) % 500 == 0:
                print(f"  {k + 1}/{args.n}", flush=True)

    (args.out / "classes.txt").write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    write_dataset_yaml(args.out / "dataset.yaml")
    stats = {
        "seed": args.seed, "n": args.n, "spec_kwargs": spec_log,
        "images": dict(n_img), "empty_images": dict(empty),
        "bg_frames": {s: sum(b["split"] == s for b in bg) for s in ("train", "val")},
        "bg_sessions": {"train": sorted({b["session"] for b in bg} - val_sess), "val": sorted(val_sess)},
        "instances": {s: {c: counts[s][c] for c in CLASS_NAMES} for s in counts},
    }
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    tot = counts["train"] + counts["val"]
    zero = [c for c in CLASS_NAMES if tot[c] == 0]
    print(f"images: {dict(n_img)}  empty: {dict(empty)}  instances: {sum(tot.values())}")
    print(f"bg frames train/val: {stats['bg_frames']}  val sessions: {sorted(val_sess)}")
    print("min/median/max per-class (train):",
          min(counts['train'][c] for c in CLASS_NAMES),
          sorted(counts['train'][c] for c in CLASS_NAMES)[len(CLASS_NAMES) // 2],
          max(counts['train'][c] for c in CLASS_NAMES))
    print("classes with zero instances:", zero or "none")
    print(f"wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
