"""Pick real frames to label (about one per new kill row), saved as canonical feed crops.

    python scripts/select_real.py
"""

import argparse
import csv
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from kfd.feed_activity import slot_one_colour, slot_scores_canon, slot_two_tone
from kfd.frames import canon_row_right, canon_row_slots, load_crop, read_manifest

SPLITS = {"real_train": "train", "real_val": "val", "real_test": "test"}


def fingerprints(crop: Image.Image, scores: list[float], thr: float) -> list[np.ndarray]:
    g = np.asarray(crop.convert("L"), dtype=np.float32)
    row_like = [two or one for two, one in zip(slot_two_tone(crop), slot_one_colour(crop))]
    x1 = int(round(canon_row_right()))
    out = []
    for (top, bot), s, ok in zip(canon_row_slots(), scores, row_like):
        if s < thr or not ok:  # kills show both team colours, team kills and revives one
            continue
        band = g[int(round(top)):int(round(bot)), x1 - 420:x1]
        small = np.asarray(Image.fromarray(band.astype(np.uint8)).resize((105, 10), Image.BILINEAR), np.float32)
        out.append(small)
    return out


def analyse(path: Path, thr: float):
    crop = load_crop(path)
    scores = slot_scores_canon(crop)
    return crop, scores, fingerprints(crop, scores, thr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=Path, default=Path("data/frames"))
    ap.add_argument("--out", type=Path, default=Path("data/real"))
    ap.add_argument("--row-thr", type=float, default=0.25, help="slot score for an occupied slot")
    ap.add_argument("--match", type=float, default=14.0, help="mean abs grey diff for 'same row'")
    ap.add_argument("--memory", type=int, default=3, help="frames of history a row is matched against")
    ap.add_argument("--min-gap", type=float, default=2.0, help="min seconds between kept frames of a clip")
    args = ap.parse_args()

    man = [r for r in read_manifest(args.frames) if r["pool"] in SPLITS]
    by_clip = defaultdict(list)
    for r in man:
        by_clip[(r["pool"], r["clip_id"])].append(r)

    if args.out.exists():
        shutil.rmtree(args.out)

    def run_clip(key):
        pool, clip = key
        items = sorted(by_clip[key], key=lambda r: float(r["t"]))
        history: list[list[np.ndarray]] = []
        kept, last_t = [], -1e9
        for r in items:
            crop, scores, fps = analyse(args.frames / r["path"], args.row_thr)
            seen = [f for h in history[-args.memory:] for f in h]
            new = [f for f in fps if not any(np.abs(f - s).mean() < args.match for s in seen)]
            history.append(fps)
            t = float(r["t"])
            if new and t - last_t >= args.min_gap:
                kept.append((r, crop, len(fps), len(new)))
                last_t = t
        return pool, clip, kept

    rows = []
    with ThreadPoolExecutor(6) as ex:
        for pool, clip, kept in ex.map(run_clip, sorted(by_clip)):
            split = SPLITS[pool]
            for r, crop, n_rows, n_new in kept:
                name = f"{clip}_t{float(r['t']):07.2f}.png"
                dst = args.out / "images" / split / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                crop.save(dst)
                rows.append([split, clip, r["session"], r["t"], n_rows, n_new, f"images/{split}/{name}"])

    with (args.out / "selection.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "clip_id", "session", "t", "rows", "new_rows", "image"])
        w.writerows(rows)

    for split in ("train", "val", "test"):
        sel = [r for r in rows if r[0] == split]
        print(f"  {split:5s} {len(sel):4d} frames from {len({r[1] for r in sel})} clips, "
              f"{sum(r[4] for r in sel)} visible rows, {sum(r[5] for r in sel)} new rows")
    print(f"wrote {len(rows)} canonical crops under {args.out.resolve()}")


if __name__ == "__main__":
    main()
