"""Keep only bg frames whose kill feed is empty.

    python scripts/select_bg.py
"""

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from kfd.feed_activity import slot_scores
from kfd.frames import read_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--frames", type=Path, default=Path("data/frames"))
    ap.add_argument("--out", type=Path, default=Path("data/bg_empty.csv"))
    ap.add_argument("--thr", type=float, default=0.06, help="max team-colour fraction in any row slot")
    args = ap.parse_args()

    rows = [r for r in read_manifest(args.frames) if r["pool"] == "bg"]

    def score(r):
        return slot_scores(Image.open(args.frames / r["path"]))

    with ThreadPoolExecutor(6) as ex:
        scores = list(ex.map(score, rows))

    kept = [(r, s) for r, s in zip(rows, scores) if max(s) < args.thr]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "session", "t", "path", "max_score"])
        for r, s in kept:
            w.writerow([r["clip_id"], r["session"], r["t"], r["path"], f"{max(s):.4f}"])
    n_clips = len({r["clip_id"] for r, _ in kept})
    print(f"kept {len(kept)}/{len(rows)} bg frames (empty feed, thr={args.thr}) from {n_clips} clips")
    print(f"wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
