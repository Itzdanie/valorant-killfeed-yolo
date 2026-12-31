"""Index every clip in a folder with ffprobe.

    python scripts/index_clips.py --clips <clip folder>
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

from kfd.frames import index_clips, require_ffmpeg, write_index


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--clips", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/clip_index.csv"))
    args = ap.parse_args()
    require_ffmpeg()

    infos = index_clips(args.clips)
    indexed = {c.path for c in infos}
    for clip in sorted(args.clips.glob("*.mp4")):
        if str(clip) not in indexed:
            print(f"skip (could not read): {clip}")
    write_index(infos, args.out)
    res = Counter(f"{c.width}x{c.height}" for c in infos)
    print(f"indexed {len(infos)} clips -> {args.out.resolve()}")
    print("resolutions:", dict(res.most_common()))
    if infos:
        print("date range:", infos[0].recorded, "->", infos[-1].recorded)
        durs = sorted(c.duration for c in infos)
        print(f"duration min/median/max: {durs[0]:.1f}/{durs[len(durs)//2]:.1f}/{durs[-1]:.1f} s")


if __name__ == "__main__":
    if sys.stdout:  # None under pythonw
        sys.stdout.reconfigure(errors="backslashreplace")  # a clip name the console can't print must not stop the run
    main()
