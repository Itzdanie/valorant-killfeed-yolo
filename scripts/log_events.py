"""Run the detector + event logic over a folder of clips and write one CSV row per event, or filter that CSV.

    python scripts/log_events.py --clips <clip folder> --csv runs/events.csv
    python scripts/log_events.py --csv runs/events.csv --icon operator --killer-team enemy
"""

import argparse
import csv
import logging
from pathlib import Path

from kfd import DEFAULT_WEIGHTS
from kfd.classes import short_name
from kfd.events import detect_rows, track
from kfd.feed_activity import may_have_rows
from kfd.frames import feed_crops, probe

COLUMNS = ("clip", "recorded", "t", "time", "kind", "killer", "killer_team", "victim", "icon",
           "headshot", "wallbang", "multikill", "is_me", "path", "assists")


def clip_paths(items: list[Path], pattern: str) -> list[Path]:
    out = []
    for p in items:
        out += sorted(p.glob(pattern)) if p.is_dir() else [p]
    return out


def span(text: str) -> tuple[float, float]:
    start, end = text.split("-")
    return float(start), float(end)


def clip_events(model, clip: Path, step: float, conf: float, imgsz: int, stretched=()) -> list[dict]:
    info = probe(clip)
    if info is None:
        print(f"skip (ffprobe failed): {clip}")
        return []
    per_frame = [(t, detect_rows(model, rgb, conf, imgsz)[1] if may_have_rows(rgb) else [])
                 for t, rgb in feed_crops(clip, info, step, stretched)]
    rows = []
    for e in track(per_frame):
        d = e.to_dict()
        rows.append({
            "clip": info.clip_id, "recorded": info.recorded, "t": d["t"],
            "time": f"{int(d['t']) // 60}:{int(d['t']) % 60:02d}", "kind": d["kind"],
            "killer": short_name(d["killer"]), "killer_team": d["killer_team"] or "", "victim": short_name(d["victim"]),
            "icon": short_name(d["icon"]), "headshot": int(d["headshot"]), "wallbang": int(d["wallbang"]),
            "multikill": d["multikill"], "is_me": int(d["is_me"]), "path": str(clip),
            "assists": " ".join(map(short_name, d["assists"]))})
    return rows


def keep(r: dict, args) -> bool:
    for col in ("killer", "victim", "icon", "killer_team", "kind"):
        want = getattr(args, col)
        if want is not None and r[col] != want.lower():
            return False
    if args.headshot and r["headshot"] in ("0", 0):
        return False
    if args.me and r["is_me"] in ("0", 0):
        return False
    return int(r["multikill"]) >= args.min_multikill


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clips", type=Path, nargs="*", help="clip files and/or folders; omit to only filter --csv")
    ap.add_argument("--csv", type=Path, default=Path("runs/events.csv"))
    ap.add_argument("--glob", default="*.mp4")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--step", type=float, default=1.0, help="seconds between sampled frames")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--stretched", type=span, nargs="*", default=(), metavar="START-END",
                    help="seconds where the game ran at a stretched 4:3 resolution, e.g. 1106-1714 (all clips)")
    ap.add_argument("-v", "--verbose", action="store_true", help="log the rows dropped as misreads (to stderr)")
    q = ap.add_argument_group("filters (print matching events)")
    q.add_argument("--killer")
    q.add_argument("--victim")
    q.add_argument("--icon", help="e.g. operator, vandal, headhunter")
    q.add_argument("--killer-team", choices=("ally", "enemy"))
    q.add_argument("--kind", choices=("kill", "teamkill", "revive"))
    q.add_argument("--headshot", action="store_true")
    q.add_argument("--me", action="store_true", help="only my own kill rows")
    q.add_argument("--min-multikill", type=int, default=1)
    args = ap.parse_args()
    if args.verbose:
        logging.basicConfig(format="%(name)s: %(message)s")
        logging.getLogger("kfd").setLevel(logging.DEBUG)

    if args.clips:
        from ultralytics import YOLO

        model = YOLO(str(args.weights))
        clips = clip_paths(args.clips, args.glob)
        rows = []
        for i, c in enumerate(clips, 1):
            logging.getLogger("kfd").debug("clip %s", c)  # dropped-row times are relative to this clip
            ev = clip_events(model, c, args.step, args.conf, args.imgsz, args.stretched)
            print(f"[{i}/{len(clips)}] {c.name}: {len(ev)} events")
            rows += ev
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=COLUMNS)
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {len(rows)} events from {len(clips)} clips -> {args.csv.resolve()}")
    else:
        with args.csv.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

    filtering = any(getattr(args, k) for k in ("killer", "victim", "icon", "killer_team", "kind", "headshot", "me")) \
        or args.min_multikill > 1
    if args.clips and not filtering:
        return
    hits = [r for r in rows if keep(r, args)]
    print(f"{len(hits)} of {len(rows)} events match")
    for r in hits:
        flags = "".join(f" {k}" for k in ("headshot", "wallbang") if str(r[k]) == "1")
        multi = f" x{r['multikill']}" if int(r["multikill"]) > 1 else ""
        print(f"  {r['clip']} @ {r['time']}  {r['killer'] or 'environment'} ({r['killer_team'] or '?'})"
              f" > {r['icon'] or '?'} > {r['victim']}{flags}{multi}")


if __name__ == "__main__":
    main()
