"""One gameplay frame in: annotated kill feed + JSON row list out.

    python demo.py --image frame.png --out demo.png
"""

import argparse
import colorsys
import json
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from kfd import DEFAULT_WEIGHTS
from kfd.classes import short_name
from kfd.events import Det, detect_rows
from kfd.frames import CANON_H, CANON_W, crop_feed


def font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def class_color(name: str) -> tuple[int, int, int]:
    r, g, b = colorsys.hsv_to_rgb((zlib.crc32(name.encode()) % 360) / 360, 0.9, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def short(name: str | None) -> str:
    return short_name(name, none="-")


def row_text(r) -> str:
    if r.kind == "revive":
        s = f"{short(r.killer)} revived {short(r.victim)}"
    else:
        s = f"{short(r.killer) if r.killer else 'environment'} > {short(r.icon)} > {short(r.victim)}"
        flags = [f for f, on in (("headshot", r.headshot), ("wallbang", r.wallbang)) if on]
        if flags:
            s += " (" + ", ".join(flags) + ")"
        if r.kind == "teamkill":
            s += " [team kill]"
    if r.numeral:
        s += f" [streak {r.numeral}]"
    if r.is_me:
        s += " [me]"
    return s


def annotate(crop: Image.Image, dets: list[Det], zoom: int = 2, margin: int = 24) -> Image.Image:
    if not dets:
        return crop.copy()
    x0 = max(0, int(min(d.x0 for d in dets)) - margin)
    y0 = max(0, int(min(d.y0 for d in dets)) - margin)
    x1 = min(crop.width, int(max(d.x1 for d in dets)) + margin // 2)
    y1 = min(crop.height, int(max(d.y1 for d in dets)) + margin // 2)
    im = crop.crop((x0, y0, x1, y1)).resize(((x1 - x0) * zoom, (y1 - y0) * zoom), Image.LANCZOS)
    draw = ImageDraw.Draw(im)
    f = font(15)
    for d in dets:
        col = class_color(d.cls)
        bx = [(d.x0 - x0) * zoom, (d.y0 - y0) * zoom, (d.x1 - x0) * zoom, (d.y1 - y0) * zoom]
        draw.rectangle([bx[0] - 1, bx[1] - 1, bx[2], bx[3]], outline=col, width=2)
        tag = f"{short(d.cls)} {d.conf:.2f}"
        tw = draw.textlength(tag, font=f)
        ty = max(0, bx[1] - 19)
        draw.rectangle([bx[0] - 1, ty, bx[0] + tw + 6, ty + 18], fill=col)
        draw.text((bx[0] + 2, ty + 1), tag, fill=(0, 0, 0), font=f)
    return im


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--image", type=Path, required=True, help="full gameplay frame (any resolution)")
    ap.add_argument("--out", type=Path, default=Path("demo.png"))
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--per-class-nms", action="store_true", help="default is class-agnostic NMS")
    ap.add_argument("--crop-done", action="store_true", help="--image is already a canonical feed crop")
    args = ap.parse_args()

    from ultralytics import YOLO

    img = Image.open(args.image).convert("RGB")
    crop = img if args.crop_done else crop_feed(img)
    if crop.size != (CANON_W, CANON_H):
        raise SystemExit(f"feed crop is {crop.size}, expected {(CANON_W, CANON_H)}")
    model = YOLO(str(args.weights))
    dets, rows = detect_rows(model, np.asarray(crop), args.conf, args.imgsz, agnostic=not args.per_class_nms)

    vis = annotate(crop, [d for d in dets if d.cls != "me_row"])
    lines = [f"{i + 1}. {row_text(r)}" for i, r in enumerate(rows)] or ["no kill-feed rows"]
    panel = Image.new("RGB", (vis.width, 26 * len(lines) + 16), (24, 24, 24))
    d = ImageDraw.Draw(panel)
    for i, t in enumerate(lines):
        d.text((10, 8 + 26 * i), t, fill=(235, 235, 235), font=font(18))
    out = Image.new("RGB", (vis.width, vis.height + panel.height))
    out.paste(vis, (0, 0))
    out.paste(panel, (0, vis.height))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.save(args.out)

    events = [{"row": i + 1, "kind": r.kind, "killer": r.killer, "weapon": r.icon, "victim": r.victim,
               "headshot": r.headshot, "wallbang": r.wallbang, "streak": r.numeral, "me": r.is_me,
               "killer_team": r.killer_team, "confidence": round(r.conf, 3)} for i, r in enumerate(rows)]
    print(json.dumps(events, indent=1))
    print(f"wrote {args.out.resolve()} ({len(dets)} detections, {len(rows)} rows)")


if __name__ == "__main__":
    main()
