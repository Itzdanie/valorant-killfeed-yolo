"""Cut white icon glyphs out of labelled real crops, for use as extra renderer art (train split only).

    python scripts/cut_icons.py --data data/real_v1 data/rare_v1 --splits train
"""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from kfd.classes import CLASS_NAMES, read_yolo_labels

DEFAULT_PREFIXES = ("ability_", "special_", "weapon_")


def cutout(crop: Image.Image, scale: int = 4) -> Image.Image | None:
    a = np.asarray(crop.convert("RGB")).astype(np.float32)
    m = a.min(axis=2)
    border = np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]])
    lo = float(np.median(border))
    hi = float(np.percentile(m, 99))
    if hi - lo < 40:  # no real glyph here (faded row or a bad box)
        return None
    alpha = np.clip((m - lo) / (hi - lo), 0, 1)
    alpha[alpha < 0.15] = 0
    # skip it if the glyph runs into the edge, that's usually HUD overlapping it
    ring = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    if (ring > 0.5).mean() > 0.12:
        return None
    rgba = np.zeros((*m.shape, 4), np.uint8)
    rgba[..., :3] = 255
    rgba[..., 3] = (alpha * 255).astype(np.uint8)
    im = Image.fromarray(rgba, "RGBA")
    bbox = im.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()
    if bbox is None:
        return None
    im = im.crop(bbox)
    return im.resize((im.width * scale, im.height * scale), Image.LANCZOS)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, nargs="+", default=[Path("data/real_v1")])
    ap.add_argument("--splits", nargs="+", default=["train"], choices=["train", "val"],
                    help="splits to cut from; test is never allowed, val needs --allow-val (default: train)")
    ap.add_argument("--allow-val", action="store_true",
                    help="permit --splits val; its icons then leak into training, so val scores can't be trusted")
    ap.add_argument("--prefixes", nargs="+", default=list(DEFAULT_PREFIXES))
    ap.add_argument("--exclude", nargs="*", default=["special_revive"],
                    help="classes not to cut (revive rows already use a matching icon)")
    ap.add_argument("--max-per-class", type=int, default=40)
    ap.add_argument("--margin", type=int, default=3)
    ap.add_argument("--out", type=Path, default=Path("data/icons_real"))
    args = ap.parse_args()
    if "val" in args.splits and not args.allow_val:
        ap.error("val icons would leak into the synthetic training data; pass --allow-val to cut them anyway")

    for old in args.out.glob("*/*.png"):
        old.unlink()
    counts: dict[str, int] = {}
    for root in args.data:
        for split in args.splits:
            for lab in sorted((root / "labels" / split).glob("*.txt")):
                img_path = next((root / "images" / split / (lab.stem + e) for e in (".png", ".jpg")
                                 if (root / "images" / split / (lab.stem + e)).exists()), None)
                if img_path is None:
                    continue
                im = None
                for k, (c, cx, cy, w, h) in enumerate(read_yolo_labels(lab)):
                    name = CLASS_NAMES[c]
                    if not name.startswith(tuple(args.prefixes)) or name in args.exclude:
                        continue
                    if counts.get(name, 0) >= args.max_per_class:
                        continue
                    im = im or Image.open(img_path).convert("RGB")
                    W, H = im.size
                    cx, cy, w, h = cx * W, cy * H, w * W, h * H
                    m = args.margin
                    crop = im.crop((round(cx - w / 2) - m, round(cy - h / 2) - m, round(cx + w / 2) + m, round(cy + h / 2) + m))
                    g = cutout(crop)
                    if g is None:
                        continue
                    (args.out / name).mkdir(parents=True, exist_ok=True)
                    g.save(args.out / name / f"{lab.stem}_{k}.png")
                    counts[name] = counts.get(name, 0) + 1

    rows = sorted(counts)
    for name in rows:
        print(f"  {name:28s} {counts[name]:3d}")
    print(f"wrote {sum(counts.values())} cutouts for {len(rows)} classes under {args.out.resolve()}")


if __name__ == "__main__":
    main()
