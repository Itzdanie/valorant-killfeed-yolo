"""Clip indexing (ffprobe), frame sampling (ffmpeg) and the kill-feed crop geometry."""

import csv
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from pathlib import Path

from PIL import Image


@dataclass
class ClipInfo:
    clip_id: str
    path: str
    width: int
    height: int
    duration: float
    fps: float
    recorded: str  # ISO datetime from the file name


def probe(path: Path) -> ClipInfo | None:
    cmd = ["ffprobe", "-v", "error", "-select_streams", "v:0",
           "-show_entries", "format=duration:stream=width,height,r_frame_rate", "-of", "json", str(path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        return None
    j = json.loads(res.stdout)
    if not j.get("streams"):
        return None
    s = j["streams"][0]
    num, den = (float(x) for x in s["r_frame_rate"].split("/"))
    m = re.search(r"(\d{14})", path.stem)
    rec = datetime.strptime(m.group(1), "%Y%m%d%H%M%S").isoformat() if m else ""
    return ClipInfo(path.stem, str(path), int(s["width"]), int(s["height"]),
                    float(j["format"].get("duration", 0.0)), round(num / den if den else 0.0, 3), rec)


def index_clips(clip_dir: Path) -> list[ClipInfo]:
    with ThreadPoolExecutor(8) as ex:
        infos = [i for i in ex.map(probe, sorted(clip_dir.glob("*.mp4"))) if i is not None]
    return sorted(infos, key=lambda c: (c.recorded, c.clip_id))


def write_index(infos: list[ClipInfo], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[x.name for x in fields(ClipInfo)])
        w.writeheader()
        w.writerows(asdict(c) for c in infos)


def read_manifest(frames_dir: Path) -> list[dict]:
    """Rows of <frames_dir>/manifest.csv (pool, clip_id, session, t, path) as written by extract_frames.py."""
    with (frames_dir / "manifest.csv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_index(path: Path) -> list[ClipInfo]:
    with path.open(encoding="utf-8") as f:
        return [ClipInfo(r["clip_id"], r["path"], int(r["width"]), int(r["height"]),
                         float(r["duration"]), float(r["fps"]), r["recorded"]) for r in csv.DictReader(f)]


def group_sessions(clips: list[ClipInfo], gap_min: float) -> list[list[ClipInfo]]:
    """Split time-sorted clips into play sessions wherever two recordings are > gap_min minutes apart."""
    groups, cur, last = [], [], None
    for c in clips:
        t = datetime.fromisoformat(c.recorded)
        if last is not None and (t - last).total_seconds() / 60 > gap_min:
            groups.append(cur)
            cur = []
        cur.append(c)
        last = t
    if cur:
        groups.append(cur)
    return groups


def extract_every(clip, step: float, duration: float, out_dir: Path, stem: str) -> list[Path]:
    """One frame every `step` seconds in a single ffmpeg pass, named <stem>_t<sec>.png."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{stem}_t*.png"):
        old.unlink()
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf", f"fps=1/{step}",
           "-start_number", "0", str(out_dir / f"{stem}_tmp_%05d.png")]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    outs = []
    for p in sorted(out_dir.glob(f"{stem}_tmp_*.png")):
        t = int(p.stem.rsplit("_", 1)[1]) * step
        if t > duration:
            p.unlink()
            continue
        dst = out_dir / f"{stem}_t{t:07.2f}.png"
        p.replace(dst)
        outs.append(dst)
    return outs


# Measured by hand on my 720p clips, stored as fractions of frame height H since the HUD scales with H.
ROW_H = 22 / 720
ROW_PITCH = 26 / 720
ROW_TOP = 64 / 720
ROW_RIGHT = 13 / 720  # gap between the row's right edge and the frame's
MAX_ROWS = 7

# Crop: x in [W - 0.80H, W], y in [0.06H, 0.40H], resized to 1024x435 (a row is ~39 px).
CROP_W, CROP_Y0, CROP_Y1 = 0.80, 0.06, 0.40
CANON_W = 1024
CANON_H = round(CANON_W * (CROP_Y1 - CROP_Y0) / CROP_W)
CANON_SCALE = CANON_W / CROP_W


def feed_box(width: int, height: int) -> tuple[int, int, int, int]:
    return max(0, round(width - CROP_W * height)), round(CROP_Y0 * height), width, round(CROP_Y1 * height)


def crop_feed(img: Image.Image) -> Image.Image:
    return img.crop(feed_box(*img.size)).resize((CANON_W, CANON_H), Image.BILINEAR)


def load_crop(path, stretched: bool = False) -> Image.Image:
    """Open a full gameplay frame and return its canonical RGB feed crop.

    `stretched`: the game ran at a 4:3 resolution stretched over a 16:9 screen, so squeeze the picture back first.
    """
    img = Image.open(path).convert("RGB")
    if stretched:
        img = img.resize((round(img.width * 3 / 4), img.height), Image.BILINEAR)
    return crop_feed(img)


def canon_row_slots() -> list[tuple[float, float]]:
    tops = [(ROW_TOP + k * ROW_PITCH - CROP_Y0) * CANON_SCALE for k in range(MAX_ROWS)]
    return [(t, t + ROW_H * CANON_SCALE) for t in tops]


def canon_row_right() -> float:
    return CANON_W - ROW_RIGHT * CANON_SCALE
