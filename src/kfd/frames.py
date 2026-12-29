"""Clip indexing (ffprobe), frame sampling (ffmpeg) and the kill-feed crop geometry."""

import csv
import json
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from itertools import count
from pathlib import Path

import numpy as np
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


def require_ffmpeg() -> None:
    """Stop with a clear message if the ffmpeg tools aren't installed."""
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise SystemExit(f"{' and '.join(missing)} not found; install ffmpeg and put it on the PATH")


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
    if not (s.get("width") and s.get("height")):  # no picture could be decoded; ffmpeg would make up black frames
        return None
    num, den = (float(x) for x in s["r_frame_rate"].split("/"))
    m = re.search(r"(\d{14})", path.stem)
    rec = ""
    if m:
        try:
            rec = datetime.strptime(m.group(1), "%Y%m%d%H%M%S").isoformat()
        except ValueError:  # 14+ digits that aren't a date, e.g. a Discord ID: no recording date
            pass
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
    own_frame = re.compile(re.escape(stem) + r"_t\d+\.\d\d\.png")
    for old in list(out_dir.iterdir()):
        if own_frame.fullmatch(old.name):
            old.unlink()
    outs = []
    # The stem may contain % or glob characters, and other clips may be writing to out_dir at the same time,
    # so ffmpeg writes plain numbered files to a private folder (inside out_dir, so the move is a rename).
    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".extract_") as tmp:
        cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(clip), "-vf", f"fps=1/{step}",
               "-start_number", "0", tmp.replace("%", "%%") + "/%05d.png"]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        for p in sorted(Path(tmp).iterdir()):
            t = int(p.stem) * step
            if duration and t > duration:  # 0 = not in the file's header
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


def feed_crops(clip, info: ClipInfo, step: float = 1.0,
               stretched: Sequence[tuple[float, float]] = ()) -> Iterator[tuple[float, np.ndarray]]:
    """The same frames as extract_every + load_crop, as `(time, canonical RGB feed crop)`, with no full-size PNGs.

    `stretched`: spans to read as in load_crop.
    """
    x0, y0, x1, y1 = feed_box(info.width, info.height)
    # squeezing the picture to 3/4 width afterwards needs a 4/3 wider piece of it
    wide_x0 = max(0, round(info.width - CROP_W * info.height * 4 / 3)) if stretched else x0
    w, h = x1 - wide_x0, y1 - y0
    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(clip), "-an",
           "-vf", f"fps=1/{step},format=rgb24,crop={w}:{h}:{wide_x0}:{y0}:exact=1", "-f", "rawvideo", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        for n in count():
            raw, t = proc.stdout.read(w * h * 3), n * step
            if len(raw) < w * h * 3:
                break
            if info.duration and t > info.duration:  # 0 = not in the file's header
                return
            img = Image.frombuffer("RGB", (w, h), raw)
            if not any(a <= t <= b for a, b in stretched):
                img = img.crop((x0 - wide_x0, 0, w, h))
            yield t, np.asarray(img.resize((CANON_W, CANON_H), Image.BILINEAR))
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)
    finally:
        proc.kill()
        proc.wait()


def canon_row_slots() -> list[tuple[float, float]]:
    tops = [(ROW_TOP + k * ROW_PITCH - CROP_Y0) * CANON_SCALE for k in range(MAX_ROWS)]
    return [(t, t + ROW_H * CANON_SCALE) for t in tops]


def canon_row_right() -> float:
    return CANON_W - ROW_RIGHT * CANON_SCALE
