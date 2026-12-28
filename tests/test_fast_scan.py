"""Reading only the feed corner of a clip, skipping frames without team colours, and ignoring rows that can't be rows."""

import importlib.util
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from kfd.events import Det, parse_frame
from kfd.feed_activity import may_have_rows
from kfd.frames import CANON_H, CANON_W, canon_row_right, canon_row_slots, extract_every, feed_crops, load_crop, probe
from kfd.render import RowSpec, render_row

spec = importlib.util.spec_from_file_location("log_events", Path(__file__).parents[1] / "scripts" / "log_events.py")
log_events = importlib.util.module_from_spec(spec)
spec.loader.exec_module(log_events)


def make_clip(path: Path, seconds: int = 6, size: str = "1280x720") -> Path:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", f"testsrc2=s={size}:r=30:d={seconds}",
                    "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


def with_row(slot: int = 0, background: int = 90) -> np.ndarray:
    """A plain grey feed crop with one rendered kill row in the given slot."""
    crop = Image.new("RGB", (CANON_W, CANON_H), (background,) * 3)
    top, bottom = canon_row_slots()[slot]
    row = render_row(RowSpec("agents/Jett.png", "agents/Sage.png", "weapons/Vandal.png")).image.convert("RGB")
    row = row.resize((round(row.width * (bottom - top) / row.height), round(bottom - top)))
    crop.paste(row, (round(canon_row_right()) - row.width, round(top)))
    return np.asarray(crop)


@pytest.mark.parametrize("stretched", [[], [(2.0, 3.0)]])
def test_same_frames_and_crops_as_full_size_pngs(tmp_path, stretched):
    clip = make_clip(tmp_path / "clip.mp4")
    info = probe(clip)
    want = extract_every(clip, 1.0, info.duration, tmp_path, "f")
    got = list(feed_crops(clip, info, 1.0, stretched))
    assert [t for t, _ in got] == [float(f.stem.rsplit("_t", 1)[1]) for f in want]
    for (t, rgb), f in zip(got, want):
        squeeze = any(a <= t <= b for a, b in stretched)
        diff = np.abs(rgb.astype(int) - np.asarray(load_crop(f, stretched=squeeze)))
        assert diff.mean() < 3 if squeeze else diff.max() <= 1


def test_unreadable_clip_raises(tmp_path):
    clip = make_clip(tmp_path / "clip.mp4")
    info = probe(clip)
    clip.write_bytes(b"not a video")
    with pytest.raises(subprocess.CalledProcessError):
        list(feed_crops(clip, info))


def test_colour_check():
    assert may_have_rows(with_row(0)) and may_have_rows(with_row(3))
    assert not may_have_rows(np.full((CANON_H, CANON_W, 3), 90, np.uint8))
    assert may_have_rows((with_row(0) * 0.06).astype(np.uint8))  # faded to black: colours can't be judged


def test_rows_below_the_last_slot_are_not_kills():
    """2024-02-04 match at 25:18: the Tab scoreboard and a teammate card passed for a teamkill."""
    fake = [Det("weapon_vandal", .33, 308, 332, 398, 361), Det("agent_jett", .32, 0, 368, 46, 413),
            Det("agent_reyna", .30, 629, 369, 694, 411), Det("me_row", .27, 88, 326, 731, 368)]
    assert parse_frame(fake) == []
    top, bottom = canon_row_slots()[-1]
    real = [Det("agent_jett", .9, 100, top, 170, bottom), Det("weapon_vandal", .9, 300, top + 8, 380, bottom - 8),
            Det("agent_reyna", .9, 600, top, 670, bottom)]
    assert len(parse_frame(real)) == 1


def test_detector_only_runs_where_there_may_be_rows(tmp_path, monkeypatch):
    crops = [(0.0, np.full((CANON_H, CANON_W, 3), 90, np.uint8)), (1.0, with_row(0))]
    seen = []
    monkeypatch.setattr(log_events, "feed_crops", lambda *a, **k: iter(crops))
    monkeypatch.setattr(log_events, "detect_rows", lambda model, rgb, *a: (seen.append(rgb), ([], []))[1])
    log_events.clip_events(None, make_clip(tmp_path / "clip.mp4", seconds=2), 1.0, 0.25, 1024)
    assert len(seen) == 1 and seen[0] is crops[1][1]


def test_clip_events_include_a_row_whose_victim_is_never_read(tmp_path, monkeypatch):
    top, bottom = canon_row_slots()[0]
    boxes = SimpleNamespace(xyxy=np.array([[100, top, 170, bottom], [300, top + 8, 380, bottom - 8]]),
                            cls=np.array([0, 1]), conf=np.array([.9, .9]))
    model = SimpleNamespace(names=["agent_jett", "weapon_vandal"],
                            predict=lambda *a, **k: [SimpleNamespace(boxes=boxes)])
    crops = [(float(t), with_row(0)) for t in range(3)]
    monkeypatch.setattr(log_events, "feed_crops", lambda *a, **k: iter(crops))
    (row,) = log_events.clip_events(model, make_clip(tmp_path / "clip.mp4", seconds=2), 1.0, 0.25, 1024)
    assert (row["killer"], row["icon"], row["victim"]) == ("jett", "vandal", "unknown")
