"""Clips that are cut off, damaged, empty or very short, and a computer without ffmpeg. Every clip is made on the fly."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from kfd.frames import extract_every, feed_crops, probe


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


log_events = script("log_events")


def ffmpeg(*args) -> bytes:
    return subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, stdout=subprocess.PIPE).stdout


@pytest.fixture(scope="module")
def good(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("clips") / "good.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=6", "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", path)
    return path


def damaged(good: Path, out: Path, keep: float) -> Path:
    """The clip with everything after the first `keep` of its picture data zeroed; its header is still fine."""
    data = good.read_bytes()
    start = data.find(b"mdat") + 4
    cut = start + int((len(data) - start) * keep)
    out.write_bytes(data[:cut] + bytes(len(data) - cut))
    return out


@pytest.fixture
def scan(tmp_path, monkeypatch):
    """Run log_events.py on some clips, with a detector that finds nothing. Returns the CSV path."""
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda weights: None))
    monkeypatch.setattr(log_events, "detect_rows", lambda *a: ([], []))
    out = tmp_path / "events.csv"

    def run(*clips):
        monkeypatch.setattr(sys, "argv", ["log_events.py", "--csv", str(out), "--clips", *map(str, clips)])
        log_events.main()
        return out
    run.csv = out
    return run


def test_clip_without_a_duration_is_read_to_the_end(good, tmp_path):
    """A recording that was never closed properly has no duration in its header."""
    clip = tmp_path / "unclosed.mkv"
    clip.write_bytes(ffmpeg("-i", good, "-c", "copy", "-f", "matroska", "pipe:1"))
    info = probe(clip)
    assert info.duration == 0
    assert [t for t, _ in feed_crops(clip, info)] == [0, 1, 2, 3, 4, 5]
    assert len(extract_every(clip, 1.0, info.duration, tmp_path, "f")) == 6


def test_clip_without_a_picture_size_is_unreadable(good, tmp_path):
    """The one keyframe is cut off, so ffprobe reports 0x0; ffmpeg would invent black frames for it."""
    ts, clip = tmp_path / "whole.ts", tmp_path / "tail.ts"
    ffmpeg("-i", good, "-c:v", "libx264", "-g", "300", "-sc_threshold", "0", ts)
    data = ts.read_bytes()
    clip.write_bytes(data[len(data) // 2 // 188 * 188:])
    assert probe(clip) is None
