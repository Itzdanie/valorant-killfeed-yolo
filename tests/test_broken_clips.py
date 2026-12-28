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


def test_damaged_clip_does_not_stop_the_others(good, tmp_path, scan, capsys):
    bad = damaged(good, tmp_path / "bad.mp4", 0)
    assert scan(bad, good).exists()
    out = capsys.readouterr().out
    assert f"skip (ffmpeg could not read it): {bad}" in out
    assert "from 1 clips" in out and "skipped 1" in out


@pytest.mark.parametrize("ffmpeg_fails", [False, True])
def test_clip_damaged_halfway_keeps_what_was_read_and_says_so(good, tmp_path, monkeypatch, capsys, ffmpeg_fails):
    def crops(*a):
        yield from ((float(t), np.zeros((435, 1024, 3), np.uint8)) for t in range(3))
        if ffmpeg_fails:
            raise subprocess.CalledProcessError(69, "ffmpeg")
    seen = []
    monkeypatch.setattr(log_events, "feed_crops", crops)
    monkeypatch.setattr(log_events, "detect_rows", lambda *a: (seen.append(1), ([], []))[1])
    assert log_events.clip_events(None, good, 1.0, .25, 1024) == []
    assert len(seen) == 3
    assert "warning: only read the first 2 of 6 s" in capsys.readouterr().out


def test_cut_off_clip_warns_and_whole_clip_does_not(good, tmp_path, scan, capsys):
    scan(good)
    assert "warning" not in capsys.readouterr().out
    scan(damaged(good, tmp_path / "cut.mp4", 0.6))
    assert "warning: only read the first" in capsys.readouterr().out


def test_too_short_clip_is_reported(tmp_path, monkeypatch, scan, capsys):
    clip = tmp_path / "short.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=0.3", "-c:v", "libx264", clip)
    if list(feed_crops(clip, probe(clip))):  # newer ffmpeg versions give even this clip one frame
        monkeypatch.setattr(log_events, "feed_crops", lambda *a: iter(()))
    scan(clip)
    assert f"skip (no frames; too short for --step 1): {clip}" in capsys.readouterr().out


def test_a_batch_with_no_readable_clip_is_not_a_failure(tmp_path, scan, capsys):
    """Programs that scan in batches stop on a non-zero exit, and would never get to the next batch."""
    clips = [tmp_path / "empty.mp4", tmp_path / "text.mp4"]
    clips[0].write_bytes(b"")
    clips[1].write_bytes(b"not a video")
    assert scan(*clips).read_text().splitlines() == [",".join(log_events.COLUMNS)]
    out = capsys.readouterr().out
    for clip in clips:
        assert f"skip (ffprobe failed): {clip}" in out
    assert "from 0 clips" in out and "skipped 2" in out


@pytest.mark.parametrize("content", [None, b"", b"not a video"])
def test_old_results_survive_when_nothing_could_be_read(tmp_path, scan, content):
    clip = tmp_path / "clip.mp4"
    if content is not None:
        clip.write_bytes(content)
    scan.csv.write_text("old results")
    with pytest.raises(SystemExit, match="no clip could be read"):
        scan(clip)
    assert scan.csv.read_text() == "old results"


def test_missing_ffmpeg_is_named(tmp_path, monkeypatch, scan):
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(SystemExit, match="ffmpeg and ffprobe not found"):
        scan(tmp_path / "clip.mp4")


def test_missing_ffmpeg_does_not_delete_extracted_frames(tmp_path, monkeypatch):
    pools, frames = tmp_path / "pools.json", tmp_path / "frames"
    pools.write_text('{"pools": {"bg": []}}')
    frames.mkdir()
    (frames / "old.png").write_bytes(b"")
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["extract_frames.py", "--pools", str(pools), "--out", str(frames)])
    with pytest.raises(SystemExit, match="not found"):
        script("extract_frames").main()
    assert (frames / "old.png").exists()
