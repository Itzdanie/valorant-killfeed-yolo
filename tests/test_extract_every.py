"""Frame extraction names files after the clip, whatever characters the clip name contains."""

import os
import subprocess
from concurrent.futures import ThreadPoolExecutor

import pytest

from kfd.frames import extract_every

NAMES = ["t0000.00.png", "t0001.00.png", "t0002.00.png", "t0003.00.png"]
WINDOWS = os.name == "nt"  # * and ? can't be in file names there; [ ] can, and is special to glob too
STEMS = ["win [ace]", "100%_win", "50%d"] + ([] if WINDOWS else ["a*b", "what?"])


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    path = tmp_path_factory.mktemp("clip") / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=160x90:r=10:d=4",
                    "-pix_fmt", "yuv420p", str(path)], check=True)
    return path


@pytest.fixture(scope="module")
def plain(clip, tmp_path_factory):
    frames = extract_every(clip, 1.0, 4.0, tmp_path_factory.mktemp("plain"), "plain")
    assert [f.name for f in frames] == [f"plain_{n}" for n in NAMES]
    return [f.read_bytes() for f in frames]


@pytest.mark.parametrize("stem", STEMS)
def test_special_characters_in_stem(clip, plain, tmp_path, stem):
    stale = tmp_path / f"{stem}_t0099.00.png"
    stale.write_bytes(b"old")
    for _ in range(2):  # the second run replaces the first one's frames
        frames = extract_every(clip, 1.0, 4.0, tmp_path, stem)
        assert [f.name for f in frames] == [f"{stem}_{n}" for n in NAMES]
        assert [f.read_bytes() for f in frames] == plain
        assert sorted(tmp_path.iterdir()) == frames  # no stale frames, no temp files


def test_percent_in_output_folder(clip, plain, tmp_path):
    frames = extract_every(clip, 1.0, 4.0, tmp_path / "100%_wins", "f")
    assert [f.read_bytes() for f in frames] == plain


@pytest.mark.parametrize("stem", ["a[x]b"] + ([] if WINDOWS else ["a*b"]))  # as a glob, both match axb
def test_cleanup_leaves_other_clips_alone(clip, tmp_path, stem):
    others = [tmp_path / n for n in ("axb_t0000.00.png", f"{stem}_t2_t0000.00.png", f"{stem}_team_t0000.00.png")]
    for p in others:
        p.write_bytes(b"other clip")
    extract_every(clip, 1.0, 4.0, tmp_path, stem)
    assert [p.read_bytes() for p in others] == [b"other clip"] * 3


def test_frames_past_the_duration_are_dropped(clip, tmp_path):
    frames = extract_every(clip, 1.0, 1.5, tmp_path, "f")
    assert [f.name for f in frames] == ["f_t0000.00.png", "f_t0001.00.png"]
    assert sorted(tmp_path.iterdir()) == frames


def test_parallel_clips_in_one_folder(clip, plain, tmp_path):
    with ThreadPoolExecutor(len(STEMS)) as ex:
        results = list(ex.map(lambda s: extract_every(clip, 1.0, 4.0, tmp_path, s), STEMS))
    for frames in results:
        assert [f.read_bytes() for f in frames] == plain
    assert sorted(tmp_path.iterdir()) == sorted(f for frames in results for f in frames)


def test_temp_files_removed_when_ffmpeg_fails(clip, tmp_path, monkeypatch):
    real_run = subprocess.run

    def fail_after_writing(cmd, **kw):
        real_run(cmd, **kw)
        raise subprocess.CalledProcessError(1, cmd)

    monkeypatch.setattr(subprocess, "run", fail_after_writing)
    with pytest.raises(subprocess.CalledProcessError):
        extract_every(clip, 1.0, 4.0, tmp_path, "f")
    assert list(tmp_path.iterdir()) == []
