"""File-handling problems: odd clip names, lost frames, reversed --stretched spans, unreadable clips."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from kfd.frames import probe


def script(name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def ffmpeg(*args) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", *map(str, args)], check=True, stdout=subprocess.PIPE)


@pytest.fixture(scope="module")
def good(tmp_path_factory) -> Path:
    path = tmp_path_factory.mktemp("clips") / "20261201120000_ok.mp4"
    ffmpeg("-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=4", "-c:v", "libx264", "-g", "30", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", path)
    return path


# 1. file names with 14+ digits that aren't a date

@pytest.mark.parametrize("stem", ["1234567890123456789", "clip_20261301120000", "99999999999999"])
def test_digits_that_are_not_a_date_mean_no_recording_date(good, tmp_path, stem):
    clip = tmp_path / f"{stem}.mp4"
    clip.write_bytes(good.read_bytes())
    info = probe(clip)
    assert info is not None and info.recorded == ""


def test_a_real_date_in_the_name_is_still_read(good):
    assert probe(good).recorded == "2026-12-01T12:00:00"
