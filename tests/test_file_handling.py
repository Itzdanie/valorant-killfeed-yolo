"""File-handling problems: odd clip names, lost frames, reversed --stretched spans, unreadable clips."""

import importlib.util
import io
import json
import runpy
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


def run_on_cp1252_console(monkeypatch, name, *args) -> str:
    """Run a script as its own program, on a console that can't print every character; return what it printed."""
    out = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "argv", [f"{name}.py", *map(str, args)])
    runpy.run_path(str(Path(__file__).parents[1] / "scripts" / f"{name}.py"), run_name="__main__")
    out.flush()
    return out.buffer.getvalue().decode("cp1252")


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


# 2. extract_frames.py must keep the old frames unless the new ones were made

def pools_file(tmp_path, clips):
    pools = tmp_path / "pools.json"
    pools.write_text(json.dumps({"pools": {"bg": [
        {"path": str(c), "duration": 4.0, "clip_id": c.stem, "session": "s1"} for c in clips]}}), encoding="utf-8")
    return pools


def old_frames(tmp_path):
    frames = tmp_path / "frames"
    (frames / "bg").mkdir(parents=True)
    (frames / "bg" / "old_t0000.00.png").write_bytes(b"old")
    (frames / "manifest.csv").write_text("old manifest", encoding="utf-8")
    return frames


def run_extract(monkeypatch, pools, frames):
    monkeypatch.setattr(sys, "argv", ["extract_frames.py", "--pools", str(pools), "--out", str(frames)])
    script("extract_frames").main()


def test_damaged_clip_keeps_the_old_frames(good, tmp_path, monkeypatch):
    bad = tmp_path / "20261202120000_bad.mp4"
    bad.write_bytes(b"not a video")
    frames = old_frames(tmp_path)
    with pytest.raises(subprocess.CalledProcessError):
        run_extract(monkeypatch, pools_file(tmp_path, [good, bad]), frames)
    assert (frames / "bg" / "old_t0000.00.png").read_bytes() == b"old"
    assert (frames / "manifest.csv").read_text(encoding="utf-8") == "old manifest"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["20261202120000_bad.mp4", "frames", "pools.json"]


def test_successful_extraction_replaces_the_old_frames(good, tmp_path, monkeypatch):
    frames = old_frames(tmp_path)
    run_extract(monkeypatch, pools_file(tmp_path, [good]), frames)
    assert not (frames / "bg" / "old_t0000.00.png").exists()
    names = sorted(p.name for p in (frames / "bg").iterdir())
    assert names == [f"{good.stem}_t000{t}.00.png" for t in (0, 2)]
    assert (frames / "manifest.csv").read_text(encoding="utf-8").startswith("pool,clip_id,session,t,path")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frames", "pools.json"]


def test_old_frames_in_use_stay_and_nothing_is_left_behind(good, tmp_path, monkeypatch):
    frames = old_frames(tmp_path)
    with (frames / "manifest.csv").open(encoding="utf-8") as in_use:
        if sys.platform != "win32":  # only Windows refuses to rename a folder with an open file in it
            def refuse(self, target):
                raise PermissionError(13, "Permission denied", str(self))
            monkeypatch.setattr(Path, "rename", refuse)
        with pytest.raises(SystemExit, match="old frames are unchanged.*[Cc]lose"):
            run_extract(monkeypatch, pools_file(tmp_path, [good]), frames)
        assert in_use.read() == "old manifest"
    assert [p.name for p in (frames / "bg").iterdir()] == ["old_t0000.00.png"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frames", "pools.json"]


def access(folder):
    if sys.platform != "win32":
        return folder.stat().st_mode
    out = subprocess.run(["icacls", folder.name], cwd=folder.parent, capture_output=True, text=True, check=True).stdout
    return out.replace(folder.name, "", 1).split()


def test_frames_folder_has_the_same_access_as_any_new_folder(good, tmp_path, monkeypatch):
    run_extract(monkeypatch, pools_file(tmp_path, [good]), tmp_path / "frames")
    (tmp_path / "plain").mkdir()
    assert access(tmp_path / "frames") == access(tmp_path / "plain")


def test_linked_out_folder_stays_a_link(good, tmp_path, monkeypatch):
    frames, link = old_frames(tmp_path), tmp_path / "link"
    if sys.platform == "win32":  # a symlink needs admin rights there, a junction doesn't
        import _winapi
        _winapi.CreateJunction(str(frames), str(link))
    else:
        link.symlink_to(frames, target_is_directory=True)
    run_extract(monkeypatch, pools_file(tmp_path, [good]), link)
    assert link.resolve() == frames.resolve()
    assert sorted(p.name for p in (frames / "bg").iterdir()) == [f"{good.stem}_t000{t}.00.png" for t in (0, 2)]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frames", "link", "pools.json"]


def test_old_frames_come_back_when_the_new_ones_cannot_be_moved_in(good, tmp_path, monkeypatch):
    frames, rename = old_frames(tmp_path), Path.rename

    def fail_for_new(self, target):
        if ".new-" in self.name:
            raise PermissionError(13, "Permission denied", str(self))
        return rename(self, target)
    monkeypatch.setattr(Path, "rename", fail_for_new)
    with pytest.raises(PermissionError):
        run_extract(monkeypatch, pools_file(tmp_path, [good]), frames)
    assert (frames / "manifest.csv").read_text(encoding="utf-8") == "old manifest"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["frames", "pools.json"]


def test_out_that_is_a_file_is_refused_and_left_alone(good, tmp_path, monkeypatch):
    notes = tmp_path / "notes.txt"
    notes.write_text("keep me", encoding="utf-8")
    with pytest.raises(SystemExit, match="not a folder"):
        run_extract(monkeypatch, pools_file(tmp_path, [good]), notes)
    assert notes.read_text(encoding="utf-8") == "keep me"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["notes.txt", "pools.json"]


# 3. reversed --stretched span

def test_reversed_stretched_span_is_an_error():
    import argparse
    log_events = script("log_events")
    with pytest.raises(argparse.ArgumentTypeError, match="1714-1106.*end is before the start"):
        log_events.span("1714-1106")
    assert log_events.span("1106-1714") == (1106.0, 1714.0)
    assert log_events.span("5-5") == (5.0, 5.0)


def test_reversed_stretched_span_stops_the_command_line(monkeypatch, capsys):
    log_events = script("log_events")
    monkeypatch.setattr(sys, "argv", ["log_events.py", "--stretched", "1714-1106", "--clips", "none.mp4"])
    with pytest.raises(SystemExit) as e:
        log_events.main()
    assert e.value.code == 2
    assert "end is before the start" in capsys.readouterr().err


# 4. index_clips.py must name the clips it can't read

def test_index_clips_names_the_clips_it_could_not_read(good, tmp_path, monkeypatch, capsys):
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / good.name).write_bytes(good.read_bytes())
    bad = clips / "20261202120000_bad.mp4"
    bad.write_bytes(b"not a video")
    out = tmp_path / "index.csv"
    monkeypatch.setattr(sys, "argv", ["index_clips.py", "--clips", str(clips), "--out", str(out)])
    script("index_clips").main()
    printed = capsys.readouterr().out
    assert f"skip (could not read): {bad}" in printed
    assert f"skip (could not read): {clips / good.name}" not in printed
    assert "indexed 1 clips" in printed
    assert bad.stem not in out.read_text(encoding="utf-8")


def test_index_is_written_when_a_skipped_name_cannot_be_printed(good, tmp_path, monkeypatch):
    clips = tmp_path / "clips"
    clips.mkdir()
    (clips / good.name).write_bytes(good.read_bytes())
    (clips / "\u52dd\u5229.mp4").write_bytes(b"not a video")
    out = tmp_path / "index.csv"
    printed = run_on_cp1252_console(monkeypatch, "index_clips", "--clips", clips, "--out", out)
    assert "\\u52dd\\u5229.mp4" in printed and "indexed 1 clips" in printed
    assert good.stem in out.read_text(encoding="utf-8")


def test_log_events_filter_prints_every_match_when_a_name_cannot_be_printed(tmp_path, monkeypatch):
    events = tmp_path / "events.csv"
    events.write_text("clip,time,killer,killer_team,victim,icon,headshot,wallbang,multikill\n"
                      "\u52dd\u5229,0:01,sage,ally,raze,vandal,0,0,1\n"
                      "second,0:02,sage,ally,jett,vandal,0,0,1\n", encoding="utf-8")
    printed = run_on_cp1252_console(monkeypatch, "log_events", "--csv", events, "--killer", "sage")
    assert "\\u52dd\\u5229 @ 0:01" in printed and "second @ 0:02" in printed


# 5. mine_rare.py must report a failed ffmpeg

def mine(tmp_path, monkeypatch, clips):
    pools = tmp_path / "pools.json"
    pools.write_text(json.dumps({"pools": {"rare": [{"path": str(c), "clip_id": c.stem} for c in clips]}}),
                     encoding="utf-8")
    index = tmp_path / "index.csv"
    index.write_text("clip_id,width,height\n" + "".join(f"{c.stem},640,360\n" for c in clips), encoding="utf-8")
    mod = script("mine_rare")
    monkeypatch.setattr(mod, "load_yolo", lambda weights: None)
    monkeypatch.setattr(mod, "detect_rows", lambda *a, **k: (None, []))
    monkeypatch.setattr(sys, "argv", ["mine_rare.py", "--pools", str(pools), "--index", str(index),
                                     "--out", str(tmp_path / "rare")])
    mod.main()


def test_mine_rare_reports_a_failed_ffmpeg(good, tmp_path, monkeypatch, capsys):
    bad = tmp_path / "20261202120000_bad.mp4"
    bad.write_bytes(b"not a video")
    mine(tmp_path, monkeypatch, [good, bad])
    printed = capsys.readouterr().out
    warnings = [line for line in printed.splitlines() if "ffmpeg failed" in line]
    assert len(warnings) == 1 and warnings[0].startswith("warning: ffmpeg failed") and warnings[0].endswith(str(bad))


def test_mine_rare_is_quiet_when_ffmpeg_succeeds(good, tmp_path, monkeypatch, capsys):
    mine(tmp_path, monkeypatch, [good])
    assert "ffmpeg failed" not in capsys.readouterr().out
