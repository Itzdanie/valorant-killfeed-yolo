"""Checks that make_pools.py and make_rare_pools.py keep every match in a single session and pool."""

import importlib.util
import json
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from kfd.frames import ClipInfo, write_index

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
START = datetime(2026, 11, 7, 13, 0, 0)
BOTH = ["make_pools", "make_rare_pools"]


def clip(clip_id, minute, duration=30.0):
    """A clip recorded `minute` minutes after START, or an undated one if minute is None."""
    recorded = "" if minute is None else (START + timedelta(minutes=minute)).isoformat()
    return ClipInfo(clip_id, f"{clip_id}.mp4", 1920, 1080, duration, 60.0, recorded)


def run(script, clips, tmp_path, monkeypatch, *extra, used=()):
    """Run the script's main() on an index of `clips`; returns (its JSON, {clip_id: (pool, session)})."""
    spec = importlib.util.spec_from_file_location(script, SCRIPTS / f"{script}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    index, out = tmp_path / "index.csv", tmp_path / "pools.json"
    write_index(clips, index)
    argv = [script, "--index", str(index), "--out", str(out), *extra]
    if script == "make_rare_pools":
        used_file = tmp_path / "used.json"
        used_file.write_text(json.dumps({"pools": {"real_train": [{"clip_id": u} for u in used]}}), encoding="utf-8")
        argv += ["--used", str(used_file)]
    monkeypatch.setattr(sys, "argv", argv)
    mod.main()
    res = json.loads(out.read_text(encoding="utf-8"))
    return res, {it["clip_id"]: (pool, it["session"]) for pool, items in res["pools"].items() for it in items}


@pytest.mark.parametrize("script", BOTH)
def test_default_gap_is_90(script, tmp_path, monkeypatch):
    res, _ = run(script, [clip("a", 0)], tmp_path, monkeypatch)
    assert res["gap_min"] == 90


@pytest.mark.parametrize("script", BOTH)
@pytest.mark.parametrize("mid_dur", [5.0, 300.0], ids=["short", "long"])
@pytest.mark.parametrize("minutes, extra", [((0, 20, 40), ()), ((0, 20, 40), ("--gap-min", "30")), ((0, 60, 120), ())],
                         ids=["20min-default", "20min-gap30", "60min-default"])
def test_out_of_length_clip_still_bridges(script, mid_dur, minutes, extra, tmp_path, monkeypatch):
    # In the last two cases the outer clips are further apart than the gap: only the middle one links them.
    a, b, c = minutes
    _, got = run(script, [clip("a", a), clip("mid", b, mid_dur), clip("c", c)], tmp_path, monkeypatch, *extra)
    assert set(got) == {"a", "c"}
    assert got["a"] == got["c"]


def test_10s_clip_bridges_in_make_pools(tmp_path, monkeypatch):
    _, got = run("make_pools", [clip("a", 0), clip("mid", 20, 10.0), clip("c", 40)], tmp_path, monkeypatch)
    assert set(got) == {"a", "c"}
    assert got["a"] == got["c"]


@pytest.mark.parametrize("script", BOTH)
@pytest.mark.parametrize("gap", [35, 60])
def test_gap_inside_match_stays_in_one_session(script, gap, tmp_path, monkeypatch):
    _, got = run(script, [clip("a", 0), clip("b", gap)], tmp_path, monkeypatch)
    assert got["a"] == got["b"]


@pytest.mark.parametrize("script", BOTH)
def test_separate_matches_still_split(script, tmp_path, monkeypatch):
    _, got = run(script, [clip("a", 0), clip("b", 91)], tmp_path, monkeypatch)
    assert got["a"][1] != got["b"][1]


@pytest.mark.parametrize("script", BOTH)
def test_session_with_no_eligible_clip_is_dropped(script, tmp_path, monkeypatch):
    _, got = run(script, [clip("a", 0), clip("short", 500, 5.0), clip("b", 1000)], tmp_path, monkeypatch)
    assert set(got) == {"a", "b"}


@pytest.mark.parametrize("script", BOTH)
def test_undated_clips_ignored_and_index_order_irrelevant(script, tmp_path, monkeypatch):
    clips = [clip("undated", None), clip("c", 120), clip("a", 0), clip("mid", 60, 5.0)]
    _, got = run(script, clips, tmp_path, monkeypatch)
    assert set(got) == {"a", "c"}
    assert got["a"] == got["c"]


def test_rare_pools_skip_whole_match_of_a_used_clip(tmp_path, monkeypatch):
    clips = [clip("undated_used", None), clip("used", 0), clip("same_match", 60), clip("other", 500)]
    _, got = run("make_rare_pools", clips, tmp_path, monkeypatch, used=["used", "undated_used"])
    assert set(got) == {"other"}
