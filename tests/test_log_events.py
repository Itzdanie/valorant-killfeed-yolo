"""CSV filters in scripts/log_events.py."""

import importlib.util
import logging
import sys
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

from kfd.classes import ASSET_PREFIXES, short_name
from kfd.events import FeedRow
from kfd.frames import load_crop

spec = importlib.util.spec_from_file_location("log_events", Path(__file__).parents[1] / "scripts" / "log_events.py")
log_events = importlib.util.module_from_spec(spec)
spec.loader.exec_module(log_events)

ROW = {"killer": "chamber", "victim": "sova", "icon": "operator", "killer_team": "enemy", "kind": "kill",
       "headshot": "0", "is_me": "0", "multikill": "2"}


def args(**kw):
    base = dict(killer=None, victim=None, icon=None, killer_team=None, kind=None, headshot=False, me=False,
                min_multikill=1)
    return Namespace(**{**base, **kw})


def test_filters():
    assert log_events.keep(ROW, args())
    assert log_events.keep(ROW, args(icon="Operator", killer_team="enemy"))
    assert not log_events.keep(ROW, args(killer_team="ally"))
    assert not log_events.keep(ROW, args(headshot=True))
    assert not log_events.keep(ROW, args(me=True))
    assert log_events.keep(ROW, args(min_multikill=2))
    assert not log_events.keep(ROW, args(min_multikill=3))


def test_short_names():
    assert short_name("weapon_vandal") == "vandal"
    assert short_name("ability_blade_storm") == "blade_storm"
    assert short_name(None) == "" and short_name(None, none="-") == "-"
    assert short_name("numeral_3") == "3"
    assert short_name("numeral_3", prefixes=ASSET_PREFIXES) == "numeral_3"  # figure labels keep non-asset names
    assert short_name("agent_kayo", prefixes=ASSET_PREFIXES) == "kayo"


def test_stretched_frames_are_squeezed_back(tmp_path):
    """A 4:3 picture stretched over a 16:9 screen gives the same feed crop as the unstretched game."""
    rng = np.random.default_rng(0)
    game = Image.fromarray(rng.integers(0, 255, (18, 24, 3), np.uint8)).resize((960, 720), Image.BICUBIC)
    game.save(tmp_path / "game.png")
    game.resize((1280, 720), Image.BICUBIC).save(tmp_path / "stretched.png")
    want = np.asarray(load_crop(tmp_path / "game.png")).astype(int)
    wide = tmp_path / "stretched.png"
    assert np.abs(np.asarray(load_crop(wide, stretched=True)).astype(int) - want).mean() < 2
    assert np.abs(np.asarray(load_crop(wide)).astype(int) - want).mean() > 20


def test_stretched_times():
    assert log_events.span("1106-1714.5") == (1106.0, 1714.5)


def test_verbose_shows_dropped_misreads_and_leaves_the_csv_alone(tmp_path, monkeypatch, caplog):
    caplog.set_level(logging.NOTSET, logger="kfd")  # so the level --verbose sets is undone afterwards
    sightings = [(10.0, 196, "agent_yoru"), (12.0, 150, "agent_omen"), (13.0, 104, "agent_omen")]
    rows = iter([FeedRow("agent_jett", victim, "weapon_vandal", y=y) for _, y, victim in sightings] * 2)
    monkeypatch.setitem(sys.modules, "ultralytics", SimpleNamespace(YOLO=lambda weights: None))
    monkeypatch.setattr(log_events, "probe", lambda clip: SimpleNamespace(clip_id="a", recorded="", duration=13.0))
    monkeypatch.setattr(log_events, "feed_crops", lambda *a: [(t, None) for t, _, _ in sightings])
    monkeypatch.setattr(log_events, "may_have_rows", lambda rgb: True)
    monkeypatch.setattr(log_events, "detect_rows", lambda *a: ([], [next(rows)]))

    def run(name, *flags):
        monkeypatch.setattr(sys, "argv", ["log_events.py", "--clips", "a.mp4", "--csv", str(tmp_path / name), *flags])
        log_events.main()
        return (tmp_path / name).read_bytes()

    quiet = run("quiet.csv")
    assert not caplog.records
    assert run("verbose.csv", "--verbose") == quiet
    clip, dropped = caplog.records  # the clip comes first, so the drops after it can be traced to a video
    assert (clip.name, clip.getMessage()) == ("kfd", "clip a.mp4")
    assert dropped.name == "kfd.events" and dropped.getMessage().startswith("dropped misread: t=10.00")
