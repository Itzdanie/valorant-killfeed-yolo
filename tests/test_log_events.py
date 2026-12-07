"""CSV filters in scripts/log_events.py."""

import importlib.util
from argparse import Namespace
from pathlib import Path

from kfd.classes import ASSET_PREFIXES, short_name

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
