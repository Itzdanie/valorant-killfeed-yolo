"""Picking frames to label: team kills and revives show one team colour, and must be picked like normal kills."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kfd.feed_activity import slot_scores_canon
from kfd.frames import CANON_H, CANON_W, canon_row_right, canon_row_slots
from kfd.render import RowSpec, render_row

spec = importlib.util.spec_from_file_location("select_real", Path(__file__).parents[1] / "scripts" / "select_real.py")
select_real = importlib.util.module_from_spec(spec)
spec.loader.exec_module(select_real)

THR = 0.25  # --row-thr default
VANDAL, REVIVE = "weapons/Vandal.png", "special/Revive.png"
TEAL, RED = (40, 200, 170), (220, 50, 50)


def grey() -> Image.Image:
    return Image.new("RGB", (CANON_W, CANON_H), (90,) * 3)


def with_row(slot: int = 0, weapon: str = VANDAL, visible: int | None = None, **kw) -> Image.Image:
    """A grey feed crop with one rendered row; `visible` keeps only that many pixels at the victim's end."""
    crop = grey()
    top, bottom = canon_row_slots()[slot]
    row = render_row(RowSpec("agents/Jett.png", "agents/Sage.png", weapon, **kw)).image.convert("RGB")
    row = row.resize((round(row.width * (bottom - top) / row.height), round(bottom - top)))
    if visible:
        row = row.crop((row.width - visible, 0, row.width, row.height))
    crop.paste(row, (round(canon_row_right()) - row.width, round(top)))
    return crop


def with_scenery(colour, width: int) -> Image.Image:
    """A plain coloured block ending at the rows' right edge, over the whole height of the feed."""
    crop = grey()
    x1 = round(canon_row_right())
    crop.paste(colour, (x1 - width, 0, x1, CANON_H))
    return crop


def picks(crop: Image.Image) -> int:
    return len(select_real.fingerprints(crop, slot_scores_canon(crop), THR))


@pytest.mark.parametrize("slot", [0, 3])
@pytest.mark.parametrize("enemy", [False, True], ids=["ally", "enemy"])
def test_normal_kill_is_picked(enemy, slot):
    assert picks(with_row(slot, enemy_kill=enemy)) == 1


@pytest.mark.parametrize("slot", [0, 3])
@pytest.mark.parametrize("enemy", [False, True], ids=["ally", "enemy"])
@pytest.mark.parametrize("weapon", [VANDAL, REVIVE], ids=["teamkill", "revive"])
def test_one_colour_row_is_picked(weapon, enemy, slot):
    crop = with_row(slot, weapon, same_team=True, enemy_kill=enemy)
    assert max(slot_scores_canon(crop)) > 2 * THR  # the colour score was never the problem
    assert picks(crop) == 1


def test_empty_feed_is_not_picked():
    assert picks(grey()) == 0


@pytest.mark.parametrize("colour", [TEAL, RED], ids=["teal", "red"])
@pytest.mark.parametrize("width", [30, 120, 600], ids=["weak", "narrow", "solid wall"])
def test_one_colour_scenery_is_not_picked(colour, width):
    assert picks(with_scenery(colour, width)) == 0


@pytest.mark.parametrize("enemy", [False, True], ids=["ally", "enemy"])
def test_half_drawn_one_colour_row_is_not_picked(enemy):
    crop = with_row(same_team=True, enemy_kill=enemy, visible=200)
    assert max(slot_scores_canon(crop)) > THR
    assert picks(crop) == 0
