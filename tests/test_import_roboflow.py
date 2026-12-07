"""Checks for the Roboflow label import (name mapping, box validation, file-name matching)."""

import importlib.util
from pathlib import Path

import pytest

from kfd.classes import CLASS_ID

_spec = importlib.util.spec_from_file_location(
    "import_roboflow", Path(__file__).resolve().parents[1] / "scripts" / "import_roboflow.py")
imp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(imp)

EXPORT_NAMES = ["agent_jett", "headshot", "special_revive", "weapon_vandal"]  # Roboflow's own order


def test_class_mapped_by_name():
    cid, box = imp.parse_line("2 0.5 0.5 0.1 0.2", EXPORT_NAMES)
    assert cid == CLASS_ID["special_revive"] == 90
    assert box == pytest.approx([0.5, 0.5, 0.1, 0.2])


def test_small_overshoot_clipped():
    cid, (cx, cy, w, h) = imp.parse_line("0 0.0499 0.5 0.1 0.2", EXPORT_NAMES)
    assert cx - w / 2 >= 0 and w > 0


@pytest.mark.parametrize("line", ["0 0.5 0.5 0 0.1", "0 0.98 0.5 0.1 0.1", "9 0.5 0.5 0.1 0.1",
                                  "0 0.5 0.5 0.1", "0 0.5 0.5 0.1 0.1 0.2 0.3"])
def test_bad_lines_rejected(line):
    with pytest.raises(ValueError):
        imp.parse_line(line, EXPORT_NAMES)


def test_roboflow_file_name_matches_original():
    original = "MedalTVValorant20261107130237819_t0007.00"
    exported = "MedalTVValorant20261107130237819_t0007-00_png.rf.58c848e2ba09b23b5339880df1a41590.txt"
    assert exported.split("_png.rf.")[0] == imp.norm_stem(original)
