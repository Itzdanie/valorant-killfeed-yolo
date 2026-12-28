"""Checks for the Roboflow label import (name mapping, box validation, file-name matching)."""

import csv
import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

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


FRAMES = {"clipA_t0001.00": "train", "clipA_t0002.00": "train", "clipB_t0001.00": "val"}
BOX = "0 0.5 0.5 0.1 0.2\n"


def run_import(tmp_path, monkeypatch, exported: dict[str, str], *flags: str) -> Path:
    """Run main() on a tiny selection (FRAMES) and an export holding only `exported` (stem -> label text)."""
    real, out = tmp_path / "real", tmp_path / "out"
    real.mkdir()
    with (real / "selection.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "split", "clip_id"])
        for stem, split in FRAMES.items():
            (real / f"{stem}.png").write_bytes(b"png " + stem.encode())
            w.writerow([f"{stem}.png", split, stem.split("_t")[0]])
    with zipfile.ZipFile(tmp_path / "export.zip", "w") as z:
        z.writestr("data.yaml", yaml.safe_dump({"names": EXPORT_NAMES}))
        for stem, text in exported.items():
            folder = {"train": "train", "val": "valid"}[FRAMES[stem]]
            z.writestr(f"{folder}/labels/{imp.norm_stem(stem)}_png.rf.abc123.txt", text)
    monkeypatch.setattr(sys, "argv", ["import_roboflow.py", "--zip", str(tmp_path / "export.zip"),
                                      "--real", str(real), "--out", str(out), *flags])
    imp.main()
    return out


def test_missing_frames_fail_and_keep_previous_output(tmp_path, monkeypatch):
    previous = tmp_path / "out" / "stats.json"
    previous.parent.mkdir()
    previous.write_text("previous run")
    with pytest.raises(SystemExit) as e:
        run_import(tmp_path, monkeypatch, {"clipA_t0001.00": BOX})
    msg = e.value.code
    assert isinstance(msg, str)  # a string code is printed to stderr and exits with status 1
    assert "2 of 3" in msg and "--allow-missing" in msg
    assert "clipA_t0002.00.png" in msg and "clipB_t0001.00.png" in msg and "clipA_t0001.00.png" not in msg
    assert previous.read_text() == "previous run"
    assert list(previous.parent.iterdir()) == [previous]


def test_allow_missing_writes_empty_labels(tmp_path, monkeypatch):
    out = run_import(tmp_path, monkeypatch, {"clipA_t0001.00": BOX, "clipB_t0001.00": BOX}, "--allow-missing")
    assert (out / "images/train/clipA_t0002.00.png").exists()
    assert (out / "labels/train/clipA_t0002.00.txt").read_text() == ""
    assert json.loads((out / "stats.json").read_text())["missing_from_export"] == ["clipA_t0002-00"]


def test_complete_export_with_an_empty_label_file_succeeds(tmp_path, monkeypatch):
    out = run_import(tmp_path, monkeypatch, {"clipA_t0001.00": BOX, "clipA_t0002.00": "", "clipB_t0001.00": BOX})
    assert (out / "labels/train/clipA_t0001.00.txt").read_text().startswith(f"{CLASS_ID['agent_jett']} 0.5")
    assert (out / "labels/train/clipA_t0002.00.txt").read_text() == ""
    assert json.loads((out / "stats.json").read_text())["missing_from_export"] == []
