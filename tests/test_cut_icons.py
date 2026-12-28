"""Split-leak checks for the icon cutouts: they feed synthetic training data, so they come from train only."""

import importlib.util
import re
import shlex
from pathlib import Path

import pytest
from PIL import Image

from kfd.classes import CLASS_ID

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("cut_icons", ROOT / "scripts" / "cut_icons.py")
cut_icons = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cut_icons)

ICON = "weapon_vandal"


@pytest.fixture
def data(tmp_path):
    """One labelled frame per split, each a bright glyph on a dark row, named after its split."""
    root = tmp_path / "real"
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True)
        (root / "labels" / split).mkdir(parents=True)
        im = Image.new("RGB", (200, 100), (40, 40, 40))
        im.paste((255, 255, 255), (85, 45, 115, 55))
        im.save(root / "images" / split / f"{split}_frame.png")
        (root / "labels" / split / f"{split}_frame.txt").write_text(f"{CLASS_ID[ICON]} 0.5 0.5 0.2 0.2\n")
    return root


@pytest.fixture
def run(data, tmp_path, monkeypatch):
    """Run the script on the tiny dataset; returns the names of the frames it cut from."""
    out = tmp_path / "icons"

    def _run(*extra):
        monkeypatch.setattr("sys.argv", ["cut_icons.py", "--data", str(data), "--out", str(out), *extra])
        cut_icons.main()
        return {p.stem.rsplit("_", 1)[0] for p in out.glob("*/*.png")}

    _run.out = out
    return _run


@pytest.mark.parametrize("extra", [(), ("--splits", "train")])
def test_cutouts_come_from_train_only(run, extra):
    assert run(*extra) == {"train_frame"}


@pytest.mark.parametrize("splits", [("val",), ("train", "val")])
def test_val_refused_without_opt_in(run, capsys, splits):
    old = run.out / ICON / "earlier_0.png"
    old.parent.mkdir(parents=True)
    Image.new("RGBA", (4, 4)).save(old)
    with pytest.raises(SystemExit) as e:
        run("--splits", *splits)
    assert e.value.code == 2
    assert "--allow-val" in capsys.readouterr().err
    assert list(run.out.glob("*/*.png")) == [old]  # refused before touching the output folder


def test_val_allowed_with_opt_in(run):
    assert run("--splits", "train", "val", "--allow-val") == {"train_frame", "val_frame"}


def test_opt_in_alone_does_not_add_val(run):
    assert run("--allow-val") == {"train_frame"}


@pytest.mark.parametrize("extra", [("test",), ("train", "test"), ("train", "val", "test", "--allow-val")])
def test_test_split_always_refused(run, extra):
    with pytest.raises(SystemExit) as e:
        run("--splits", *extra)
    assert e.value.code == 2
    assert not run.out.exists()


@pytest.mark.parametrize("doc", ["README.md", "scripts/cut_icons.py"])
def test_documented_commands_use_train_only(doc):
    commands = re.findall(r"^\s*(python scripts/cut_icons\.py.*)$", (ROOT / doc).read_text(encoding="utf-8"), re.M)
    assert commands
    for cmd in commands:
        assert not {"val", "test", "--allow-val"} & set(shlex.split(cmd)), cmd
