"""Box and label checks on random renders."""

import random

import numpy as np
import pytest
from PIL import Image, ImageDraw

from kfd.classes import CLASS_NAMES, LATE_CLASSES, asset_class, extra_asset_files
from kfd.render import render_row, sample_spec, yolo_lines

N_RENDERS = 500


@pytest.fixture(scope="module")
def rows():
    rng = random.Random(0)
    return [render_row(sample_spec(rng)) for _ in range(N_RENDERS)]


def test_class_names_unique_and_sorted():
    base = [n for n in CLASS_NAMES if n not in LATE_CLASSES]
    assert len(set(CLASS_NAMES)) == len(CLASS_NAMES)
    assert base == sorted(base)
    assert CLASS_NAMES[len(base):] == LATE_CLASSES  # late classes keep earlier ids fixed


def test_class_ids_frozen():
    # Run A was trained on these ids, so they can't ever move
    assert len(CLASS_NAMES) == 91
    assert CLASS_NAMES[0] == "ability_aftershock" and CLASS_NAMES[89] == "weapon_warden"
    assert CLASS_NAMES[90] == "special_revive"


def test_boxes_inside_image(rows):
    for r in rows:
        w, h = r.image.size
        for b in r.boxes:
            assert 0 <= b.x0 < b.x1 <= w, (b, r.image.size)
            assert 0 <= b.y0 < b.y1 <= h, (b, r.image.size)


def test_class_ids_valid(rows):
    for r in rows:
        for b in r.boxes:
            assert 0 <= b.cls_id < len(CLASS_NAMES)


def test_expected_elements_present(rows):
    for r in rows:
        roles = [b.role for b in r.boxes]
        assert roles.count("killer_agent") == 1
        assert roles.count("victim_agent") == 1
        assert roles.count("weapon") == 1
        assert ("headshot" in roles) == r.spec.headshot
        assert ("wallbang" in roles) == r.spec.wallbang
        assert ("me_row" in roles) == r.spec.is_me
        assert any(x.startswith("numeral_") for x in roles) == bool(r.spec.numeral)


def test_victim_on_right_edge_killer_left(rows):
    for r in rows:
        w = r.image.width
        k = next(b for b in r.boxes if b.role == "killer_agent")
        v = next(b for b in r.boxes if b.role == "victim_agent")
        wp = next(b for b in r.boxes if b.role == "weapon")
        # victim sits in the right-most 256 px (some portraits have see-through edges, so not flush)
        assert v.x0 >= w - 256 and v.x1 > w - 64, (v, w)
        assert k.x0 <= 256 + 128  # killer slot sits at the left (after numeral/marker)
        assert k.x1 <= wp.x0 < wp.x1 <= v.x0
        assert v.cls == asset_class(r.spec.victim_agent)


def test_boxes_are_tight(rows):
    """Every box edge row/column touches at least one visible pixel."""
    for r in rows[:100]:
        a = np.asarray(r.image.getchannel("A"))
        for b in r.boxes:
            if b.role == "me_row":
                continue
            crop = a[b.y0:b.y1, b.x0:b.x1] > 0
            assert crop[0].any() and crop[-1].any() and crop[:, 0].any() and crop[:, -1].any(), b


def test_yolo_format(rows):
    for r in rows[:50]:
        for line in yolo_lines(r.boxes, *r.image.size):
            parts = line.split()
            assert len(parts) == 5
            assert int(parts[0]) < len(CLASS_NAMES)
            vals = [float(p) for p in parts[1:]]
            assert all(0.0 <= v <= 1.0 for v in vals)
            assert vals[2] > 0 and vals[3] > 0


def test_extra_art_keeps_class_and_tight_box(tmp_path):
    d = tmp_path / "ability_headhunter"
    d.mkdir()
    g = Image.new("RGBA", (120, 60), (0, 0, 0, 0))
    ImageDraw.Draw(g).rectangle([20, 10, 100, 50], fill=(255, 255, 255, 255))
    g.save(d / "glyph.png")
    extra = extra_asset_files(tmp_path)
    assert extra == {"ability_headhunter": [str((d / "glyph.png").resolve())]}
    rng = random.Random(0)
    for _ in range(400):
        spec = sample_spec(rng, p_ability=1.0, p_special=0.0, extra=extra, p_extra=1.0)
        if spec.weapon in extra["ability_headhunter"]:
            break
    else:
        raise AssertionError("cutout never drawn")
    row = render_row(spec)
    (box,) = [b for b in row.boxes if b.cls == "ability_headhunter"]
    w, h = box.x1 - box.x0, box.y1 - box.y0
    assert abs(w / h - 2.0) < 0.1  # the 80x40 glyph, not its transparent padding
    assert not spec.headshot and not spec.wallbang  # flags only on gun kills
