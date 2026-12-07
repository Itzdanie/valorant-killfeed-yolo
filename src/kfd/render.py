"""Render one kill-feed row with my patched generator and get a tight box for every piece of it."""

import importlib.util
import random
import string
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from kfd import GENERATOR_DIR
from kfd.classes import CLASS_ID, agent_assets, asset_class, asset_files

@lru_cache(maxsize=None)
def generator():
    """The vendored generator module, loaded once from third_party/ (it isn't an installed package)."""
    spec = importlib.util.spec_from_file_location("killfeed_generator", GENERATOR_DIR / "generator.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@dataclass
class RowSpec:
    killer_agent: str  # asset path relative to assets/, e.g. "agents/Jett.png"
    victim_agent: str
    weapon: str
    killer_name: str = "Player"
    victim_name: str = "Enemy"
    headshot: bool = False
    wallbang: bool = False
    is_me: bool = False
    numeral: int | None = None
    solid_bg: bool = False
    end_dark_pct: int = 75
    enemy_kill: bool = False
    same_team: bool = False


@dataclass
class Box:
    cls: str
    x0: int
    y0: int
    x1: int
    y1: int
    role: str = ""

    @property
    def cls_id(self) -> int:
        return CLASS_ID[self.cls]


@dataclass
class Row:
    image: Image.Image
    boxes: list[Box]
    spec: RowSpec


def render_row(spec: RowSpec) -> Row:
    img, raw = generator().create_killfeed(
        spec.killer_name, spec.victim_name,
        Path(spec.killer_agent).name, Path(spec.victim_agent).name, spec.weapon,
        is_headshot=spec.headshot, is_player_kill=spec.is_me, is_wallbang=spec.wallbang,
        numeral=spec.numeral, is_solid_bg=spec.solid_bg, end_dark_pct=spec.end_dark_pct,
        enemy_kill=spec.enemy_kill, same_team=spec.same_team,
    )
    role_to_cls = {"killer_agent": asset_class(spec.killer_agent),
                   "victim_agent": asset_class(spec.victim_agent),
                   "weapon": asset_class(spec.weapon)}
    boxes = []
    for b in raw:
        box = Box(role_to_cls.get(b["label"], b["label"]), *b["box"], role=b["label"])
        if box.cls.startswith("numeral_"):
            box = _glyph_box(img, box)
        boxes.append(box)
    return Row(img, boxes, spec)


def _glyph_box(img: Image.Image, box: Box) -> Box:
    """The generator boxes the whole glowing badge, but I labelled just the white numeral, so shrink to that."""
    a = np.asarray(img.convert("RGBA").crop((box.x0, box.y0, box.x1, box.y1)))
    ys, xs = np.nonzero((a[..., :3].min(-1) >= 200) & (a[..., 3] >= 200))
    if not len(xs):
        return box
    return Box(box.cls, box.x0 + int(xs.min()), box.y0 + int(ys.min()),
               box.x0 + int(xs.max()) + 1, box.y0 + int(ys.max()) + 1, role=box.role)


COMMON_WEAPONS = {"weapon_vandal": 6.0, "weapon_phantom": 6.0, "weapon_operator": 3.0,
                  "weapon_sheriff": 3.0, "weapon_spectre": 2.0, "weapon_ghost": 2.0,
                  "weapon_classic": 2.0, "weapon_marshal": 1.5, "weapon_judge": 1.5,
                  "weapon_bulldog": 1.5, "weapon_knife": 1.5}
_NAME_CHARS = string.ascii_letters + string.digits + "_ "


def random_name(rng: random.Random) -> str:
    return "".join(rng.choice(_NAME_CHARS) for _ in range(rng.randint(3, 16))).strip() or "x"


def sample_spec(rng: random.Random, p_headshot=0.35, p_wallbang=0.08, p_me=0.15,
                p_numeral=0.06, p_ability=0.10, p_special=0.03, p_revive=0.0, p_teamkill=0.0,
                extra=None, p_extra=0.6) -> RowSpec:
    """Random row. Leave the defaults alone and you get the exact same draws as the first synthetic set."""
    files = asset_files()
    agents = agent_assets()
    weapons = sorted((k, v) for k, v in files.items() if k.startswith("weapon_"))
    abilities = [v for k, v in sorted(files.items()) if k.startswith("ability_")]
    specials = [v for k, v in sorted(files.items()) if k.startswith("special_") and k != "special_revive"]

    r = rng.random()
    revive = r < p_revive
    r = 1.0 if revive else r - p_revive
    if revive:
        weapon = files["special_revive"][0]
    elif r < p_special:
        weapon = rng.choice(rng.choice(specials))
    elif r < p_special + p_ability:
        weapon = rng.choice(rng.choice(abilities))
    else:
        weapon = rng.choices([v[0] for _, v in weapons], weights=[COMMON_WEAPONS.get(k, 1.0) for k, _ in weapons])[0]

    if extra and not revive:
        cls = asset_class(weapon)
        if cls in extra and rng.random() < p_extra:
            weapon = rng.choice(extra[cls])

    is_gun = asset_class(weapon).startswith("weapon_")
    is_me = rng.random() < p_me
    return RowSpec(
        killer_agent=rng.choice(agents),
        victim_agent=rng.choice(agents),
        weapon=weapon,
        killer_name=random_name(rng),
        victim_name=random_name(rng),
        headshot=is_gun and rng.random() < p_headshot,
        wallbang=is_gun and rng.random() < p_wallbang,
        is_me=is_me,
        numeral=rng.randint(3, 7) if (not revive and rng.random() < p_numeral) else None,
        solid_bg=rng.random() < 0.8,
        end_dark_pct=rng.randint(40, 90),
        enemy_kill=(not is_me) and rng.random() < 0.5,
        same_team=revive or (p_teamkill > 0 and rng.random() < p_teamkill),
    )


def yolo_lines(boxes: list[Box], width: int, height: int) -> list[str]:
    return [f"{b.cls_id} {(b.x0 + b.x1) / 2 / width:.6f} {(b.y0 + b.y1) / 2 / height:.6f} "
            f"{(b.x1 - b.x0) / width:.6f} {(b.y1 - b.y0) / height:.6f}" for b in boxes]
