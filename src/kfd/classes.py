"""Class list, built straight from the generator's asset file names. Don't hand-edit the ids."""

import re
from functools import lru_cache
from pathlib import Path

from kfd import ASSETS_DIR, REPO_ROOT

ASSET_GROUPS = {"agents": "agent", "weapons": "weapon", "abilities": "ability", "special": "special"}
NAME_FIXES = {"weapon_gaurdian": "weapon_guardian", "special_spike_v1": "special_spike"}
FIXED_CLASSES = ["headshot", "wallbang", "me_row"] + [f"numeral_{n}" for n in range(3, 8)]
# Added after Run A was trained, so it goes at the end to keep the old ids where they were.
LATE_CLASSES = ["special_revive"]


ASSET_PREFIXES = tuple(f"{g}_" for g in ASSET_GROUPS.values())  # agent_, weapon_, ability_, special_


def short_name(name: str | None, none: str = "", prefixes: tuple[str, ...] | None = None) -> str:
    """'weapon_vandal' -> 'vandal'; None -> `none`. With `prefixes`, only names starting with one are shortened."""
    if name is None:
        return none
    if prefixes is not None and not name.startswith(prefixes):
        return name
    return name.split("_", 1)[1] if "_" in name else name


def normalize(stem: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", stem.strip()).strip("_").lower()
    return re.sub(r"_+", "_", s)


def asset_class(rel_path) -> str:
    """'weapons/Vandal.png' -> 'weapon_vandal'. Extra art just lives in a folder named after its class."""
    p = Path(rel_path)
    if p.parent.name not in ASSET_GROUPS:
        return p.parent.name
    name = f"{ASSET_GROUPS[p.parent.name]}_{normalize(p.stem)}"
    return NAME_FIXES.get(name, name)


@lru_cache(maxsize=None)
def asset_files() -> dict[str, list[str]]:
    """{class: [asset paths relative to assets/]}. Cached: the asset folders don't change at runtime."""
    out: dict[str, list[str]] = {}
    for folder in ASSET_GROUPS:
        for f in sorted((ASSETS_DIR / folder).glob("*.png")):
            rel = f"{folder}/{f.name}"
            out.setdefault(asset_class(rel), []).append(rel)
    return out


@lru_cache(maxsize=None)
def agent_assets() -> list[str]:
    """One portrait per agent class, in class-name order."""
    return [v[0] for k, v in sorted(asset_files().items()) if k.startswith("agent_")]


CLASS_NAMES = sorted((set(asset_files()) | set(FIXED_CLASSES)) - set(LATE_CLASSES)) + LATE_CLASSES
CLASS_ID = {n: i for i, n in enumerate(CLASS_NAMES)}


def extra_asset_files(root) -> dict[str, list[str]]:
    """<root>/<class>/*.png (icons cut from real frames) -> {class: [absolute paths]}."""
    out: dict[str, list[str]] = {}
    if root is None or not Path(root).exists():
        return out
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        if d.name not in CLASS_ID:
            raise KeyError(f"extra art folder {d.name!r} is not a class name")
        files = [str(f.resolve()) for f in sorted(d.glob("*.png"))]
        if files:
            out[d.name] = files
    return out


def read_yolo_labels(path) -> list[tuple[int, float, float, float, float]]:
    """(class id, cx, cy, w, h) per box of a YOLO label file, normalised coordinates; blank lines skipped."""
    out = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            c, cx, cy, w, h = line.split()
            out.append((int(c), float(cx), float(cy), float(w), float(h)))
    return out


def write_dataset_yaml(path: Path, train="images/train", val="images/val", test=None) -> Path:
    """Dataset YAML with no `path:` key, so Ultralytics looks for images next to the YAML itself."""
    lines = [f"train: {train}", f"val: {val}"] + ([f"test: {test}"] if test else [])
    lines += [f"nc: {len(CLASS_NAMES)}", "names:"] + [f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    out = REPO_ROOT / "configs" / "classes.txt"
    out.write_text("\n".join(CLASS_NAMES) + "\n", encoding="utf-8")
    print(f"{len(CLASS_NAMES)} classes -> {out}")
