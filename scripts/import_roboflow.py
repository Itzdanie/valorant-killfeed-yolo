"""Import hand-corrected labels from a Roboflow YOLO export, mapping classes back by name.

    python scripts/import_roboflow.py --zip data/labeling/export_v1.zip --out data/real_v1
"""

import argparse
import csv
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml

from kfd.classes import CLASS_ID, CLASS_NAMES, write_dataset_yaml

SPLIT_DIRS = {"train": "train", "valid": "val", "test": "test"}
TOL = 1e-3  # normalised overshoot that is clipped instead of rejected
ALIASES = {"ability_moshpit": "ability_mosh_pit"}


def norm_stem(stem: str) -> str:
    return stem.replace(".", "-")


def parse_line(line: str, names: list[str]) -> tuple[int, list[float]]:
    parts = line.split()
    if len(parts) != 5:
        raise ValueError(f"expected 5 fields (box), got {len(parts)}: {line!r}")
    rf_id = int(parts[0])
    if not 0 <= rf_id < len(names):
        raise ValueError(f"class id {rf_id} outside export names")
    cx, cy, w, h = map(float, parts[1:])
    x0, y0, x1, y1 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
    if w <= 0 or h <= 0:
        raise ValueError(f"empty box: {line!r}")
    if x0 < -TOL or y0 < -TOL or x1 > 1 + TOL or y1 > 1 + TOL:
        raise ValueError(f"box outside image: {line!r}")
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)
    return CLASS_ID[names[rf_id]], [(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip", type=Path, default=Path("data/labeling/export_v1.zip"))
    ap.add_argument("--real", type=Path, default=Path("data/real"), help="original crops + selection.csv")
    ap.add_argument("--out", type=Path, default=Path("data/real_v1"))
    ap.add_argument("--allow-missing", action="store_true",
                    help="write empty labels for selected frames that are not in the export, instead of failing")
    args = ap.parse_args()

    with (args.real / "selection.csv").open(encoding="utf-8") as f:
        sel = list(csv.DictReader(f))
    originals = {}  # norm stem -> (split, path, clip)
    for r in sel:
        p = args.real / r["image"]
        originals[norm_stem(p.stem)] = (r["split"], p, r["clip_id"])

    z = zipfile.ZipFile(args.zip)
    meta = yaml.safe_load(z.read("data.yaml"))
    names = list(meta["names"].values()) if isinstance(meta["names"], dict) else list(meta["names"])
    names = [ALIASES.get(n, n) for n in names]
    unknown = [n for n in names if n not in CLASS_ID]
    if unknown:
        raise SystemExit(f"export has classes I don't know (fix the spelling in Roboflow): {unknown}")

    labels: dict[str, list[str]] = {}
    errors, moved = [], []
    for info in z.infolist():
        parts = info.filename.split("/")
        if len(parts) != 3 or parts[1] != "labels" or not parts[2].endswith(".txt"):
            continue
        split = SPLIT_DIRS[parts[0]]
        key = norm_stem(parts[2][: -len(".txt")].split("_png.rf.")[0])
        if key not in originals:
            errors.append(f"{info.filename}: no matching original image")
            continue
        if originals[key][0] != split:
            moved.append(f"{key}: exported in {split}, selected for {originals[key][0]}")
        out = []
        for ln in z.read(info).decode("utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                cid, (cx, cy, w, h) = parse_line(ln, names)
            except ValueError as e:
                errors.append(f"{info.filename}: {e}")
                continue
            out.append(f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        if key in labels:
            errors.append(f"{key}: appears twice in the export")
        labels[key] = list(dict.fromkeys(out))  # drop exact duplicate boxes
    if moved:
        raise SystemExit("images changed split in Roboflow (splits must stay by clip):\n  " + "\n  ".join(moved))
    if errors:
        raise SystemExit("export problems:\n  " + "\n  ".join(errors))

    missing = sorted(k for k in originals if k not in labels)
    if missing and not args.allow_missing:
        raise SystemExit(f"{len(missing)} of {len(originals)} selected frames are missing from the export "
                         "(--allow-missing imports them with empty labels):\n  "
                         + "\n  ".join(str(originals[k][1]) for k in missing))

    clip_splits = defaultdict(set)
    for split, _, clip in originals.values():
        clip_splits[clip].add(split)
    assert all(len(s) == 1 for s in clip_splits.values()), "a clip appears in more than one split"

    if args.out.exists():
        shutil.rmtree(args.out)
    counts = {s: Counter() for s in ("train", "val", "test")}
    n_img, n_empty = Counter(), Counter()
    for key, (split, src, _) in sorted(originals.items()):
        (args.out / "images" / split).mkdir(parents=True, exist_ok=True)
        (args.out / "labels" / split).mkdir(parents=True, exist_ok=True)
        shutil.copy(src, args.out / "images" / split / src.name)
        lines = labels.get(key, [])
        (args.out / "labels" / split / f"{src.stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        n_img[split] += 1
        n_empty[split] += not lines
        counts[split].update(CLASS_NAMES[int(ln.split()[0])] for ln in lines)

    write_dataset_yaml(args.out / "dataset.yaml", "images/train", "images/val", "images/test")
    stats = {"export": args.zip.name, "images": dict(n_img), "empty_images": dict(n_empty),
             "missing_from_export": missing,
             "instances": {s: dict(sorted(c.items())) for s, c in counts.items()}}
    (args.out / "stats.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")

    print(f"export classes used: {len(names)}; all map onto the {len(CLASS_NAMES)} classes by name")
    for s in ("train", "val", "test"):
        print(f"  {s:5s} {n_img[s]:4d} images ({n_empty[s]} empty), {sum(counts[s].values())} boxes")
    if missing:
        print(f"  kept with empty labels (not in export): {missing}")
    print(f"wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
