"""Zip one or more YOLO dataset folders for Colab.

    python scripts/export_zip.py --src data/real_v1 data/replay_v1 --names real replay --out data/export/real_v1.zip
"""

import argparse
import zipfile
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, nargs="+", default=[Path("data/synth")])
    ap.add_argument("--names", nargs="*", default=None, help="top-level folder per --src (default: folder name)")
    ap.add_argument("--out", type=Path, default=Path("data/export/synth_v1.zip"))
    args = ap.parse_args()
    names = args.names or [s.name for s in args.src]
    assert len(names) == len(args.src), "one --names entry per --src"

    args.out.parent.mkdir(parents=True, exist_ok=True)
    n_files = n_img = 0
    with zipfile.ZipFile(args.out, "w") as z:
        for src, root in zip(args.src, names):
            files = sorted(p for p in src.rglob("*") if p.is_file() and p.suffix != ".cache")
            assert (src / "dataset.yaml") in files, f"dataset.yaml missing at {src}"
            for p in files:
                method = zipfile.ZIP_STORED if p.suffix.lower() in {".jpg", ".png"} else zipfile.ZIP_DEFLATED
                z.write(p, f"{root}/{p.relative_to(src).as_posix()}", compress_type=method)
            n_files += len(files)
            n_img += sum(p.suffix.lower() in {".jpg", ".png"} for p in files)
    print(f"wrote {args.out.resolve()} ({args.out.stat().st_size / 2**20:.0f} MB, {n_files} files, {n_img} images)")

if __name__ == "__main__":
    main()
