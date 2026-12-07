"""Export frames to label with model pre-labels, as a Roboflow YOLO upload zip.

    python scripts/export_prelabels.py --weights runs/runA_synth/weights/best.pt --out data/labeling
"""

import argparse
import shutil
from pathlib import Path

from kfd.classes import CLASS_NAMES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--real", type=Path, default=Path("data/real"))
    ap.add_argument("--out", type=Path, default=Path("data/labeling"))
    ap.add_argument("--weights", type=Path, default=None, help="without weights, labels are empty")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024)
    args = ap.parse_args()

    model = None
    if args.weights:
        from ultralytics import YOLO
        model = YOLO(str(args.weights))

    if args.out.exists():
        shutil.rmtree(args.out)
    root = args.out / "roboflow"
    for split in ("train", "val", "test"):
        dst = root / ("valid" if split == "val" else split)
        (dst / "images").mkdir(parents=True)
        (dst / "labels").mkdir()
        imgs = sorted((args.real / "images" / split).glob("*.png"))
        n_boxes = 0
        for p in imgs:
            shutil.copy(p, dst / "images" / p.name)
            lines = []
            if model is not None:
                r = model.predict(str(p), imgsz=args.imgsz, conf=args.conf, verbose=False)[0]
                lines = [f"{int(c)} " + " ".join(f"{v:.6f}" for v in xywh)
                         for xywh, c in zip(r.boxes.xywhn.tolist(), r.boxes.cls.tolist())]
                n_boxes += len(lines)
            (dst / "labels" / f"{p.stem}.txt").write_text("".join(l + "\n" for l in lines), encoding="utf-8")
        print(f"  {split:5s} {len(imgs):4d} images, {n_boxes} pre-label boxes")

    names = ", ".join(f"'{n}'" for n in CLASS_NAMES)
    (root / "data.yaml").write_text("train: ../train/images\nval: ../valid/images\ntest: ../test/images\n\n"
                                    f"nc: {len(CLASS_NAMES)}\nnames: [{names}]\n", encoding="utf-8")
    zip_path = shutil.make_archive(str(args.out / "roboflow_upload"), "zip", root)
    print(f"wrote {Path(zip_path).resolve()}")


if __name__ == "__main__":
    main()
