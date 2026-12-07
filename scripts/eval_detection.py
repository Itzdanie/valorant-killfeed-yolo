"""Per-class P / R / mAP of trained runs on a held-out split.

    python scripts/eval_detection.py --runs runs/runA_synth runs/runB_real_ft runs/runC_rare_ft
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from kfd.classes import CLASS_NAMES, read_yolo_labels


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, nargs="+",
                    default=[Path("runs/runA_synth"), Path("runs/runB_real_ft"), Path("runs/runC_rare_ft")])
    ap.add_argument("--data", type=Path, default=Path("data/real_v1/dataset.yaml"))
    ap.add_argument("--split", default="test")
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--out", type=Path, default=Path("deliverables/test_metrics_abc.json"))
    args = ap.parse_args()

    from ultralytics import YOLO

    inst = Counter()
    for f in (args.data.parent / "labels" / args.split).glob("*.txt"):
        inst.update(CLASS_NAMES[c] for c, *_ in read_yolo_labels(f))
    out: dict = {"split": args.split, "instances": dict(inst)}
    for run in args.runs:
        model = YOLO(str(run / "weights" / "best.pt"))
        r = model.val(data=str(args.data), imgsz=args.imgsz, split=args.split, batch=8, device=args.device,
                      conf=0.001, project="runs/eval", name=f"{run.name}_{args.split}", exist_ok=True,
                      plots=True, verbose=False)
        per = {}
        for j, ci in enumerate(r.box.ap_class_index):
            p, rc, a50, a = r.box.class_result(j)
            per[model.names[int(ci)]] = dict(p=p, r=rc, map50=a50, map=a)
        out[run.name] = dict(map50=r.box.map50, map=r.box.map, p=r.box.mp, r=r.box.mr, per_class=per,
                             save_dir=str(r.save_dir))
        print(f"{run.name}: mAP50 {r.box.map50:.3f}  mAP50-95 {r.box.map:.3f}  P {r.box.mp:.3f}  R {r.box.mr:.3f}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
