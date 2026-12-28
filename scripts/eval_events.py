"""Detector + event logic over whole clips, scored against hand-listed events in data/events_gt.

    python scripts/eval_events.py --weights runs/runC_rare_ft/weights/best.pt --out runs/events_runC_rare_ft
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from kfd.events import detect_rows, track
from kfd.frames import load_crop, read_manifest

FIELDS = ("killer", "victim", "icon", "headshot")


def predict_clip(model, frames: list[dict], frames_dir: Path, conf: float, imgsz: int, agnostic: bool = True):
    per_frame = []
    for r in sorted(frames, key=lambda r: float(r["t"])):
        rgb = np.asarray(load_crop(frames_dir / r["path"]))
        per_frame.append((float(r["t"]), detect_rows(model, rgb, conf, imgsz, agnostic, True)[1]))
    return track(per_frame)


def match(pred: list[dict], gt: list[dict], tol: float):
    cands = []
    for i, p in enumerate(pred):
        for j, g in enumerate(gt):
            if p["kind"] == g["kind"] and abs(p["t"] - g["t"]) <= tol:
                agree = sum(p.get(f) == g.get(f) for f in FIELDS if g.get(f) != "?")
                cands.append((-agree, abs(p["t"] - g["t"]), i, j))
    pairs, used_p, used_g = [], set(), set()
    for _, _, i, j in sorted(cands):
        if i not in used_p and j not in used_g:
            pairs.append((i, j))
            used_p.add(i)
            used_g.add(j)
    return pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--frames", type=Path, default=Path("data/frames"))
    ap.add_argument("--gt", type=Path, default=Path("data/events_gt"))
    ap.add_argument("--clips", nargs="*", default=None, help="default: every clip with a ground-truth file")
    ap.add_argument("--out", type=Path, default=Path("runs/events"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=1024)
    ap.add_argument("--per-class-nms", action="store_true", help="default is class-agnostic NMS")
    ap.add_argument("--tol", type=float, default=3.0, help="max |t_pred - t_gt| in seconds")
    args = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    by_clip = defaultdict(list)
    for r in read_manifest(args.frames):
        by_clip[r["clip_id"]].append(r)
    clips = args.clips or sorted(p.stem for p in args.gt.glob("*.json"))
    args.out.mkdir(parents=True, exist_ok=True)

    tot = defaultdict(int)
    print(f"{'clip':34s} {'gt':>3s} {'pred':>4s} {'match':>5s} {'exact':>5s}")
    for clip in clips:
        pred = [e.to_dict() for e in predict_clip(model, by_clip[clip], args.frames, args.conf, args.imgsz,
                                                not args.per_class_nms)]
        (args.out / f"{clip}.json").write_text(json.dumps(pred, indent=1), encoding="utf-8")
        gt_path = args.gt / f"{clip}.json"
        if not gt_path.exists():
            print(f"{clip:34s}   - {len(pred):4d}")
            continue
        gt = json.loads(gt_path.read_text(encoding="utf-8"))
        pairs = match(pred, gt, args.tol)
        exact = sum(all(pred[i].get(f) == gt[j].get(f) for f in FIELDS if gt[j].get(f) != "?") for i, j in pairs)
        for f in FIELDS:
            scored = [(i, j) for i, j in pairs if gt[j].get(f) != "?"]
            tot[f] += sum(pred[i].get(f) == gt[j].get(f) for i, j in scored)
            tot[f"n_{f}"] += len(scored)
        tot["gt"] += len(gt)
        tot["pred"] += len(pred)
        tot["match"] += len(pairs)
        tot["exact"] += exact
        print(f"{clip:34s} {len(gt):3d} {len(pred):4d} {len(pairs):5d} {exact:5d}")

    if tot["gt"]:
        m = tot["match"]
        summary = {
            "clips": len(clips), "gt_events": tot["gt"], "pred_events": tot["pred"], "matched": m,
            "precision": m / tot["pred"] if tot["pred"] else 0.0, "recall": m / tot["gt"],
            "exact_precision": tot["exact"] / tot["pred"] if tot["pred"] else 0.0,
            "exact_recall": tot["exact"] / tot["gt"],
            "field_accuracy": {f: tot[f] / tot[f"n_{f}"] if tot[f"n_{f}"] else 0.0 for f in FIELDS},
            "field_scored": {f: tot[f"n_{f}"] for f in FIELDS},
        }
        (args.out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
        print(json.dumps(summary, indent=1))
    print(f"wrote {args.out.resolve()}")


if __name__ == "__main__":
    main()
