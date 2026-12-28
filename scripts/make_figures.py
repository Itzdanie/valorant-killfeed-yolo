"""Result figures: run comparison, training curves, confusion matrix, pipeline.

    python scripts/make_figures.py
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from kfd.classes import ASSET_PREFIXES, CLASS_NAMES, read_yolo_labels, short_name  # noqa: E402
from kfd.frames import CANON_H, CANON_W  # noqa: E402
from kfd.model import load_yolo  # noqa: E402

BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00a888"   # categorical slots 1-3: Runs A, B, C
RUN_STYLE = {"A": (BLUE, "Run A (synthetic only)"), "B": (ORANGE, "Run B (+ real fine-tune)"),
             "C": (GREEN, "Run C (+ rare rows)")}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 12})


def short(c: str) -> str:
    return short_name(c, prefixes=ASSET_PREFIXES)


def read_results(path: Path) -> dict[str, np.ndarray]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    return {k.strip(): np.array([float(r[k]) for r in rows]) for k in rows[0]}


def bar_group(ax, labels, series: dict[str, list[float]], title, missing=()):
    """Grouped bars; series maps run letter -> values; missing holds (run, index) pairs drawn as 'no class'."""
    x = np.arange(len(labels))
    w = 0.8 / len(series)
    for k, (run, vals) in enumerate(series.items()):
        col, name = RUN_STYLE[run]
        bars = ax.bar(x + (k - (len(series) - 1) / 2) * w, vals, w - 0.03, color=col, label=name, zorder=2)
        for i, (r, v) in enumerate(zip(bars, vals)):
            txt = "no class" if (run, i) in missing else f"{v:.2f}"
            ax.text(r.get_x() + r.get_width() / 2, v + 0.015, txt, ha="center", va="bottom", fontsize=8,
                    color=INK2 if txt == "no class" else INK, rotation=90 if txt == "no class" else 0)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1.15)
    ax.set_yticks([0, .25, .5, .75, 1])
    ax.grid(axis="y", color=GRID, zorder=0)
    ax.set_title(title, loc="left")


def fig_runs(metrics: dict, rare: dict, events: dict[str, dict], out: Path) -> None:
    runs = {"A": metrics["runA_synth"], "B": metrics["runB_real_ft"], "C": metrics["runC_rare_ft"]}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.4), gridspec_kw={"width_ratios": [1, 1.25]})
    bar_group(ax1, ["mAP50", "mAP50-95", "event recall", "events fully\ncorrect"],
              {k: [m["map50"], m["map"], events[k]["recall"], events[k]["exact_recall"]] for k, m in runs.items()},
              "Real test set: detection and events")
    cls = ["ability_blade_storm", "ability_headhunter", "ability_hunters_fury", "ability_overdrive",
           "ability_shock_dart", "special_spike"]
    n = rare["instances"]
    bar_group(ax2, [f"{short(c).replace('_', ' ')}\n(n={n.get(c, 0)})" for c in cls],
              {k: [rare[r]["per_class"].get(c, {}).get("r", 0.0) for c in cls]
               for k, r in (("B", "runB_real_ft"), ("C", "runC_rare_ft"))},
              "Rare-row test set: recall on ability and spike kills")
    ax1.legend(frameon=False, loc="lower left", fontsize=9)
    ax2.legend(frameon=False, loc="upper right", fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_curves(results: dict[str, dict], out: Path) -> None:
    titles = {"A": "Run A: synthetic train, synthetic val", "B": "Run B: real fine-tune, real val",
              "C": "Run C: + rare rows, real val"}
    fig, axes = plt.subplots(1, len(results), figsize=(5.5 * len(results), 3.8))
    for ax, (run, res) in zip(axes, results.items()):
        col = RUN_STYLE[run][0]
        ep = res["epoch"]
        ax.plot(ep, res["metrics/mAP50(B)"], color=col, lw=2, label="mAP50")
        ax.plot(ep, res["metrics/mAP50-95(B)"], color=col, lw=2, ls="--", label="mAP50-95")
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 1)
        ax.grid(axis="y", color=GRID)
        ax.set_title(titles[run], loc="left")
        ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i)


def fig_confusion(weights: Path, data: Path, out: Path, title: str, conf: float = 0.25) -> None:
    model = load_yolo(weights)
    pairs = []  # (gt class or None, pred class or None)
    W, H = CANON_W, CANON_H
    for img in sorted((data / "images" / "test").glob("*.png")):
        gt = []
        for c, cx, cy, w, h in read_yolo_labels(data / "labels" / "test" / f"{img.stem}.txt"):
            cx, cy, w, h = cx * W, cy * H, w * W, h * H
            gt.append((CLASS_NAMES[c], (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)))
        r = model.predict(str(img), imgsz=1024, conf=conf, agnostic_nms=True, verbose=False)[0]
        pr = [(CLASS_NAMES[int(c)], b) for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist())]
        cands = sorted(((_iou(gb, pb), i, j) for i, (_, gb) in enumerate(gt) for j, (_, pb) in enumerate(pr)),
                       reverse=True)
        ug, up = set(), set()
        for v, i, j in cands:
            if v >= 0.5 and i not in ug and j not in up:
                ug.add(i)
                up.add(j)
                pairs.append((gt[i][0], pr[j][0]))
        pairs += [(gt[i][0], None) for i in range(len(gt)) if i not in ug]
        pairs += [(None, pr[j][0]) for j in range(len(pr)) if j not in up]
    names = sorted({c for p in pairs for c in p if c}, key=CLASS_NAMES.index) + ["background"]
    idx = {n: k for k, n in enumerate(names)}
    M = np.zeros((len(names), len(names)))
    for g, p in pairs:
        M[idx[g or "background"], idx[p or "background"]] += 1
    rows = M.sum(1, keepdims=True)
    N = np.divide(M, rows, out=np.zeros_like(M), where=rows > 0)
    fig, ax = plt.subplots(figsize=(12, 11))
    ax.imshow(N, cmap="Blues", vmin=0, vmax=1)
    lab = [short(n) for n in names]
    ax.set_xticks(range(len(names)), lab, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), lab, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true (hand label)")
    ax.spines[:].set_visible(False)
    for i in range(len(names)):
        for j in range(len(names)):
            if M[i, j] and i != j:
                ax.text(j, i, int(M[i, j]), ha="center", va="center", fontsize=6, color="white" if N[i, j] > 0.5 else INK)
    ax.set_title(title, loc="left")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def fig_pipeline(out: Path) -> None:
    steps = [
        ("Kill-feed generator\n(fork, emits boxes)", 0), ("Compositor\nrows on empty-feed\nreal frames", 0),
        ("Synthetic set\n5,000 images, 90 classes", 0), ("Run A\nYOLO26n, synthetic", 0),
        ("Medal clips\n(1 fps frames)", 1), ("Pre-label real\nfeed crops (Run A)", 1),
        ("Hand-corrected real set\n(601 frames, incl.\nmined rare rows)", 1), ("Runs B, C (91 classes)\nfine-tune + synthetic\nreplay", 1),
        ("Detections\nper frame", 2), ("Rows: killer,\nweapon, victim, flags", 2),
        ("Track across frames\n+ team colours", 2), ("Kill / revive /\nteam-kill events", 2),
    ]
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 4)
    ax.set_ylim(-0.2, 3)
    ax.axis("off")
    cols = {0: BLUE, 1: ORANGE, 2: GREEN}
    titles = {0: "synthetic data", 1: "real data", 2: "inference"}
    pos = {}
    for k, (text, lane) in enumerate(steps):
        x = (k % 4) + 0.08
        y = 2.2 - lane * 1.05
        pos[k] = (x, y)
        ax.add_patch(FancyBboxPatch((x, y), 0.82, 0.62, boxstyle="round,pad=0.02,rounding_size=0.06",
                                    fc="white", ec=cols[lane], lw=2))
        ax.text(x + 0.41, y + 0.31, text, ha="center", va="center", fontsize=9.5, color=INK)
        if k % 4:
            ax.annotate("", xy=(x - 0.01, y + 0.31), xytext=(x - 0.17, y + 0.31),
                        arrowprops=dict(arrowstyle="->", color=INK2, lw=1.5))
    for lane in range(3):
        ax.text(0.08, 2.2 - lane * 1.05 + 0.68, titles[lane], fontsize=10, color=cols[lane], weight="bold")
    for a, b in ((3, 5), (3, 7), (7, 8)):  # Run A -> pre-labels, Run A -> Run B init, Run C -> inference
        (xa, ya), (xb, yb) = pos[a], pos[b]
        ax.annotate("", xy=(xb + 0.41, yb + 0.64), xytext=(xa + 0.41, ya - 0.02),
                    arrowprops=dict(arrowstyle="->", color=INK2, lw=1.5))
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metrics", type=Path, default=Path("deliverables/test_metrics_abc.json"))
    ap.add_argument("--rare-metrics", type=Path, default=Path("deliverables/rare_test_metrics_bc.json"))
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--data", type=Path, default=Path("data/real_v1"))
    ap.add_argument("--out", type=Path, default=Path("deliverables/figures"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    names = {"A": "runA_synth", "B": "runB_real_ft", "C": "runC_rare_ft"}
    events = {k: json.loads((args.runs / f"events_{n}" / "summary.json").read_text()) for k, n in names.items()}
    fig_runs(json.loads(args.metrics.read_text()), json.loads(args.rare_metrics.read_text()), events,
             args.out / "run_comparison.png")
    fig_curves({k: read_results(args.runs / n / "results.csv") for k, n in names.items()},
               args.out / "training_curves.png")
    fig_confusion(args.runs / names["C"] / "weights" / "best.pt", args.data, args.out / "confusion_runC_test.png",
                  "Run C on the real test set: confusion (row-normalised; off-diagonal counts shown)")
    fig_pipeline(args.out / "pipeline.png")
    for n in ("run_comparison", "training_curves", "confusion_runC_test", "pipeline"):
        print(f"wrote {(args.out / f'{n}.png').resolve()}")


if __name__ == "__main__":
    main()
