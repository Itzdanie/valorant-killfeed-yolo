"""Weights are untrusted input: every model-loading entry point must refuse a .pt that carries pickled code.

Ultralytics reads its safe-load switch once, at import, so the end-to-end checks run in fresh interpreters.
"""

import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from kfd.frames import CANON_H, CANON_W

ROOT = Path(__file__).parents[1]
LOADER = ROOT / "src" / "kfd" / "model.py"
SOURCES = [*ROOT.glob("*.py"), *(p for d in ("scripts", "src", "third_party") for p in (ROOT / d).rglob("*.py"))]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
REFUSED = "references types outside the supported Ultralytics checkpoint format"


def run(cwd, *argv):
    env = {k: v for k, v in os.environ.items() if k not in ("ULTRALYTICS_SAFE_LOAD", "TORCH_FORCE_WEIGHTS_ONLY_LOAD")}
    env.update(YOLO_OFFLINE="1", PYTHONPATH=str(ROOT / "src"), PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, *map(str, argv)], cwd=cwd, env=env, capture_output=True, text=True,
                          encoding="utf-8", timeout=300)


class Payload:
    def __init__(self, marker):
        self.marker = str(marker)

    def __reduce__(self):
        return os.mkdir, (self.marker,)


@pytest.fixture
def evil(tmp_path):
    """(weights, marker): unpickling the weights creates the marker folder. Laid out as a run folder."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    weights, marker = tmp_path / "run" / "weights" / "best.pt", tmp_path / "PWNED"
    weights.parent.mkdir(parents=True)
    torch.save({"model": Payload(marker)}, weights)
    return weights, marker


def assert_refused(proc, marker):
    assert not marker.exists(), "the payload in the checkpoint was executed"
    assert proc.returncode != 0
    assert REFUSED in proc.stderr, proc.stderr


def entry_point_args(name, weights, tmp):
    """Command line that takes one entry point as far as loading its weights."""
    script = ROOT / name if name == "demo.py" else ROOT / "scripts" / name
    if name == "demo.py":
        Image.fromarray(np.zeros((CANON_H, CANON_W, 3), np.uint8)).save(tmp / "crop.png")
        return [script, "--image", "crop.png", "--crop-done", "--weights", weights]
    if name == "log_events.py":
        return [script, "--clips", tmp, "--weights", weights]
    if name == "eval_detection.py":
        return [script, "--runs", weights.parents[1]]
    if name == "make_figures.py":  # main() draws every other figure first, so call the one that loads weights
        code = ("import sys; from pathlib import Path; sys.path.insert(0, sys.argv[1]); import make_figures; "
                "make_figures.fig_confusion(Path(sys.argv[2]), Path('data'), Path('out.png'), 'title')")
        return ["-c", code, script.parent, weights]
    if name == "mine_rare.py":
        (tmp / "index.csv").write_text("clip_id,width,height\n", encoding="utf-8")
        (tmp / "pools.json").write_text('{"pools": {}}', encoding="utf-8")
        return [script, "--index", "index.csv", "--pools", "pools.json", "--weights", weights]
    return [script, "--weights", weights]  # export_prelabels.py, eval_events.py


@pytest.mark.parametrize("name", ["demo.py", "log_events.py", "export_prelabels.py", "eval_events.py",
                                  "eval_detection.py", "make_figures.py", "mine_rare.py"])
def test_entry_point_refuses_malicious_weights(name, evil, tmp_path):
    weights, marker = evil
    assert_refused(run(tmp_path, *entry_point_args(name, weights, tmp_path)), marker)


@pytest.mark.parametrize("already_imported", ["", "import ultralytics; ", "from ultralytics import YOLO; YOLO; "])
def test_loader_refuses_malicious_weights(already_imported, evil, tmp_path):
    weights, marker = evil
    code = already_imported + "import sys; from kfd.model import load_yolo; load_yolo(sys.argv[1])"
    assert_refused(run(tmp_path, "-c", code, weights), marker)


def test_loader_accepts_a_real_checkpoint(tmp_path):
    pytest.importorskip("ultralytics")
    code = ("from ultralytics import YOLO; YOLO('yolo26n.yaml').save('ok.pt'); "
            "from kfd.model import load_yolo; m = load_yolo('ok.pt'); print(m.task, len(m.names))")
    proc = run(tmp_path, "-c", code)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.split()[-2:] == ["detect", "80"]


def test_loader_fails_closed_without_safe_load_support(evil, tmp_path):
    """On torch < 2.6 Ultralytics quietly goes back to the unsafe load; the loader must not."""
    weights, marker = evil
    code = ("import sys, torch; del torch.serialization.get_unsafe_globals_in_checkpoint; "
            "from kfd.model import load_yolo; load_yolo(sys.argv[1])")
    proc = run(tmp_path, "-c", code, weights)
    assert not marker.exists(), "the payload in the checkpoint was executed"
    assert proc.returncode != 0
    assert "safe loading" in proc.stderr, proc.stderr


def test_only_the_loader_imports_ultralytics_or_torch():
    """A new script has to go through kfd.model.load_yolo instead of calling YOLO(...) or torch.load itself."""
    bad = []
    for path in SOURCES:
        if path == LOADER:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            mods = ([a.name for a in node.names] if isinstance(node, ast.Import)
                    else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            if any(m.split(".")[0] in ("ultralytics", "torch") for m in mods):
                bad.append(f"{path.relative_to(ROOT)}:{node.lineno}")
    assert SOURCES and not bad, f"load weights with kfd.model.load_yolo: {bad}"


def code_cells(notebook):
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    return ["".join(c["source"]) for c in cells if c["cell_type"] == "code"]


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_enables_safe_load_before_first_import(notebook):
    lines = "\n".join(code_cells(notebook)).splitlines()
    imports = [i for i, l in enumerate(lines) if re.match(r"\s*(import|from)\s+(ultralytics|torch)\b", l)]
    switch = [i for i, l in enumerate(lines)
              if re.match(r"""os\.environ\[['"]ULTRALYTICS_SAFE_LOAD['"]\]\s*=\s*['"]1['"]""", l)]
    assert not imports or (switch and switch[0] < imports[0])


def test_notebook_setup_cell_refuses_malicious_weights(evil, tmp_path):
    weights, marker = evil
    setup = next(c for c in code_cells(ROOT / "notebooks" / "train_colab.ipynb") if "import ultralytics" in c)
    # Shell lines and the hardware report are not Python / not needed here.
    setup = "\n".join(l for l in setup.splitlines() if not l.startswith(("!", "ultralytics.checks")))
    code = f"{setup}\nimport sys\nfrom ultralytics import YOLO\nYOLO(sys.argv[1])"
    assert_refused(run(tmp_path, "-c", code, weights), marker)
