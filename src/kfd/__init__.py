from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GENERATOR_DIR = REPO_ROOT / "third_party" / "killfeed_generator"
ASSETS_DIR = GENERATOR_DIR / "assets"
DEFAULT_WEIGHTS = Path("runs/runC_rare_ft/weights/best.pt")  # relative to the repo root (where the CLIs run)
