from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = PACKAGE_ROOT.parent
REPO_ROOT = SOURCE_ROOT.parent
WEIGHTS_DIR = PACKAGE_ROOT / "weights"
