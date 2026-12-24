from __future__ import annotations

from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[3]
CONFIG_DIR = APP_ROOT / "config"
DOCS_DIR = APP_ROOT / "docs"
DEFAULT_DATA_DIR = APP_ROOT / "data"
SHORTCUTS_PATH = DEFAULT_DATA_DIR / "shortcuts.json"
ASSETS_DIR = APP_ROOT / "assets"
APP_ICON_PATH = ASSETS_DIR / "app_icon.ico"
MATCH_LIBRARY_SETTINGS_PATH = DEFAULT_DATA_DIR / "match_queue_library.json"
