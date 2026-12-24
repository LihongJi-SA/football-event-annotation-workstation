from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

MATCH_LIBRARY_SETTINGS_VERSION = 1


def load_match_library_root(path: str | Path | None, default: str | Path) -> Path:
    fallback = Path(default)
    if path is None:
        return fallback
    source = Path(path)
    if not source.is_file():
        return fallback
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return fallback
    if not isinstance(payload, dict) or payload.get("version") != MATCH_LIBRARY_SETTINGS_VERSION:
        return fallback
    value = payload.get("match_library_root")
    if not isinstance(value, str) or not value.strip():
        return fallback
    return Path(value.strip())


def save_match_library_root(path: str | Path, root: str | Path) -> None:
    source = Path(path)
    source.parent.mkdir(parents=True, exist_ok=True)
    payload = (
        json.dumps(
            {
                "version": MATCH_LIBRARY_SETTINGS_VERSION,
                "match_library_root": str(Path(root)),
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    handle, temp_name = tempfile.mkstemp(
        prefix=".match_library.",
        suffix=".tmp",
        dir=source.parent,
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as writer:
            writer.write(payload)
        os.replace(temp_path, source)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
