from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

TEAM_IDS = ("1", "2")
PROJECT_DATA_DIRNAME = "data"


def _load_config(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


def _ancestor_roots(root: Path) -> list[Path]:
    ancestors = [root]
    current = root
    for _ in range(4):
        parent = current.parent
        if parent == current:
            break
        ancestors.append(parent)
        current = parent
    return ancestors


def find_project_config(project_root: str | Path) -> tuple[Path | None, dict]:
    root = Path(project_root)
    for ancestor in _ancestor_roots(root):
        candidates = (
            ancestor / PROJECT_DATA_DIRNAME / "config.json",
            ancestor / "config.json",
            ancestor / "input" / "config.json",
        )
        for candidate in candidates:
            if not candidate.is_file():
                continue
            data = _load_config(candidate)
            if data is not None:
                return candidate, data
    return None, {}


def team_names_from_config(config: dict) -> dict[str, str]:
    names = config.get("team_names")
    labels: dict[str, str] = {}
    for team_id in TEAM_IDS:
        title: object = None
        if isinstance(names, dict):
            title = names.get(team_id)
        if isinstance(title, str) and title.strip():
            labels[team_id] = title.strip()
        else:
            labels[team_id] = f"Team {team_id}"
    return labels


def project_team_names(project_root: str | Path) -> dict[str, str]:
    _, config = find_project_config(project_root)
    return team_names_from_config(config)


def editable_config_path(project_root: str | Path) -> Path:
    root = Path(project_root)
    found, _ = find_project_config(root)
    if found is not None:
        try:
            found.resolve().relative_to(root.resolve())
            return found
        except ValueError:
            pass
    structured = (root / "input").is_dir() and (root / "output").is_dir()
    if structured:
        return root / PROJECT_DATA_DIRNAME / "config.json"
    return root / "config.json"


def load_editable_config(project_root: str | Path) -> tuple[Path, dict]:
    path = editable_config_path(project_root)
    data = _load_config(path)
    return path, data if data is not None else {}


def save_project_config(path: str | Path, config: dict) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(config, ensure_ascii=False, indent=2) + "\n"
    handle, temp_name = tempfile.mkstemp(dir=str(target.parent), prefix=target.name, suffix=".tmp")
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, target)
    except Exception:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return str(target)
