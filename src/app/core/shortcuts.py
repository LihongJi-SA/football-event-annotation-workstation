from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtGui import QKeySequence

LOGGER = logging.getLogger(__name__)
PORTABLE_TEXT = QKeySequence.SequenceFormat.PortableText
_DISPLAY_TOKENS = {
    "Right": "→",
    "Left": "←",
    "Up": "↑",
    "Down": "↓",
}


@dataclass(frozen=True)
class ShortcutSpec:
    key: str
    group: str
    label: str
    defaults: tuple[str, ...]


SHORTCUT_SPECS: tuple[ShortcutSpec, ...] = (
    ShortcutSpec("play_pause", "Playback", "Play / pause", ("Space",)),
    ShortcutSpec("jump_forward", "Playback", "Jump forward 1 second", ("Right",)),
    ShortcutSpec("jump_backward", "Playback", "Jump backward 1 second", ("Left",)),
    ShortcutSpec("previous_frame", "Playback", "Previous frame", ("Up",)),
    ShortcutSpec("next_frame", "Playback", "Next frame", ("Down",)),
    ShortcutSpec("sync_editor_time", "Playback", "Align editor time to video", ("G",)),
    ShortcutSpec("save_event", "Events", "Save event", ("Ctrl+S",)),
    ShortcutSpec("delete_event", "Events", "Delete event", ("Ctrl+D",)),
    ShortcutSpec("new_event", "Events", "New event", ("Ctrl+N",)),
    ShortcutSpec("undo", "Events", "Undo", ("Ctrl+Z",)),
    ShortcutSpec("redo", "Events", "Redo", ("Ctrl+Y", "Ctrl+Shift+Z")),
    ShortcutSpec("history", "Events", "History...", ("Ctrl+H",)),
    ShortcutSpec("templates", "Events", "Templates...", ("Ctrl+T",)),
    ShortcutSpec("new_project", "Project and files", "New project...", ("Ctrl+Shift+N",)),
    ShortcutSpec("open_project", "Project and files", "Open project...", ("Ctrl+Shift+O",)),
    ShortcutSpec("open_video", "Project and files", "Open video...", ("Ctrl+O",)),
    ShortcutSpec("load_detections", "Project and files", "Load detections...", ("Ctrl+Shift+D",)),
    ShortcutSpec("import_events", "Project and files", "Import events CSV...", ("Ctrl+I",)),
    ShortcutSpec("export_events", "Project and files", "Export events CSV...", ("Ctrl+E",)),
    ShortcutSpec("export_json", "Project and files", "Export events JSON...", ("Ctrl+Shift+E",)),
    ShortcutSpec("backup", "Project and files", "Backup project...", ("Ctrl+B",)),
    ShortcutSpec("shortcuts", "Project and files", "Keyboard shortcuts", ("F1",)),
)

SHORTCUT_SPEC_BY_KEY: dict[str, ShortcutSpec] = {spec.key: spec for spec in SHORTCUT_SPECS}
PLAYBACK_SHORTCUT_KEYS: tuple[str, ...] = (
    "play_pause",
    "jump_forward",
    "jump_backward",
    "previous_frame",
    "next_frame",
    "sync_editor_time",
)
ACTION_SHORTCUT_KEYS: tuple[str, ...] = tuple(
    spec.key for spec in SHORTCUT_SPECS if spec.key not in PLAYBACK_SHORTCUT_KEYS
)


def default_bindings() -> dict[str, tuple[str, ...]]:
    return {spec.key: spec.defaults for spec in SHORTCUT_SPECS}


DEFAULT_BINDINGS: dict[str, tuple[str, ...]] = default_bindings()


def canonical_sequence(text: str) -> str:
    if not isinstance(text, str):
        return ""
    sequence = QKeySequence(text)
    if sequence.isEmpty() or sequence.count() != 1:
        return ""
    return sequence.toString(PORTABLE_TEXT)


def display_sequence(sequence: str) -> str:
    if not sequence:
        return ""
    canonical = canonical_sequence(sequence)
    if not canonical:
        return sequence
    tokens = canonical.split("+")
    return "+".join(_DISPLAY_TOKENS.get(token, token) for token in tokens)


def display_sequences(sequences: tuple[str, ...] | list[str]) -> str:
    return " / ".join(display_sequence(sequence) for sequence in sequences if sequence)


SHORTCUT_GROUPS: tuple[tuple[str, tuple[tuple[str, str], ...]], ...] = tuple(
    (
        group,
        tuple(
            (display_sequences(spec.defaults), spec.label)
            for spec in SHORTCUT_SPECS
            if spec.group == group
        ),
    )
    for group in tuple(dict.fromkeys(spec.group for spec in SHORTCUT_SPECS))
)


def normalize_bindings(raw: object) -> dict[str, tuple[str, ...]]:
    result = default_bindings()
    if not isinstance(raw, dict):
        return result
    for spec in SHORTCUT_SPECS:
        value = raw.get(spec.key)
        if isinstance(value, str):
            items = [value]
        elif isinstance(value, (list, tuple)):
            items = value
        else:
            continue
        canonical: list[str] = []
        valid = True
        for item in items:
            if not isinstance(item, str):
                valid = False
                break
            sequence = canonical_sequence(item)
            if not sequence:
                valid = False
                break
            if sequence not in canonical:
                canonical.append(sequence)
        if valid:
            result[spec.key] = tuple(canonical)
    return result


def validate_shortcut_bindings(bindings: dict[str, tuple[str, ...]]) -> str | None:
    seen: dict[str, ShortcutSpec] = {}
    for spec in SHORTCUT_SPECS:
        sequences = bindings.get(spec.key, ())
        local: set[str] = set()
        for sequence in sequences:
            canonical = canonical_sequence(sequence)
            if not canonical:
                return f"Invalid shortcut for {spec.label}."
            if canonical in local:
                return f"Shortcut {display_sequence(canonical)} is repeated for {spec.label}."
            local.add(canonical)
            previous = seen.get(canonical)
            if previous is not None and previous.key != spec.key:
                return (
                    f"Shortcut {display_sequence(canonical)} is assigned to both "
                    f"{previous.label} and {spec.label}."
                )
            seen[canonical] = spec
    return None


def load_shortcut_bindings(path: str | Path | None) -> dict[str, tuple[str, ...]]:
    if path is None:
        return default_bindings()
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default_bindings()
    if not isinstance(payload, dict) or payload.get("version") != 1:
        LOGGER.warning("Ignoring shortcut configuration in %s", source)
        return default_bindings()
    raw = payload.get("shortcuts")
    if not isinstance(raw, dict):
        LOGGER.warning("Ignoring shortcut configuration in %s", source)
        return default_bindings()
    bindings = normalize_bindings(raw)
    if validate_shortcut_bindings(bindings) is not None:
        LOGGER.warning("Ignoring conflicting shortcut configuration in %s", source)
        return default_bindings()
    return bindings


def save_shortcut_bindings(path: str | Path, bindings: dict[str, tuple[str, ...]]) -> None:
    source = Path(path)
    source.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "shortcuts": {spec.key: list(bindings.get(spec.key, ())) for spec in SHORTCUT_SPECS},
    }
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    temp_path = source.with_name(source.name + ".tmp")
    try:
        temp_path.write_text(text, encoding="utf-8")
        os.replace(temp_path, source)
    except OSError:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def playback_shortcut_map(bindings: dict[str, tuple[str, ...]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for key in PLAYBACK_SHORTCUT_KEYS:
        for sequence in bindings.get(key, ()):
            canonical = canonical_sequence(sequence)
            if canonical:
                mapping[canonical] = key
    return mapping
