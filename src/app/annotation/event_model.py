from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

SCHEMA_FIELD_ATTRS: dict[str, str] = {
    "half": "half",
    "frame": "frame_index",
    "time": "match_time_ms",
    "team": "team",
    "from": "from_player",
    "from_x": "from_x",
    "from_y": "from_y",
    "to": "to_player",
    "to_x": "to_x",
    "to_y": "to_y",
    "event": "event_type",
    "score": "score",
    "extra": "extra",
}

COORDINATE_COMPONENT_ATTRS: dict[str, tuple[str, str]] = {
    "from_coordinates": ("from_x", "from_y"),
    "to_coordinates": ("to_x", "to_y"),
    "goalkeeper_coordinates": ("goalkeeper_x", "goalkeeper_y"),
}

_CANONICAL_COMPONENT_ATTRS = frozenset(
    attr for pair in COORDINATE_COMPONENT_ATTRS.values() for attr in pair
) - {"goalkeeper_x", "goalkeeper_y"}


@dataclass(frozen=True, slots=True)
class EventRecord:
    half: int | None
    match_time_ms: int | None
    event_type: str
    team: int | None = None
    from_player: int | None = None
    from_x: float | None = None
    from_y: float | None = None
    to_player: int | None = None
    to_x: float | None = None
    to_y: float | None = None
    score: int | None = None
    video_elapsed_ms: int | None = None
    frame_index: int | None = None
    video_pts: int | None = None
    video_time_base: str | None = None
    extra: dict[str, Any] | None = None
    template_version: int | None = None
    template_snapshot: dict[str, Any] | None = None
    id: int | None = None
    project_id: int | None = None
    record_version: int = 1
    created_at: str | None = None
    updated_at: str | None = None

    def _component_value(self, attr: str) -> Any:
        if attr in _CANONICAL_COMPONENT_ATTRS:
            return getattr(self, attr)
        if not isinstance(self.extra, Mapping):
            return None
        return self.extra.get(attr)

    def get_value(self, name: str) -> Any:
        if name in COORDINATE_COMPONENT_ATTRS:
            x_attr, y_attr = COORDINATE_COMPONENT_ATTRS[name]
            x_value = self._component_value(x_attr)
            y_value = self._component_value(y_attr)
            if x_value is None and y_value is None:
                return None
            return (x_value, y_value)
        if name == "extra":
            return self.extra
        attr = SCHEMA_FIELD_ATTRS.get(name)
        if attr is None:
            if not isinstance(self.extra, Mapping):
                return None
            return self.extra.get(name)
        return getattr(self, attr)

    def set_values(self, values: Mapping[str, Any]) -> EventRecord:
        changes: dict[str, Any] = {}
        extra: dict[str, Any] | None = dict(self.extra) if isinstance(self.extra, Mapping) else None
        extra_changed = False
        for name, value in values.items():
            if name in COORDINATE_COMPONENT_ATTRS:
                x_attr, y_attr = COORDINATE_COMPONENT_ATTRS[name]
                if value is None:
                    pair_values: tuple[Any, Any] = (None, None)
                elif not isinstance(value, (tuple, list)) or len(value) != 2:
                    raise ValueError(f"{name} must be a pair of (x, y) coordinates")
                else:
                    pair_values = (value[0], value[1])
                if x_attr in _CANONICAL_COMPONENT_ATTRS:
                    changes[x_attr] = None if pair_values[0] is None else float(pair_values[0])
                    changes[y_attr] = None if pair_values[1] is None else float(pair_values[1])
                else:
                    if extra is None:
                        extra = {}
                    resolved = (
                        None if pair_values[0] is None else float(pair_values[0]),
                        None if pair_values[1] is None else float(pair_values[1]),
                    )
                    for key, component in zip((x_attr, y_attr), resolved, strict=False):
                        if component is None:
                            extra.pop(key, None)
                        else:
                            extra[key] = component
                    extra_changed = True
            elif name == "time":
                if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                    raise ValueError("time must be integer milliseconds")
                changes["match_time_ms"] = value
            elif name == "event":
                changes["event_type"] = value
            elif name == "extra":
                extra = None if value is None else dict(value)
                extra_changed = True
            else:
                attr = SCHEMA_FIELD_ATTRS.get(name)
                if attr is None:
                    if extra is None:
                        extra = {}
                    if value is None:
                        extra.pop(name, None)
                    else:
                        extra[name] = value
                    extra_changed = True
                    continue
                changes[attr] = value
        if extra_changed:
            changes["extra"] = extra or None
        return replace(self, **changes)

    def with_metadata(self, **changes: Any) -> EventRecord:
        return replace(self, **changes)

    def has_partial_coordinates(self) -> list[str]:
        partial: list[str] = []
        for name, (x_attr, y_attr) in COORDINATE_COMPONENT_ATTRS.items():
            x_value = self._component_value(x_attr)
            y_value = self._component_value(y_attr)
            if (x_value is None) != (y_value is None):
                partial.append(name)
        return partial

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "project_id": self.project_id,
            "half": self.half,
            "time_ms": self.match_time_ms,
            "event": self.event_type,
            "team": self.team,
            "from": self.from_player,
            "from_x": self.from_x,
            "from_y": self.from_y,
            "to": self.to_player,
            "to_x": self.to_x,
            "to_y": self.to_y,
            "score": self.score,
            "video_elapsed_ms": self.video_elapsed_ms,
            "frame_index": self.frame_index,
            "video_pts": self.video_pts,
            "video_time_base": self.video_time_base,
            "extra": self.extra,
            "template_version": self.template_version,
            "template_snapshot": self.template_snapshot,
            "record_version": self.record_version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> EventRecord:
        extra = data.get("extra")
        snapshot = data.get("template_snapshot")
        if isinstance(snapshot, str):
            snapshot = json.loads(snapshot)
        return cls(
            id=data.get("id"),
            project_id=data.get("project_id"),
            half=data.get("half"),
            match_time_ms=data.get("time_ms", data.get("match_time_ms")),
            event_type=data.get("event", data.get("event_type")),
            team=data.get("team"),
            from_player=data.get("from", data.get("from_player")),
            from_x=data.get("from_x"),
            from_y=data.get("from_y"),
            to_player=data.get("to", data.get("to_player")),
            to_x=data.get("to_x"),
            to_y=data.get("to_y"),
            score=data.get("score"),
            video_elapsed_ms=data.get("video_elapsed_ms"),
            frame_index=data.get("frame_index"),
            video_pts=data.get("video_pts"),
            video_time_base=data.get("video_time_base"),
            extra=dict(extra) if extra is not None else None,
            template_version=data.get("template_version"),
            template_snapshot=dict(snapshot) if snapshot is not None else None,
            record_version=data.get("record_version", 1),
            created_at=data.get("created_at"),
            updated_at=data.get("updated_at"),
        )
