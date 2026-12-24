from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

from app.annotation.event_model import EventRecord

OPERATION_CREATE = "create"
OPERATION_UPDATE = "update"
OPERATION_DELETE = "delete"
OPERATION_RESTORE = "restore"

EVENT_OPERATIONS = frozenset(
    {OPERATION_CREATE, OPERATION_UPDATE, OPERATION_DELETE, OPERATION_RESTORE}
)


class HistoryCorruptionError(ValueError):
    pass


def record_to_state(record: EventRecord) -> dict[str, Any]:
    return asdict(record)


def state_to_record(state: Any) -> EventRecord:
    if not isinstance(state, Mapping):
        raise HistoryCorruptionError("Stored event state must be an object")
    try:
        half = state["half"]
        match_time_ms = state["match_time_ms"]
        event_type = state["event_type"]
    except KeyError as exc:
        raise HistoryCorruptionError(f"Stored event state is missing {exc.args[0]!r}") from exc
    if half not in (1, 2):
        raise HistoryCorruptionError(f"Stored event half is invalid: {half!r}")
    if isinstance(match_time_ms, bool) or not isinstance(match_time_ms, int):
        raise HistoryCorruptionError("Stored event match_time_ms must be an integer")
    if not isinstance(event_type, str) or not event_type:
        raise HistoryCorruptionError("Stored event type must be non-empty text")
    extra = state.get("extra")
    if extra is not None and not isinstance(extra, dict):
        raise HistoryCorruptionError("Stored event extra state must be an object or null")
    snapshot = state.get("template_snapshot")
    if snapshot is not None and not isinstance(snapshot, dict):
        raise HistoryCorruptionError("Stored template snapshot must be an object or null")
    record_version = state.get("record_version", 1)
    if isinstance(record_version, bool) or not isinstance(record_version, int):
        raise HistoryCorruptionError("Stored record_version must be an integer")

    def optional_int(key: str) -> int | None:
        value = state.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise HistoryCorruptionError(f"Stored {key} must be an integer or null")
        return value

    def optional_float(key: str) -> float | None:
        value = state.get(key)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise HistoryCorruptionError(f"Stored {key} must be numeric or null")
        return None if value is None else float(value)

    def optional_str(key: str) -> str | None:
        value = state.get(key)
        if value is not None and not isinstance(value, str):
            raise HistoryCorruptionError(f"Stored {key} must be text or null")
        return value

    return EventRecord(
        id=optional_int("id"),
        project_id=optional_int("project_id"),
        half=half,
        match_time_ms=match_time_ms,
        event_type=event_type,
        team=optional_int("team"),
        from_player=optional_int("from_player"),
        from_x=optional_float("from_x"),
        from_y=optional_float("from_y"),
        to_player=optional_int("to_player"),
        to_x=optional_float("to_x"),
        to_y=optional_float("to_y"),
        score=optional_int("score"),
        video_elapsed_ms=optional_int("video_elapsed_ms"),
        frame_index=optional_int("frame_index"),
        video_pts=optional_int("video_pts"),
        video_time_base=optional_str("video_time_base"),
        extra=dict(extra) if extra is not None else None,
        template_version=optional_int("template_version"),
        template_snapshot=dict(snapshot) if snapshot is not None else None,
        record_version=record_version,
        created_at=optional_str("created_at"),
        updated_at=optional_str("updated_at"),
    )


@dataclass(frozen=True, slots=True)
class EventCommand:
    operation: str
    event_id: int | None
    before: EventRecord | None
    after: EventRecord | None

    def __post_init__(self) -> None:
        if self.operation not in EVENT_OPERATIONS:
            raise ValueError(f"Unknown history operation: {self.operation!r}")
        if self.operation == OPERATION_CREATE:
            if self.before is not None or self.after is None or self.after.id is None:
                raise ValueError("create command requires after state with an event id")
            self_id = self.after.id
        elif self.operation == OPERATION_UPDATE:
            if self.before is None or self.after is None:
                raise ValueError("update command requires before and after state")
            if self.before.id is None or self.before.id != self.after.id:
                raise ValueError("update command before/after must share a non-null id")
            self_id = self.after.id
        elif self.operation == OPERATION_DELETE:
            if self.before is None or self.before.id is None or self.after is not None:
                raise ValueError("delete command requires before state with an event id")
            self_id = self.before.id
        else:
            if self.before is not None or self.after is None or self.after.id is None:
                raise ValueError("restore command requires after state with an event id")
            self_id = self.after.id
        if self.event_id is not None and self.event_id != self_id:
            raise ValueError("command event_id does not match stored state")
        object.__setattr__(self, "event_id", self_id)

    def describe(self) -> str:
        if self.operation == OPERATION_CREATE:
            assert self.after is not None
            return f"create event #{self.event_id} ({self.after.event_type})"
        if self.operation == OPERATION_UPDATE:
            assert self.before is not None and self.after is not None
            return (
                f"update event #{self.event_id} "
                f"({self.before.event_type} → {self.after.event_type})"
            )
        if self.operation == OPERATION_DELETE:
            assert self.before is not None
            return f"delete event #{self.event_id} ({self.before.event_type})"
        assert self.after is not None
        return f"restore event #{self.event_id} ({self.after.event_type})"
