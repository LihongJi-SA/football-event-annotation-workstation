from __future__ import annotations

import re
from dataclasses import dataclass, replace

SECOND_HALF_START_MS = 45 * 60 * 1000

_CLOCK_RE = re.compile(r"^(?P<sign>-?)(?P<minutes>\d{1,4})(?:(?P<sep>[:.])(?P<seconds>\d{1,2}))?$")


def format_clock(ms: int) -> str:
    sign = "-" if ms < 0 else ""
    total_seconds = abs(int(ms)) // 1000
    minutes, seconds = divmod(total_seconds, 60)
    return f"{sign}{minutes:02d}:{seconds:02d}"


def format_clock_ms(ms: int) -> str:
    return format_clock(ms)


def format_legacy_clock(ms: int) -> str:
    if ms < 0:
        raise ValueError("Legacy CSV time must be non-negative")
    total_seconds = int(ms) // 1000
    minutes, seconds = divmod(total_seconds, 60)
    if seconds == 0:
        return str(minutes)
    seconds_text = f"{seconds:02d}".rstrip("0")
    return f"{minutes}.{seconds_text}"


def parse_clock(text: str) -> int:
    raw = text.strip()
    match = _CLOCK_RE.match(raw)
    if match is None:
        raise ValueError(f"Invalid clock value: {text!r}; expected MM:SS")
    minutes = int(match.group("minutes"))
    second_text = match.group("seconds")
    if second_text is None:
        seconds = 0
    elif match.group("sep") == ":":
        seconds = int(second_text)
    else:
        seconds = int(second_text.ljust(2, "0"))
    if seconds >= 60:
        raise ValueError(f"Invalid clock value: {text!r}; seconds must be below 60")
    total_ms = (minutes * 60 + seconds) * 1000
    if match.group("sign") == "-":
        total_ms = -total_ms
    return total_ms


@dataclass(frozen=True)
class HalfTimeline:
    half: int
    anchor_ms: int = 0

    def __post_init__(self) -> None:
        if self.half not in (1, 2):
            raise ValueError(f"half must be 1 or 2, got {self.half!r}")

    @classmethod
    def default_for_half(cls, half: int) -> HalfTimeline:
        anchor = SECOND_HALF_START_MS if half == 2 else 0
        return cls(half=half, anchor_ms=anchor)

    @classmethod
    def from_reference_offset(cls, half: int, offset_seconds: float) -> HalfTimeline:
        half_start_ms = SECOND_HALF_START_MS if half == 2 else 0
        return cls(half=half, anchor_ms=round(half_start_ms - offset_seconds * 1000))

    def with_anchor_ms(self, anchor_ms: int) -> HalfTimeline:
        return replace(self, anchor_ms=int(anchor_ms))

    def match_ms_from_elapsed_ms(self, elapsed_ms: int | float) -> int:
        return int(round(elapsed_ms)) + self.anchor_ms

    def elapsed_ms_from_match_ms(self, match_ms: int | float) -> int:
        return int(round(match_ms)) - self.anchor_ms

    def match_text_from_elapsed_ms(self, elapsed_ms: int | float) -> str:
        return format_clock(self.match_ms_from_elapsed_ms(elapsed_ms))
