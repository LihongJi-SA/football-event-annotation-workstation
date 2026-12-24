from __future__ import annotations

import pytest

from app.video.time_mapping import (
    HalfTimeline,
    format_clock,
    format_legacy_clock,
    parse_clock,
)


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        (0, "00:00"),
        (999, "00:00"),
        (1000, "00:01"),
        (920_000, "15:20"),
        (45 * 60 * 1000, "45:00"),
        (45 * 60 * 1000 + 8000, "45:08"),
        (97 * 60 * 1000 + 49_000, "97:49"),
        (-3000, "-00:03"),
        (-1500, "-00:01"),
    ],
)
def test_format_clock(ms: int, expected: str) -> None:
    assert format_clock(ms) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("00:00", 0),
        ("15:20", 920_000),
        ("45:08", 45 * 60 * 1000 + 8000),
        ("97:49", 97 * 60 * 1000 + 49_000),
        ("5:2", 5 * 60 * 1000 + 2000),
        (" 07:05 ", 7 * 60 * 1000 + 5000),
        ("-00:03", -3000),
        ("15.2", 920_000),
        ("45.08", 45 * 60 * 1000 + 8000),
        ("23.15", 23 * 60 * 1000 + 15_000),
        ("25.02", 25 * 60 * 1000 + 2000),
        ("45", 45 * 60 * 1000),
        ("97", 97 * 60 * 1000),
    ],
)
def test_parse_clock_formats(text: str, expected: int) -> None:
    assert parse_clock(text) == expected


@pytest.mark.parametrize("text", ["", "abc", "12:60", "15.60", "-", "1:2:3", "1:234", "1..2"])
def test_parse_clock_rejects_invalid(text: str) -> None:
    with pytest.raises(ValueError):
        parse_clock(text)


def test_half_timeline_defaults_and_mapping() -> None:
    first = HalfTimeline.default_for_half(1)
    second = HalfTimeline.default_for_half(2)
    assert first.anchor_ms == 0
    assert second.anchor_ms == 45 * 60 * 1000

    assert first.match_ms_from_elapsed_ms(12_000) == 12_000
    assert first.elapsed_ms_from_match_ms(12_000) == 12_000
    assert first.match_text_from_elapsed_ms(65_000) == "01:05"

    assert second.match_ms_from_elapsed_ms(0) == 45 * 60 * 1000
    assert second.match_text_from_elapsed_ms(0) == "45:00"
    assert second.match_ms_from_elapsed_ms(112_500) == 45 * 60 * 1000 + 112_500
    assert second.match_text_from_elapsed_ms(112_500) == "46:52"
    assert second.elapsed_ms_from_match_ms(45 * 60 * 1000 + 5000) == 5000
    assert second.elapsed_ms_from_match_ms(0) == -45 * 60 * 1000


def test_half_timeline_roundtrip_and_anchor_changes() -> None:
    timeline = HalfTimeline(half=1, anchor_ms=-3000)
    for elapsed_ms in (0, 500, 1_000_000, 2_500_123):
        match_ms = timeline.match_ms_from_elapsed_ms(elapsed_ms)
        assert timeline.elapsed_ms_from_match_ms(match_ms) == elapsed_ms
    assert timeline.match_text_from_elapsed_ms(0) == "-00:03"
    assert timeline.match_text_from_elapsed_ms(3000) == "00:00"

    changed = timeline.with_anchor_ms(10_000)
    assert changed.anchor_ms == 10_000
    assert timeline.anchor_ms == -3000


def test_half_timeline_from_reference_offset() -> None:
    first = HalfTimeline.from_reference_offset(1, 3.0)
    assert first.half == 1
    assert first.anchor_ms == -3000

    second = HalfTimeline.from_reference_offset(2, -12.0)
    assert second.half == 2
    assert second.anchor_ms == 45 * 60 * 1000 + 12_000


def test_half_timeline_rejects_bad_half() -> None:
    with pytest.raises(ValueError):
        HalfTimeline(half=0)
    with pytest.raises(ValueError):
        HalfTimeline(half=3)


def test_format_clock_roundtrip_for_whole_seconds() -> None:
    for ms in (0, 1000, 59_000, 60_000, 45 * 60 * 1000, 97 * 60 * 1000 + 49_000):
        assert parse_clock(format_clock(ms)) == ms


@pytest.mark.parametrize(
    ("ms", "expected"),
    [
        (0, "0"),
        (920_000, "15.2"),
        (45 * 60 * 1000, "45"),
        (45 * 60 * 1000 + 8000, "45.08"),
        (23 * 60 * 1000 + 15_000, "23.15"),
        (97 * 60 * 1000 + 49_000, "97.49"),
        (97 * 60 * 1000 + 40_000, "97.4"),
        (15 * 60 * 1000 + 20_999, "15.2"),
    ],
)
def test_format_legacy_clock(ms: int, expected: str) -> None:
    assert format_legacy_clock(ms) == expected


def test_format_legacy_clock_roundtrips_through_parse_clock() -> None:
    for ms in (0, 60_000, 920_000, 45 * 60 * 1000 + 8000, 97 * 60 * 1000 + 49_000):
        expected = (ms // 1000) * 1000
        assert parse_clock(format_legacy_clock(ms)) == expected


def test_format_legacy_clock_rejects_negative() -> None:
    with pytest.raises(ValueError):
        format_legacy_clock(-1)
