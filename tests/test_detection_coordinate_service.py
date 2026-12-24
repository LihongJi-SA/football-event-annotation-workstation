from __future__ import annotations

import json

import pytest

from app.detection.coordinate_service import (
    DETECTION_MIME_TYPE,
    DETECTION_PAYLOAD_SCHEMA,
    DetectionPayloadError,
    bbox_bottom_center,
    bbox_contains,
    build_detection_payload,
    format_bbox,
    format_detection_name,
    format_pitch_coordinates,
    format_short_name,
    hit_test,
    parse_detection_payload,
)
from app.detection.detection_loader import DetectionRecord, FrameDetections


def make_record(
    detection_id: str,
    bbox: tuple[float, float, float, float],
    *,
    kind: str = "player",
    source_id: str | None = None,
    pitch: tuple[float, float] | None = (52.4, 31.8),
    confidence: float | None = 0.9,
    bottom: tuple[float, float] | None = None,
) -> DetectionRecord:
    return DetectionRecord(
        detection_id=detection_id,
        kind=kind,
        source_id=source_id if source_id is not None else detection_id.split(":")[-1],
        bbox=bbox,
        confidence=confidence,
        pitch_coordinates=pitch,
        image_bottom_center=bottom,
    )


def test_bbox_contains_is_inclusive_on_edges() -> None:
    bbox = (10.0, 20.0, 30.0, 40.0)
    assert bbox_contains(bbox, 10.0, 20.0)
    assert bbox_contains(bbox, 30.0, 40.0)
    assert bbox_contains(bbox, 20.0, 30.0)
    assert not bbox_contains(bbox, 9.99, 30.0)
    assert not bbox_contains(bbox, 30.01, 30.0)
    assert bbox_bottom_center(bbox) == (20.0, 40.0)


def test_hit_test_empty_single_and_overlap_ordering_is_deterministic() -> None:
    empty = hit_test([], 5.0, 5.0)
    assert empty.is_empty
    assert not empty.is_ambiguous
    assert empty.single is None

    single_record = make_record("player:7", (10, 10, 30, 30))
    single = hit_test([single_record], 20.0, 20.0)
    assert not single.is_empty
    assert not single.is_ambiguous
    assert single.single is single_record
    assert single.candidates == (single_record,)
    assert hit_test([single_record], 5.0, 5.0).is_empty

    big = make_record("player:1", (0, 0, 100, 100), bottom=(50, 100))
    small_far = make_record("player:2", (40, 40, 60, 60), bottom=(50, 60))
    small_near = make_record("player:3", (42, 42, 58, 58), bottom=(50, 50))
    ball_near = make_record("ball:9", (42, 42, 58, 58), kind="ball", bottom=(50, 50))
    goalkeeper_same = make_record(
        "goalkeeper:4", (42, 42, 58, 58), kind="goalkeeper", bottom=(50, 50)
    )

    detections = [big, small_far, goalkeeper_same, ball_near, small_near]
    first = hit_test(detections, 50.0, 50.0)
    second = hit_test(list(reversed(detections)), 50.0, 50.0)

    assert first.is_ambiguous
    assert first.single is None
    assert [r.detection_id for r in first.candidates] == [
        "ball:9",
        "goalkeeper:4",
        "player:3",
        "player:2",
        "player:1",
    ]
    assert [r.detection_id for r in first.candidates] == [r.detection_id for r in second.candidates]

    player_10 = make_record("player:10", (0, 0, 10, 10))
    player_2 = make_record("player:2", (0, 0, 10, 10))
    ordered = hit_test([player_10, player_2], 5.0, 5.0)
    assert [r.source_id for r in ordered.candidates] == ["2", "10"]


def test_detection_id_is_separate_from_source_id() -> None:
    record = make_record("player:19", (0, 0, 10, 10), source_id="19")
    assert record.detection_id == "player:19"
    assert record.source_id == "19"


def test_display_formatting() -> None:
    record = make_record("player:7", (100, 200, 140, 300), confidence=0.91)
    assert format_detection_name(record) == "Player 7"
    assert format_short_name(record) == "P7"
    assert format_pitch_coordinates(record.pitch_coordinates) == "(52.4, 31.8) m"
    assert format_pitch_coordinates(None) == "unavailable"
    assert format_bbox(record.bbox) == "[100, 200, 140, 300] px"
    keeper = make_record("goalkeeper:1", (0, 0, 5, 5), kind="goalkeeper")
    ball = make_record("ball:0", (0, 0, 5, 5), kind="ball")
    assert format_short_name(keeper) == "GK1"
    assert format_short_name(ball) == "B0"


def test_drag_payload_roundtrip_and_mime_text() -> None:
    record = make_record(
        "player:7",
        (100, 200, 140, 300),
        pitch=(52.4, 31.8),
        confidence=0.91,
        bottom=(120, 300),
    )
    frame = FrameDetections(
        frame_index=15,
        source_frame_index=15,
        timestamp_ms=500,
        time_text="00:00",
        detections=(record,),
    )

    payload = build_detection_payload(record, frame, half=2, match_time_ms=2_700_500)
    assert payload.schema == DETECTION_PAYLOAD_SCHEMA
    assert payload.has_pitch_coordinates
    parsed = parse_detection_payload(payload.to_json_bytes())
    assert parsed == payload
    assert parsed.frame_index == 15
    assert parsed.detection_id == "player:7"
    assert parsed.pitch_coordinates == pytest.approx((52.4, 31.8))
    assert parsed.half == 2
    assert parsed.match_time_ms == 2_700_500
    assert "Player 7" in payload.to_mime_text()
    assert "(52.4, 31.8) m" in payload.to_mime_text()
    assert parse_detection_payload(payload.to_dict()) == payload
    assert parse_detection_payload(payload.to_json_bytes().decode("utf-8")) == payload
    assert DETECTION_MIME_TYPE == "application/x-football-detection"

    uncalibrated = make_record("player:8", (0, 0, 10, 10), pitch=None)
    payload_no_pitch = build_detection_payload(
        uncalibrated,
        FrameDetections(15, 15, None, None, (uncalibrated,)),
    )
    assert not payload_no_pitch.has_pitch_coordinates
    assert payload_no_pitch.to_dict()["pitch_coordinates"] is None
    assert parse_detection_payload(payload_no_pitch.to_json_bytes()).pitch_coordinates is None
    assert "unavailable" in payload_no_pitch.to_mime_text()


@pytest.mark.parametrize(
    "raw",
    [
        b"{not json",
        "[]",
        json.dumps({"schema": "wrong"}),
        json.dumps({"schema": DETECTION_PAYLOAD_SCHEMA}),
        json.dumps(
            {
                "schema": DETECTION_PAYLOAD_SCHEMA,
                "frame_index": -1,
                "detection_id": "player:1",
                "kind": "player",
                "source_id": "1",
                "bbox": [0, 0, 1, 1],
            }
        ),
        json.dumps(
            {
                "schema": DETECTION_PAYLOAD_SCHEMA,
                "frame_index": True,
                "detection_id": "player:1",
                "kind": "player",
                "source_id": "1",
                "bbox": [0, 0, 1, 1],
            }
        ),
        json.dumps(
            {
                "schema": DETECTION_PAYLOAD_SCHEMA,
                "frame_index": 0,
                "detection_id": 1,
                "kind": "player",
                "source_id": "1",
                "bbox": [0, 0, 1, 1],
            }
        ),
        json.dumps(
            {
                "schema": DETECTION_PAYLOAD_SCHEMA,
                "frame_index": 0,
                "detection_id": "player:1",
                "kind": "player",
                "source_id": "1",
                "bbox": [0, 0, 1],
            }
        ),
        json.dumps(
            {
                "schema": DETECTION_PAYLOAD_SCHEMA,
                "frame_index": 0,
                "detection_id": "player:1",
                "kind": "player",
                "source_id": "1",
                "bbox": [0, 0, 1, 1],
                "pitch_coordinates": [1],
            }
        ),
        json.dumps(
            {
                "schema": DETECTION_PAYLOAD_SCHEMA,
                "frame_index": 0,
                "detection_id": "player:1",
                "kind": "player",
                "source_id": "1",
                "bbox": [0, 0, 1, 1],
                "half": 3,
            }
        ),
    ],
)
def test_malformed_payloads_raise(raw: str | bytes) -> None:
    with pytest.raises(DetectionPayloadError):
        parse_detection_payload(raw)
