from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from app.detection.coordinate_service import (
    DETECTION_MIME_TYPE,
    hit_test,
    parse_detection_payload,
)
from app.detection.detection_loader import DetectionRecord, FrameDetections
from app.detection.pitch_homography import (
    KEYPOINT_PITCH_POINTS,
    PitchHomography,
    format_keypoint_coordinate,
    pitch_homography_from_keypoints,
)
from app.ui.detection_overlay import _KIND_COLORS, DetectionOverlayWidget
from app.ui.video_widget import VideoCanvas
from app.video.decoder import DecodedFrame


def make_frame(width: int = 640, height: int = 360) -> DecodedFrame:
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:] = 100
    return DecodedFrame(
        index=0, pts=0, pts_time=0.0, elapsed=0.0, width=width, height=height, rgb=rgb
    )


def make_record(
    detection_id: str,
    bbox: tuple[float, float, float, float],
    *,
    kind: str = "player",
    pitch: tuple[float, float] | None = (52.4, 31.8),
    confidence: float | None = 0.9,
    bottom: tuple[float, float] | None = None,
) -> DetectionRecord:
    return DetectionRecord(
        detection_id=detection_id,
        kind=kind,
        source_id=detection_id.split(":")[-1],
        bbox=bbox,
        confidence=confidence,
        pitch_coordinates=pitch,
        image_bottom_center=bottom,
    )


def make_frame_detections(
    frame_index: int,
    records: tuple[DetectionRecord, ...],
    *,
    homography: PitchHomography | None = None,
    keypoints: tuple[tuple[str, float, float], ...] = (),
) -> FrameDetections:
    return FrameDetections(
        frame_index=frame_index,
        source_frame_index=frame_index,
        timestamp_ms=int(round(frame_index / 30 * 1000)),
        time_text="00:00",
        detections=records,
        homography=homography,
        keypoints=keypoints,
    )


def make_pitch_homography() -> PitchHomography:
    keypoints = {
        label: [100.0 + x * (400.0 / 105.0), 60.0 + y * (240.0 / 68.0)]
        for label, (x, y) in KEYPOINT_PITCH_POINTS.items()
    }
    homography = pitch_homography_from_keypoints(keypoints)
    assert homography is not None
    return homography


def make_canvas(
    qtbot, *, canvas_width: int = 800, canvas_height: int = 600
) -> tuple[VideoCanvas, DetectionOverlayWidget]:
    canvas = VideoCanvas()
    qtbot.addWidget(canvas)
    canvas.set_frame(make_frame(640, 360))
    canvas.resize(canvas_width, canvas_height)
    overlay = DetectionOverlayWidget(canvas)
    canvas.show()
    QApplication.processEvents()
    qtbot.waitUntil(lambda: overlay.geometry() == canvas.rect(), timeout=1000)
    return canvas, overlay


def click_video(qtbot, canvas: VideoCanvas, overlay: DetectionOverlayWidget, vx: float, vy: float):
    mapped = canvas.video_to_widget_point(vx, vy)
    assert mapped is not None
    pos = QPoint(round(mapped.x()), round(mapped.y()))
    qtbot.mouseClick(overlay, Qt.MouseButton.LeftButton, pos=pos)
    return pos


def send_mouse(
    widget,
    event_type: QEvent.Type,
    pos: QPointF,
    button: Qt.MouseButton,
    buttons: Qt.MouseButton,
) -> None:
    local = QPointF(pos)
    global_pos = QPointF(widget.mapToGlobal(QPoint(round(pos.x()), round(pos.y()))))
    event = QMouseEvent(
        event_type,
        local,
        global_pos,
        button,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, event)


def base_records() -> tuple[DetectionRecord, DetectionRecord, DetectionRecord]:
    player_7 = make_record("player:7", (100, 50, 200, 120))
    player_9 = make_record(
        "player:9",
        (300, 100, 400, 200),
        pitch=None,
        confidence=0.72,
        bottom=(350, 200),
    )
    ball_0 = make_record("ball:0", (50, 300, 60, 310), kind="ball", pitch=(10.5, 4.2))
    return (player_7, player_9, ball_0)


def test_click_selects_box_and_clears_on_empty_or_letterbox(qtbot) -> None:
    canvas, overlay = make_canvas(qtbot)
    records = base_records()
    overlay.set_frame(10, make_frame_detections(10, records))
    selected: list[object] = []
    overlay.selectionChanged.connect(selected.append)

    click_video(qtbot, canvas, overlay, 150, 85)
    selected_record = overlay.selected_detection
    assert selected_record is not None
    assert selected_record.detection_id == "player:7"
    assert selected_record.bbox == (100.0, 50.0, 200.0, 120.0)
    assert selected_record.pitch_coordinates == pytest.approx((52.4, 31.8))
    assert selected[-1] is selected_record

    click_video(qtbot, canvas, overlay, 55, 305)
    assert overlay.selected_detection_id == "ball:0"
    assert selected[-1].detection_id == "ball:0"

    click_video(qtbot, canvas, overlay, 500, 50)
    assert overlay.selected_detection is None
    assert selected[-1] is None

    click_video(qtbot, canvas, overlay, 150, 85)
    assert overlay.selected_detection_id == "player:7"
    qtbot.mouseClick(overlay, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
    assert overlay.selected_detection is None


def test_click_mapping_stays_correct_after_canvas_resizes(qtbot) -> None:
    canvas, overlay = make_canvas(qtbot)
    records = base_records()
    overlay.set_frame(10, make_frame_detections(10, records))

    for width, height in ((1000, 500), (400, 400), (900, 800)):
        canvas.resize(width, height)
        QApplication.processEvents()
        qtbot.waitUntil(lambda: overlay.geometry() == canvas.rect(), timeout=1000)

        click_video(qtbot, canvas, overlay, 150, 85)
        assert overlay.selected_detection_id == "player:7"
        click_video(qtbot, canvas, overlay, 350, 150)
        assert overlay.selected_detection_id == "player:9"
        click_video(qtbot, canvas, overlay, 500, 50)
        assert overlay.selected_detection_id is None

        rect = canvas.video_rect()
        if rect.top() > 5.0:
            qtbot.mouseClick(overlay, Qt.MouseButton.LeftButton, pos=QPoint(width // 2, 2))
            assert overlay.selected_detection is None


def test_overlapping_boxes_require_visible_user_choice(qtbot) -> None:
    canvas, overlay = make_canvas(qtbot)
    big = make_record("player:1", (100, 50, 220, 170))
    small = make_record("player:2", (130, 70, 190, 130))
    overlay.set_frame(10, make_frame_detections(10, (big, small)))
    selections: list[object] = []
    ambiguities: list[tuple[tuple[DetectionRecord, ...], QPoint]] = []
    overlay.selectionChanged.connect(selections.append)
    overlay.ambiguityRequested.connect(
        lambda candidates, pos: ambiguities.append((candidates, pos))
    )

    click_video(qtbot, canvas, overlay, 150, 100)

    assert overlay.selected_detection is None
    assert selections == []
    assert len(ambiguities) == 1
    candidates, _ = ambiguities[0]
    assert [record.detection_id for record in candidates] == ["player:2", "player:1"]
    assert [record.detection_id for record in overlay.pending_candidates] == [
        "player:2",
        "player:1",
    ]

    assert overlay.select_detection("player:1") is True
    assert overlay.selected_detection_id == "player:1"
    assert selections[-1].detection_id == "player:1"
    assert overlay.pending_candidates == ()
    assert overlay.select_detection("player:missing") is False
    assert overlay.selected_detection_id == "player:1"

    click_video(qtbot, canvas, overlay, 150, 100)
    assert overlay.selected_detection_id == "player:1"
    assert len(overlay.pending_candidates) == 2
    overlay.cancel_ambiguity()
    assert overlay.pending_candidates == ()
    assert overlay.selected_detection_id == "player:1"

    click_video(qtbot, canvas, overlay, 150, 100)
    assert len(overlay.pending_candidates) == 2
    qtbot.keyClick(overlay, Qt.Key.Key_Escape)
    assert overlay.pending_candidates == ()
    assert overlay.selected_detection_id == "player:1"
    qtbot.keyClick(overlay, Qt.Key.Key_Escape)
    assert overlay.selected_detection_id is None
    assert selections[-1] is None


def test_frame_changes_clear_selection_and_missing_frames_are_safe(qtbot) -> None:
    canvas, overlay = make_canvas(qtbot)
    records = base_records()
    frame_10 = make_frame_detections(10, records)
    overlay.set_frame(10, frame_10)
    overlay.selectionChanged.connect(lambda record: None)
    click_video(qtbot, canvas, overlay, 150, 85)
    assert overlay.selected_detection_id == "player:7"

    selections: list[object] = []
    overlay.selectionChanged.connect(selections.append)
    overlay.set_frame(11, None)
    assert overlay.frame_index == 11
    assert overlay.detections == ()
    assert overlay.selected_detection is None
    assert selections[-1] is None
    click_video(qtbot, canvas, overlay, 150, 85)
    assert overlay.selected_detection is None

    overlay.set_frame(12, make_frame_detections(12, ()))
    assert overlay.detections == ()
    click_video(qtbot, canvas, overlay, 150, 85)
    assert overlay.selected_detection is None

    overlay.set_frame(10, frame_10)
    click_video(qtbot, canvas, overlay, 150, 85)
    overlay.set_frame(10, frame_10)
    assert overlay.selected_detection_id == "player:7"
    only_other = make_frame_detections(10, (records[1],))
    overlay.set_frame(10, only_other)
    assert overlay.selected_detection is None
    assert selections[-1] is None

    overlay.set_frame(10, make_frame_detections(99, records))
    assert overlay.detections == ()

    overlay.clear()
    assert overlay.frame_index is None
    assert overlay.detections == ()


def test_overlay_options_visibility_and_rendering_do_not_crash(qtbot) -> None:
    _, overlay = make_canvas(qtbot)
    overlay.set_frame(10, make_frame_detections(10, base_records()))
    overlay.set_show_ids(True)
    overlay.set_show_coordinates(True)
    assert overlay.show_ids is True
    assert overlay.show_coordinates is True
    pixmap = overlay.grab()
    assert not pixmap.isNull()
    overlay.set_show_ids(False)
    overlay.set_show_coordinates(False)
    assert not overlay.grab().isNull()

    overlay.set_time_context(2, 1234)
    assert overlay.half == 2
    assert overlay.match_time_ms == 1234

    overlay.set_overlay_visible(False)
    assert overlay.isHidden()
    overlay.set_overlay_visible(True)
    assert not overlay.isHidden()


def test_click_and_drag_both_work_from_same_press(qtbot, monkeypatch) -> None:
    canvas, overlay = make_canvas(qtbot)
    records = base_records()
    overlay.set_frame(10, make_frame_detections(10, records))
    overlay.set_time_context(2, 2_700_500)

    created: list[object] = []

    class FakeQDrag:
        def __init__(self, parent) -> None:
            self.parent = parent
            self.mime = None
            self.pixmap = None
            self.hot_spot = None
            created.append(self)

        def setMimeData(self, mime) -> None:
            self.mime = mime

        def setPixmap(self, pixmap) -> None:
            self.pixmap = pixmap

        def setHotSpot(self, point) -> None:
            self.hot_spot = point

        def exec(self, *args):
            del args
            return Qt.DropAction.IgnoreAction

    monkeypatch.setattr("app.ui.detection_overlay.QDrag", FakeQDrag)

    mapped = canvas.video_to_widget_point(150, 85)
    assert mapped is not None
    press = QPointF(mapped)
    selected: list[object] = []
    overlay.selectionChanged.connect(selected.append)

    send_mouse(
        overlay,
        QEvent.Type.MouseButtonPress,
        press,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
    )
    assert overlay.selected_detection_id == "player:7"
    assert selected[-1].detection_id == "player:7"

    send_mouse(
        overlay,
        QEvent.Type.MouseMove,
        QPointF(press.x() + 2.0, press.y()),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
    )
    assert created == []

    send_mouse(
        overlay,
        QEvent.Type.MouseMove,
        QPointF(press.x() + 30.0, press.y()),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
    )
    assert len(created) == 1
    fake_drag = created[0]
    assert fake_drag.mime is not None
    assert fake_drag.mime.hasFormat(DETECTION_MIME_TYPE)
    assert "Player 7" in fake_drag.mime.text()
    payload = parse_detection_payload(bytes(fake_drag.mime.data(DETECTION_MIME_TYPE)))
    assert payload.frame_index == 10
    assert payload.detection_id == "player:7"
    assert payload.kind == "player"
    assert payload.source_id == "7"
    assert payload.bbox == pytest.approx((100.0, 50.0, 200.0, 120.0))
    assert payload.pitch_coordinates == pytest.approx((52.4, 31.8))
    assert payload.half == 2
    assert payload.match_time_ms == 2_700_500
    assert fake_drag.pixmap is not None and not fake_drag.pixmap.isNull()
    assert fake_drag.hot_spot == QPoint(12, 12)
    assert overlay.selected_detection_id == "player:7"

    send_mouse(
        overlay,
        QEvent.Type.MouseButtonRelease,
        QPointF(press.x() + 30.0, press.y()),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
    )

    statuses: list[str] = []
    overlay.statusMessage.connect(statuses.append)
    overlay.set_frame(10, make_frame_detections(10, records))
    mapped_uncalibrated = canvas.video_to_widget_point(350, 150)
    assert mapped_uncalibrated is not None
    press_uncalibrated = QPointF(mapped_uncalibrated)
    send_mouse(
        overlay,
        QEvent.Type.MouseButtonPress,
        press_uncalibrated,
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
    )
    send_mouse(
        overlay,
        QEvent.Type.MouseMove,
        QPointF(press_uncalibrated.x() + 30.0, press_uncalibrated.y()),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
    )
    assert len(created) == 2
    payload_uncalibrated = parse_detection_payload(bytes(created[1].mime.data(DETECTION_MIME_TYPE)))
    assert payload_uncalibrated.detection_id == "player:9"
    assert payload_uncalibrated.pitch_coordinates is None
    assert any("no pitch coordinates" in message for message in statuses)


def test_hit_test_candidates_are_ordered_before_overlay_emission(qtbot) -> None:
    a = make_record("player:1", (0, 0, 100, 100))
    b = make_record("player:2", (20, 20, 60, 60))
    expected = [record.detection_id for record in hit_test((a, b), 30.0, 30.0).candidates]
    assert expected == ["player:2", "player:1"]


def test_pitch_lines_toggle_draws_projected_markings(qtbot) -> None:
    canvas, overlay = make_canvas(qtbot)
    homography = make_pitch_homography()
    overlay.set_frame(10, make_frame_detections(10, (), homography=homography))
    assert overlay.pitch_homography is homography

    mapped = canvas.video_to_widget_point(300.0, 60.0)
    assert mapped is not None
    px = round(mapped.x())
    py = round(mapped.y())
    circle_point = homography.pitch_to_image_point(
        52.5 + 9.15,
        34.0,
    )
    assert circle_point is not None
    circle_mapped = canvas.video_to_widget_point(*circle_point)
    assert circle_mapped is not None
    cpx = round(circle_mapped.x())
    cpy = round(circle_mapped.y())
    image_before = overlay.grab().toImage()
    assert image_before.pixelColor(px, py).alpha() == 0
    assert image_before.pixelColor(cpx, cpy).alpha() == 0

    overlay.set_show_pitch_lines(True)
    assert overlay.show_pitch_lines is True
    image_after = overlay.grab().toImage()
    drawn = image_after.pixelColor(px, py)
    assert drawn.alpha() > 0
    circle_drawn = image_after.pixelColor(cpx, cpy)
    assert circle_drawn.alpha() > 0
    player_color = _KIND_COLORS["player"]
    assert (
        max(
            abs(drawn.red() - player_color.red()),
            abs(drawn.green() - player_color.green()),
            abs(drawn.blue() - player_color.blue()),
        )
        > 80
    )
    assert (
        max(
            abs(circle_drawn.red() - player_color.red()),
            abs(circle_drawn.green() - player_color.green()),
            abs(circle_drawn.blue() - player_color.blue()),
        )
        > 80
    )

    overlay.set_show_pitch_lines(False)
    assert overlay.show_pitch_lines is False
    assert overlay.grab().toImage().pixelColor(px, py).alpha() == 0


def test_pitch_lines_keep_overlay_visible_without_detections_and_report_missing(
    qtbot,
) -> None:
    canvas, overlay = make_canvas(qtbot)
    homography = make_pitch_homography()
    overlay.set_frame(10, make_frame_detections(10, base_records(), homography=homography))

    overlay.set_show_pitch_lines(True)
    overlay.set_overlay_visible(False)
    assert not overlay.isHidden()
    click_video(qtbot, canvas, overlay, 150.0, 85.0)
    assert overlay.selected_detection is None

    overlay.set_show_pitch_lines(False)
    assert overlay.isHidden()
    overlay.set_overlay_visible(True)
    assert not overlay.isHidden()
    click_video(qtbot, canvas, overlay, 150.0, 85.0)
    assert overlay.selected_detection_id == "player:7"

    statuses: list[str] = []
    overlay.statusMessage.connect(statuses.append)
    overlay.set_frame(11, make_frame_detections(11, (), homography=None))
    overlay.set_show_pitch_lines(True)
    assert overlay.pitch_homography is None
    assert any("No pitch lines" in message for message in statuses)


def test_keypoints_toggle_draws_raw_keypoint_markers_without_homography(qtbot) -> None:
    canvas, overlay = make_canvas(qtbot)
    keypoints = (
        ("CENTER_CIRCLE_TL", 300.0, 180.0),
        ("L_PENALTY_AREA_TL_CORNER", 120.0, 110.0),
    )
    overlay.set_frame(10, make_frame_detections(10, (), keypoints=keypoints))
    assert overlay.keypoints == keypoints
    assert overlay.pitch_homography is None

    mapped = canvas.video_to_widget_point(300.0, 180.0)
    assert mapped is not None
    px = round(mapped.x())
    py = round(mapped.y())
    assert overlay.grab().toImage().pixelColor(px, py).alpha() == 0

    overlay.set_show_keypoints(True)
    assert overlay.show_keypoints is True
    image_after = overlay.grab().toImage()
    drawn = image_after.pixelColor(px, py)
    assert drawn.alpha() > 0
    assert min(drawn.red(), drawn.green(), drawn.blue()) > 180
    for dx in range(8, 40):
        for dy in range(-16, 1):
            sample_x = px + dx
            sample_y = py + dy
            if 0 <= sample_x < image_after.width() and 0 <= sample_y < image_after.height():
                assert image_after.pixelColor(sample_x, sample_y).alpha() == 0

    overlay.set_show_keypoints(False)
    assert overlay.show_keypoints is False
    assert overlay.grab().toImage().pixelColor(px, py).alpha() == 0


def test_landmark_keypoint_coordinate_labels(qtbot) -> None:
    assert format_keypoint_coordinate("CENTER_MARK") == "(53,34)"
    assert format_keypoint_coordinate("L_PENALTY_AREA_TR_CORNER") == "(17,14)"
    assert format_keypoint_coordinate("L_PENALTY_AREA_BR_CORNER") == "(17,54)"
    assert format_keypoint_coordinate("R_PENALTY_AREA_TL_CORNER") == "(89,14)"
    assert format_keypoint_coordinate("R_PENALTY_AREA_BL_CORNER") == "(89,54)"
    assert format_keypoint_coordinate("L_GOAL_AREA_TR_CORNER") == "(6,25)"
    assert format_keypoint_coordinate("L_GOAL_AREA_BR_CORNER") == "(6,43)"
    assert format_keypoint_coordinate("R_GOAL_AREA_TL_CORNER") == "(100,25)"
    assert format_keypoint_coordinate("R_GOAL_AREA_BL_CORNER") == "(100,43)"
    assert format_keypoint_coordinate("L_PENALTY_AREA_TL_CORNER") is None
    assert format_keypoint_coordinate("CENTER_CIRCLE_TL") is None

    canvas, overlay = make_canvas(qtbot)
    keypoints = (
        ("CENTER_MARK", 300.0, 180.0),
        ("L_PENALTY_AREA_TR_CORNER", 200.0, 140.0),
    )
    overlay.set_frame(10, make_frame_detections(10, (), keypoints=keypoints))
    overlay.set_show_keypoints(True)
    image = overlay.grab().toImage()
    mapped = canvas.video_to_widget_point(300.0, 180.0)
    assert mapped is not None
    label_region_has_pixels = False
    for x in range(round(mapped.x()) + 8, min(image.width(), round(mapped.x()) + 60)):
        for y in range(max(0, round(mapped.y()) - 18), round(mapped.y())):
            if image.pixelColor(x, y).alpha() > 0:
                label_region_has_pixels = True
                break
        if label_region_has_pixels:
            break
    assert label_region_has_pixels


def test_keypoints_keep_overlay_visible_without_detections_and_report_missing(
    qtbot,
) -> None:
    canvas, overlay = make_canvas(qtbot)
    overlay.set_frame(
        10,
        make_frame_detections(
            10,
            base_records(),
            keypoints=(("L_PENALTY_AREA_TL_CORNER", 150.0, 85.0),),
        ),
    )

    overlay.set_show_keypoints(True)
    overlay.set_overlay_visible(False)
    assert not overlay.isHidden()
    click_video(qtbot, canvas, overlay, 150.0, 85.0)
    assert overlay.selected_detection is None

    overlay.set_show_keypoints(False)
    assert overlay.isHidden()
    overlay.set_overlay_visible(True)
    assert not overlay.isHidden()
    click_video(qtbot, canvas, overlay, 150.0, 85.0)
    assert overlay.selected_detection_id == "player:7"

    statuses: list[str] = []
    overlay.statusMessage.connect(statuses.append)
    overlay.set_frame(11, make_frame_detections(11, ()))
    overlay.set_show_keypoints(True)
    assert overlay.keypoints == ()
    assert any("No detected pitch keypoints" in message for message in statuses)
