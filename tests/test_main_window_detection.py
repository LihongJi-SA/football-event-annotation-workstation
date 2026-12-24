from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtWidgets import QApplication

from app.detection.detection_loader import load_reference_detections
from app.main_window import MainWindow
from tests.detection_fixtures import detection_entry, reference_frame, write_detection_file
from tests.test_pitch_homography import affine_keypoints


def write_synthetic_detections(directory: Path) -> Path:
    frames = {
        0: reference_frame(
            {
                "Player": {
                    7: detection_entry(8, 8, 24, 32, confidence=0.91, pitch=(52.5, 31.0)),
                    9: detection_entry(
                        30,
                        10,
                        46,
                        34,
                        confidence=0.72,
                        pitch=None,
                        bottom_center=(38.0, 34.0),
                    ),
                },
                "Ball": {
                    0: detection_entry(0, 0, 4, 4, confidence=0.61, pitch=(48.2, 22.9)),
                },
            },
            time="00:00",
        ),
        15: reference_frame(
            {
                "Player": {
                    1: detection_entry(4, 4, 40, 44, confidence=0.80, pitch=(70.0, 20.0)),
                    2: detection_entry(14, 12, 34, 38, confidence=0.95, pitch=(71.0, 21.0)),
                },
            },
            time="00:00",
        ),
    }
    json_path, _ = write_detection_file(directory, frames)
    return json_path


def click_video(qtbot, window: MainWindow, video_x: float, video_y: float) -> None:
    canvas = window.video_canvas
    overlay = window.detection_overlay
    mapped = canvas.video_to_widget_point(video_x, video_y)
    assert mapped is not None
    qtbot.mouseClick(
        overlay,
        Qt.MouseButton.LeftButton,
        pos=QPoint(round(mapped.x()), round(mapped.y())),
    )


def test_main_window_loads_selects_overlapping_and_handles_missing_frame_detections(
    qtbot, synthetic_video: Path, tmp_path: Path
) -> None:
    json_path = write_synthetic_detections(tmp_path)
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        assert "not loaded" in window.detection_info_label.text()
        assert window.detection_overlay.detections == ()

        window.load_detection_path(str(json_path))
        qtbot.waitUntil(
            lambda: (
                window.detection_index is not None and window.detection_overlay.frame_index == 0
            ),
            timeout=5000,
        )
        overlay = window.detection_overlay
        assert overlay.geometry() == window.video_canvas.rect()
        assert [record.detection_id for record in overlay.detections] == [
            "player:0",
            "player:1",
            "ball:0",
        ]
        assert "Frame 0: 3 detections" in window.detection_info_label.text()
        assert "Loaded detections" in window.statusBar().currentMessage()

        click_video(qtbot, window, 16, 20)
        assert overlay.selected_detection_id == "player:0"
        info_text = window.detection_info_label.text()
        assert "Selected Player 0" in info_text
        assert "id player:0" in info_text
        assert "bbox [8, 8, 24, 32] px" in info_text
        assert "pitch (52.5, 31.0) m" in info_text
        assert "conf 0.91" in info_text

        click_video(qtbot, window, 38, 22)
        assert overlay.selected_detection_id == "player:1"
        assert "Selected Player 1" in window.detection_info_label.text()
        assert "pitch unavailable" in window.detection_info_label.text()

        window.controller.seek_to_frame(15)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 15", timeout=5000)
        assert overlay.frame_index == 15
        assert overlay.selected_detection is None
        assert "Frame 15: 2 detections" in window.detection_info_label.text()

        captured: list[object] = []
        original_show = window._show_ambiguity_menu
        window._show_ambiguity_menu = lambda candidates, pos: captured.append((candidates, pos))
        try:
            click_video(qtbot, window, 20, 25)
        finally:
            window._show_ambiguity_menu = original_show
        assert len(captured) == 1
        candidates, _ = captured[0]
        assert [record.detection_id for record in candidates] == ["player:1", "player:0"]
        assert [record.detection_id for record in overlay.pending_candidates] == [
            "player:1",
            "player:0",
        ]
        assert overlay.selected_detection is None

        menu = window._build_ambiguity_menu(candidates)
        window._ambiguity_menu = menu
        assert len(menu.actions()) == 2
        assert "Player 1" in menu.actions()[0].text()
        assert "Player 0" in menu.actions()[1].text()
        menu.actions()[0].trigger()
        assert overlay.selected_detection_id == "player:1"
        assert window._ambiguity_handled is True
        assert "Selected Player 1" in window.detection_info_label.text()
        assert "pitch (71.0, 21.0) m" in window.detection_info_label.text()
        window._close_ambiguity_menu()

        click_video(qtbot, window, 20, 25)
        assert len(overlay.pending_candidates) == 2
        window._ambiguity_handled = False
        window._on_ambiguity_menu_hidden()
        assert overlay.pending_candidates == ()
        assert overlay.selected_detection_id == "player:1"
        assert "cancelled" in window.statusBar().currentMessage()

        window.controller.seek_to_frame(5)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 5", timeout=5000)
        assert overlay.detections == ()
        assert "Frame 5: no detections" in window.detection_info_label.text()
        assert "No detections on frame 5" in window.statusBar().currentMessage()
        click_video(qtbot, window, 16, 20)
        assert overlay.selected_detection is None
        assert "Frame 5: no detections" in window.detection_info_label.text()

        window.show_detections_action.trigger()
        assert overlay.isHidden()
        window.show_detections_action.trigger()
        assert not overlay.isHidden()
        window.show_ids_action.trigger()
        assert overlay.show_ids is False
        window.show_ids_action.trigger()
        assert overlay.show_ids is True
        window.show_coords_action.trigger()
        assert overlay.show_coordinates is True
        window.show_coords_action.trigger()
        assert overlay.show_coordinates is False
        assert window.show_pitch_lines_action.isCheckable()
        assert window.show_pitch_lines_action.isChecked() is False
        assert overlay.show_pitch_lines is False
        window.show_pitch_lines_action.trigger()
        assert window.show_pitch_lines_action.isChecked() is True
        assert overlay.show_pitch_lines is True
        window.show_pitch_lines_action.trigger()
        assert window.show_pitch_lines_action.isChecked() is False
        assert overlay.show_pitch_lines is False
        assert window.show_keypoints_action.isCheckable()
        assert window.show_keypoints_action.isChecked() is False
        assert overlay.show_keypoints is False
        window.show_keypoints_action.trigger()
        assert window.show_keypoints_action.isChecked() is True
        assert overlay.show_keypoints is True
        window.show_keypoints_action.trigger()
        assert window.show_keypoints_action.isChecked() is False
        assert overlay.show_keypoints is False
    finally:
        window.close()


def test_main_window_detection_errors_keep_previous_data_and_manual_flow(
    qtbot, synthetic_video: Path, tmp_path: Path
) -> None:
    json_path = write_synthetic_detections(tmp_path)
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)

        window.load_detection_path(str(tmp_path / "missing.json"))
        qtbot.waitUntil(
            lambda: "Detection load failed" in window.statusBar().currentMessage(), timeout=5000
        )
        assert window.detection_dataset is None
        assert "not loaded" in window.detection_info_label.text()

        window._step_frames(1)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 1", timeout=5000)

        window.load_detection_path(str(json_path))
        qtbot.waitUntil(lambda: window.detection_index is not None, timeout=5000)
        dataset = window.detection_dataset
        index = window.detection_index
        assert dataset is not None
        assert index is not None

        broken = tmp_path / "broken.json"
        broken.write_text("{not valid json", encoding="utf-8")
        window.load_detection_path(str(broken))
        qtbot.waitUntil(
            lambda: "Detection load failed" in window.statusBar().currentMessage(), timeout=5000
        )
        assert window.detection_dataset is dataset
        assert window.detection_index is index
        assert "Detection load failed" in window.statusBar().currentMessage()

        window.controller.seek_to_frame(0)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        assert len(window.detection_overlay.detections) == 3
    finally:
        window.close()


def test_load_detections_before_video_then_bind_skip_mapping(
    qtbot, synthetic_video: Path, tmp_path: Path
) -> None:
    frames = {
        0: reference_frame(
            {"Player": {7: detection_entry(8, 8, 24, 32, pitch=(52.5, 31.0))}},
            time="00:00",
        ),
        15: reference_frame(
            {"Player": {7: detection_entry(10, 10, 26, 34, pitch=(60.0, 20.0))}},
            time="00:00",
        ),
    }
    json_path, _ = write_detection_file(tmp_path, frames, metadata={"fps": 15, "tracking": True})
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.load_detection_path(str(json_path))
        qtbot.waitUntil(lambda: window.detection_index is not None, timeout=5000)
        assert window.detection_index.mapping_mode == "identity_unknown_video_fps"
        assert "Detections:" in window.detection_info_label.text()
        assert window.detection_dataset is not None
        assert window.detection_dataset.source_fps == 15.0

        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(
            lambda: (
                window.frame_label.text() == "Frame 0" and window.detection_overlay.frame_index == 0
            ),
            timeout=5000,
        )
        index = window.detection_index
        assert index is not None
        assert index.mapping_mode == "skip"
        assert index.frame_skip == 2
        assert index.mapped_frame_indices() == (0, 30)
        assert window.detection_overlay.selected_detection is None
        assert len(window.detection_overlay.detections) == 1
        assert window.detection_overlay.detections[0].pitch_coordinates == (
            52.5,
            31.0,
        )

        window.controller.seek_to_frame(15)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 15", timeout=5000)
        assert window.detection_overlay.detections == ()
        assert "Frame 15: no detections" in window.detection_info_label.text()

        window.controller.seek_to_frame(30)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 30", timeout=5000)
        assert len(window.detection_overlay.detections) == 1
        assert window.detection_overlay.detections[0].pitch_coordinates == (60.0, 20.0)
    finally:
        window.close()


def test_missing_metadata_warning_is_surfaced_without_blocking(
    qtbot, synthetic_video: Path, tmp_path: Path
) -> None:
    frames = {
        0: reference_frame(
            {"Player": {7: detection_entry(8, 8, 24, 32, pitch=(52.5, 31.0))}},
        ),
    }
    json_path, _ = write_detection_file(tmp_path, frames, include_metadata=False)
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        window.load_detection_path(str(json_path))
        qtbot.waitUntil(lambda: window.detection_index is not None, timeout=5000)
        assert any(
            "metadata.json was not found" in warning for warning in window.detection_warnings
        )
        assert "warning(s)" in window.detection_info_label.text()
        assert "metadata.json was not found" in window.detection_info_label.toolTip()
        assert len(window.detection_overlay.detections) == 1
        QApplication.processEvents()
    finally:
        window.close()


def test_partial_dataset_shows_boxes_then_final_stabilized_dataset_keeps_selection(
    qtbot, synthetic_video: Path, tmp_path: Path
) -> None:
    frames = {
        0: reference_frame(
            {"Ball": {7: detection_entry(8, 8, 24, 32, pitch=(1.0, 1.0))}},
            keypoints=affine_keypoints(scale_x=1.0, scale_y=1.0, offset_x=0.0, offset_y=0.0),
        )
    }
    json_path, _ = write_detection_file(tmp_path, frames)
    partials: list[object] = []
    final = load_reference_detections(json_path, on_partial=partials.append)
    partial = partials[0]
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        window._on_detection_partial_loaded(partial)
        overlay = window.detection_overlay
        assert window.detection_dataset is partial
        assert [record.detection_id for record in overlay.detections] == ["ball:0"]
        assert overlay.pitch_homography is None
        assert "stabilizing pitch coordinates" in window.detection_info_label.text()
        assert "Showing detections" in window.statusBar().currentMessage()

        mapped = window.video_canvas.video_to_widget_point(16.0, 20.0)
        assert mapped is not None
        qtbot.mouseClick(
            overlay,
            Qt.MouseButton.LeftButton,
            pos=QPoint(round(mapped.x()), round(mapped.y())),
        )
        assert overlay.selected_detection_id == "ball:0"
        assert "pitch (1.0, 1.0) m" in window.detection_info_label.text()

        window._on_detection_loaded(final)
        assert window.detection_dataset is final
        assert overlay.selected_detection_id == "ball:0"
        assert overlay.pitch_homography is not None
        assert overlay.detections[0].pitch_coordinates == pytest.approx((16.0, 32.0), abs=1e-5)
        assert "pitch (16.0, 32.0) m" in window.detection_info_label.text()
        assert "stabilizing" not in window.detection_info_label.text()
        assert "Loaded detections" in window.statusBar().currentMessage()
    finally:
        window.close()


def test_same_source_partial_reload_keeps_stabilized_dataset_until_final(
    qtbot, synthetic_video: Path, tmp_path: Path
) -> None:
    keypoints = affine_keypoints(scale_x=1.0, scale_y=1.0, offset_x=0.0, offset_y=0.0)
    old_frames = {
        0: reference_frame(
            {"Ball": {7: detection_entry(8, 8, 24, 32, pitch=(1.0, 1.0))}},
            keypoints=keypoints,
        )
    }
    json_path, _ = write_detection_file(tmp_path, old_frames)
    old_final = load_reference_detections(json_path)
    new_frames = {
        **old_frames,
        1: reference_frame(
            {"Ball": {7: detection_entry(10, 10, 26, 34, pitch=(2.0, 2.0))}},
            keypoints=keypoints,
        ),
    }
    write_detection_file(tmp_path, new_frames)
    new_partials: list[object] = []
    new_final = load_reference_detections(json_path, on_partial=new_partials.append)
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        window._on_detection_loaded(old_final)
        overlay = window.detection_overlay
        old_homography = overlay.pitch_homography
        assert old_homography is not None
        mapped = window.video_canvas.video_to_widget_point(16.0, 20.0)
        assert mapped is not None
        qtbot.mouseClick(
            overlay,
            Qt.MouseButton.LeftButton,
            pos=QPoint(round(mapped.x()), round(mapped.y())),
        )
        assert overlay.selected_detection_id == "ball:0"
        assert "pitch (16.0, 32.0) m" in window.detection_info_label.text()

        window._on_detection_partial_loaded(new_partials[0])

        assert window.detection_dataset is old_final
        assert overlay.pitch_homography is old_homography
        assert overlay.selected_detection_id == "ball:0"
        assert overlay.detections[0].pitch_coordinates == pytest.approx((16.0, 32.0), abs=1e-5)
        assert "pitch (16.0, 32.0) m" in window.detection_info_label.text()
        assert "keeping stabilized pitch coordinates" in window.statusBar().currentMessage()

        window._on_detection_loaded(new_final)

        assert window.detection_dataset is new_final
        assert overlay.pitch_homography is not None
        assert overlay.selected_detection_id == "ball:0"
        assert overlay.detections[0].pitch_coordinates == pytest.approx((16.0, 32.0), abs=1e-5)
        assert "stabilizing" not in window.detection_info_label.text()
    finally:
        window.close()
