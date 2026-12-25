from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication, QFileDialog

from app.annotation.event_service import EventService
from app.core.paths import CONFIG_DIR
from app.detection.project_assets import (
    PROJECT_DETECTION_FILENAME,
    PROJECT_METADATA_FILENAME,
    ProjectAssetError,
    copy_detection_assets,
    default_project_database_path,
    find_project_database,
    find_project_detection,
    find_project_events_csv,
    find_project_video,
    is_structured_project_root,
    project_events_csv_path,
    project_root_for,
    sanitize_project_filename,
)
from app.main_window import MainWindow
from tests.detection_fixtures import sample_reference_frames, write_detection_file


@pytest.fixture
def templates_path(tmp_path: Path) -> Path:
    path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", path)
    return path


def wait_idle(qtbot, window: MainWindow, condition=lambda: True) -> None:
    qtbot.waitUntil(lambda: window.event_runner.pending_count() == 0 and condition(), timeout=5000)


def test_copy_detection_assets_copies_canonical_files_and_metadata_sidecar(tmp_path: Path) -> None:
    source_dir = tmp_path / "pipeline"
    project_root = tmp_path / "project"
    json_path, _ = write_detection_file(
        source_dir,
        sample_reference_frames(),
        filename="match_raw_coordinates.json",
        metadata_filename="match_metadata.json",
    )

    json_path.rename(source_dir / "match_raw_coordinates.json")
    meta_path = source_dir / "match_metadata.json"
    copied = copy_detection_assets(json_path, project_root)
    assert copied == project_root / PROJECT_DETECTION_FILENAME
    assert copied.is_file()
    assert copied.read_text(encoding="utf-8") == json_path.read_text(encoding="utf-8")
    meta_copied = project_root / PROJECT_METADATA_FILENAME
    assert meta_copied.is_file()
    assert meta_copied.read_text(encoding="utf-8") == meta_path.read_text(encoding="utf-8")

    again = copy_detection_assets(copied, project_root)
    assert again == copied

    found = find_project_detection(project_root)
    assert found == copied
    assert find_project_detection(tmp_path / "empty") is None
    assert project_root_for(project_root / "match.sqlite") == project_root.resolve()


def test_copy_detection_assets_without_metadata_and_missing_source(tmp_path: Path) -> None:
    source_dir = tmp_path / "pipeline"
    project_root = tmp_path / "project"
    json_path, _ = write_detection_file(
        source_dir,
        sample_reference_frames(),
        include_metadata=False,
    )
    copied = copy_detection_assets(json_path, project_root)
    assert copied.is_file()
    assert not (project_root / PROJECT_METADATA_FILENAME).exists()

    with pytest.raises(ProjectAssetError, match="not found"):
        copy_detection_assets(source_dir / "missing.json", project_root)


def test_new_project_copies_raw_coordinates_and_reopen_auto_loads(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    source_dir = tmp_path / "source"
    project_dir = tmp_path / "project"
    json_path, _ = write_detection_file(source_dir, sample_reference_frames())
    db_path = project_dir / "match.sqlite"

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.new_project_path(db_path, raw_coordinates_path=json_path)
        wait_idle(
            qtbot,
            window,
            lambda: window.event_service is not None and window.detection_index is not None,
        )
        stored_json = project_dir / PROJECT_DETECTION_FILENAME
        assert stored_json.is_file()
        assert (project_dir / PROJECT_METADATA_FILENAME).is_file()
        assert json_path.read_text(encoding="utf-8") == stored_json.read_text(encoding="utf-8")
        assert window.detection_dataset is not None
        assert Path(window.detection_dataset.source_path).resolve() == stored_json.resolve()
        window.flush_workspace_state()
        if window.event_service is not None:
            stored = window.event_service.workspace_state()
            assert stored is not None
            assert Path(str(stored["detection_path"])).resolve() == stored_json.resolve()
    finally:
        window.close()
        QApplication.processEvents()

    shutil.rmtree(source_dir)

    reopened = MainWindow(templates_path=templates_path)
    qtbot.addWidget(reopened)
    reopened.show()
    try:
        reopened.open_project_path(db_path)
        wait_idle(
            qtbot,
            reopened,
            lambda: reopened.event_service is not None and reopened.detection_index is not None,
        )
        assert reopened.detection_dataset is not None
        assert (
            Path(reopened.detection_dataset.source_path).resolve()
            == (project_dir / PROJECT_DETECTION_FILENAME).resolve()
        )
        assert reopened.workspace_warnings == ()
    finally:
        reopened.close()
        QApplication.processEvents()


def test_open_project_auto_loads_project_root_detections_without_workspace_state(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    db_path = project_dir / "match.sqlite"
    EventService.open(db_path, project_name="Root assets")
    write_detection_file(project_dir, sample_reference_frames())

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        wait_idle(
            qtbot,
            window,
            lambda: window.event_service is not None and window.detection_index is not None,
        )
        assert window.detection_dataset is not None
        assert (
            Path(window.detection_dataset.source_path).resolve()
            == (project_dir / PROJECT_DETECTION_FILENAME).resolve()
        )
        assert window.workspace_warnings == ()
    finally:
        window.close()
        QApplication.processEvents()


def test_open_project_falls_back_to_project_root_when_saved_detection_path_missing(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    project_dir = tmp_path / "project"
    project_dir.mkdir()
    db_path = project_dir / "match.sqlite"
    service = EventService.open(db_path, project_name="Fallback")
    service.save_project_state(
        {
            "version": 1,
            "video_path": None,
            "detection_path": str(tmp_path / "moved" / "raw_coordinates.json"),
        }
    )
    write_detection_file(project_dir, sample_reference_frames())

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        wait_idle(
            qtbot,
            window,
            lambda: window.event_service is not None and window.detection_index is not None,
        )
        assert window.detection_dataset is not None
        assert (
            Path(window.detection_dataset.source_path).resolve()
            == (project_dir / PROJECT_DETECTION_FILENAME).resolve()
        )
        assert window.workspace_warnings == ()
    finally:
        window.close()
        QApplication.processEvents()


def test_find_project_database_and_default_path(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert find_project_database(empty) is None
    assert default_project_database_path(empty) == empty / "empty.sqlite"

    single = tmp_path / "single"
    single.mkdir()
    db = single / "match.sqlite"
    db.write_bytes(b"")
    assert find_project_database(single) == db
    assert default_project_database_path(single) == db

    preferred = tmp_path / "match_a"
    preferred.mkdir()
    main_db = preferred / "match_a.sqlite"
    main_db.write_bytes(b"")
    (preferred / "backup.sqlite").write_bytes(b"")
    assert find_project_database(preferred) == main_db

    project_named = tmp_path / "other"
    project_named.mkdir()
    canonical_db = project_named / "project.sqlite"
    canonical_db.write_bytes(b"")
    (project_named / "older.db").write_bytes(b"")
    assert find_project_database(project_named) == canonical_db

    ambiguous = tmp_path / "ambiguous"
    ambiguous.mkdir()
    (ambiguous / "one.sqlite").write_bytes(b"")
    (ambiguous / "two.sqlite").write_bytes(b"")
    with pytest.raises(ProjectAssetError, match="Multiple project databases"):
        find_project_database(ambiguous)
    with pytest.raises(ProjectAssetError, match="Multiple project databases"):
        default_project_database_path(ambiguous)


def test_new_project_dialog_chooses_root_and_auto_loads_detections(
    qtbot, monkeypatch, templates_path: Path, tmp_path: Path
) -> None:
    project_root = tmp_path / "new_project"
    json_path, _ = write_detection_file(project_root, sample_reference_frames())

    def fake_get_existing_directory(*_args, **_kwargs):
        return str(project_root)

    def fail_file_dialog(*_args, **_kwargs):
        raise AssertionError("file dialogs should not be opened after choosing the project root")

    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", staticmethod(fake_get_existing_directory)
    )
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(fail_file_dialog))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fail_file_dialog))

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window._new_project_dialog()
        wait_idle(
            qtbot,
            window,
            lambda: window.event_service is not None and window.detection_index is not None,
        )
        db_path = project_root / "new_project.sqlite"
        assert db_path.is_file()
        assert window.active_project_path == db_path
        assert window.detection_dataset is not None
        assert Path(window.detection_dataset.source_path).resolve() == json_path.resolve()
        assert window.workspace_warnings == ()
    finally:
        window.close()
        QApplication.processEvents()


def test_open_project_dialog_auto_loads_database_and_detections_from_root(
    qtbot, monkeypatch, templates_path: Path, tmp_path: Path
) -> None:
    project_root = tmp_path / "demo_folder"
    project_root.mkdir()
    db_path = project_root / "demo_project.sqlite"
    service = EventService.open(db_path, project_name="Existing")
    service.save_project_state({"version": 1, "video_path": None, "detection_path": None})
    json_path, _ = write_detection_file(
        project_root,
        sample_reference_frames(),
        filename="match_raw_coordinates.json",
        metadata_filename="match_metadata.json",
    )

    def fake_get_existing_directory(*_args, **_kwargs):
        return str(project_root)

    def fail_file_dialog(*_args, **_kwargs):
        raise AssertionError("file dialogs should not be opened after choosing the project root")

    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", staticmethod(fake_get_existing_directory)
    )
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(fail_file_dialog))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fail_file_dialog))

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window._open_project_dialog()
        wait_idle(
            qtbot,
            window,
            lambda: window.event_service is not None and window.detection_index is not None,
        )
        assert window.active_project_path == db_path
        assert window.event_service is not None
        assert window.event_service.project.name == "Existing"
        assert window.detection_dataset is not None
        assert Path(window.detection_dataset.source_path).resolve() == json_path.resolve()
        assert window.detection_dataset.metadata_path is not None
        assert (
            Path(window.detection_dataset.metadata_path).resolve()
            == (project_root / "match_metadata.json").resolve()
        )
        assert window.workspace_warnings == ()
    finally:
        window.close()
        QApplication.processEvents()


def test_open_project_dialog_reports_missing_or_ambiguous_database(
    qtbot, monkeypatch, templates_path: Path, tmp_path: Path
) -> None:
    empty_root = tmp_path / "empty_folder"
    empty_root.mkdir()
    ambiguous_root = tmp_path / "ambiguous_folder"
    ambiguous_root.mkdir()
    (ambiguous_root / "one.sqlite").write_bytes(b"")
    (ambiguous_root / "two.sqlite").write_bytes(b"")
    choices = [str(empty_root), str(ambiguous_root)]

    monkeypatch.setattr(
        QFileDialog,
        "getExistingDirectory",
        staticmethod(lambda *_args, **_kwargs: choices.pop(0)),
    )

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window._open_project_dialog()
        assert "No project database found" in window.statusBar().currentMessage()
        assert window.event_service is None

        window._open_project_dialog()
        assert "Multiple project databases found" in window.statusBar().currentMessage()
        assert window.event_service is None
    finally:
        window.close()
        QApplication.processEvents()


def test_project_open_fails_when_raw_coordinates_copy_source_missing(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "match.sqlite"
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.new_project_path(db_path, raw_coordinates_path=tmp_path / "missing.json")
        wait_idle(
            qtbot,
            window,
            lambda: "Project open failed" in window.statusBar().currentMessage(),
        )
        assert "Raw coordinates file not found" in window.statusBar().currentMessage()
        assert window.event_service is None
    finally:
        window.close()
        QApplication.processEvents()


def test_find_project_video_returns_single_video_only(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    assert find_project_video(empty) is None
    assert find_project_video(tmp_path / "missing") is None

    single = tmp_path / "single"
    single.mkdir()
    clip = single / "match_clip.mp4"
    clip.write_bytes(b"data")
    assert find_project_video(single) == clip

    multiple = tmp_path / "multiple"
    multiple.mkdir()
    (multiple / "first_half.mp4").write_bytes(b"a")
    (multiple / "second_half.mp4").write_bytes(b"b")
    assert find_project_video(multiple) is None


def test_structured_project_root_discovers_data_input_output_assets(tmp_path: Path) -> None:
    match_root = tmp_path / "match"
    video_dir = match_root / "input" / "videos"
    events_dir = match_root / "input" / "events"
    video_dir.mkdir(parents=True)
    events_dir.mkdir(parents=True)
    (match_root / "output").mkdir()
    csv_path = events_dir / "match-event-data.csv"
    csv_path.write_bytes(b"half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n")
    first_half = video_dir / "match-上半场.mp4"
    second_half = video_dir / "match-下半场.mp4"
    first_half.write_bytes(b"a")
    second_half.write_bytes(b"b")
    json_path, _ = write_detection_file(
        match_root / "input" / "detections", sample_reference_frames()
    )

    assert is_structured_project_root(match_root) is True
    assert find_project_database(match_root) is None
    db_path = default_project_database_path(match_root)
    assert db_path == match_root / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_bytes(b"")
    assert find_project_database(match_root) == db_path
    assert project_root_for(db_path) == match_root.resolve()
    assert default_project_database_path(match_root) == db_path
    assert project_events_csv_path(match_root, "match") == csv_path
    assert sanitize_project_filename('A/B:C*?"<>|') == "A_B_C______"
    assert find_project_detection(match_root) == json_path
    assert find_project_video(match_root) == first_half
    assert find_project_events_csv(match_root) == csv_path

    empty_match = tmp_path / "empty_match"
    (empty_match / "input" / "events").mkdir(parents=True)
    (empty_match / "output").mkdir()
    assert project_events_csv_path(empty_match, "match") == (
        empty_match / "input" / "events" / "match-event-data.csv"
    )

    legacy_events_match = tmp_path / "legacy_events_match"
    (legacy_events_match / "input" / "events").mkdir(parents=True)
    (legacy_events_match / "output").mkdir()
    legacy_events_db = legacy_events_match / "input" / "events" / "project.sqlite"
    legacy_events_db.write_bytes(b"")
    assert find_project_database(legacy_events_match) == legacy_events_db
    assert project_root_for(legacy_events_db) == legacy_events_match.resolve()

    preferred_match = tmp_path / "preferred_match"
    (preferred_match / "input" / "events").mkdir(parents=True)
    (preferred_match / "output").mkdir()
    (preferred_match / "input" / "events" / "project.sqlite").write_bytes(b"old")
    (preferred_match / "data").mkdir()
    preferred_db = preferred_match / "data" / "project.sqlite"
    preferred_db.write_bytes(b"new")
    assert find_project_database(preferred_match) == preferred_db
    assert project_root_for(preferred_db) == preferred_match.resolve()

    legacy_match = tmp_path / "legacy_match"
    (legacy_match / "input" / "events").mkdir(parents=True)
    legacy_db = legacy_match / "output" / "annotation" / "project.sqlite"
    legacy_db.parent.mkdir(parents=True)
    legacy_db.write_bytes(b"")
    assert find_project_database(legacy_match) == legacy_db
    assert project_root_for(legacy_db) == legacy_match.resolve()


def test_structured_detection_falls_back_to_output_annotation_half(tmp_path: Path) -> None:
    match_root = tmp_path / "match"
    (match_root / "input").mkdir(parents=True)
    (match_root / "output").mkdir()
    json_path, _ = write_detection_file(
        match_root / "output" / "annotation" / "first_half",
        sample_reference_frames(),
    )
    assert find_project_detection(match_root) == json_path
    assert find_project_events_csv(match_root) is None


def test_copy_detection_assets_structured_root_uses_input_detections(tmp_path: Path) -> None:
    match_root = tmp_path / "match"
    (match_root / "input").mkdir(parents=True)
    (match_root / "output").mkdir()
    source_dir = tmp_path / "source"
    json_path, _ = write_detection_file(source_dir, sample_reference_frames())
    copied = copy_detection_assets(json_path, match_root)
    assert copied == match_root / "input" / "detections" / PROJECT_DETECTION_FILENAME
    assert (match_root / "input" / "detections" / PROJECT_METADATA_FILENAME).is_file()
    assert find_project_detection(match_root) == copied


def test_open_project_dialog_loads_structured_match_folder(
    qtbot, monkeypatch, templates_path: Path, tmp_path: Path
) -> None:
    match_root = tmp_path / "match"
    (match_root / "input" / "videos").mkdir(parents=True)
    events_dir = match_root / "input" / "events"
    events_dir.mkdir(parents=True)
    (match_root / "output").mkdir()
    (match_root / "data").mkdir()
    (match_root / "data" / "config.json").write_text(
        '{"team_names": {"1": "阿坝", "2": "广元"}}', encoding="utf-8"
    )
    csv_path = events_dir / "match-event-data.csv"
    csv_path.write_bytes(
        b"half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n"
        b"1,0,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
    )
    json_path, _ = write_detection_file(
        match_root / "input" / "detections", sample_reference_frames()
    )

    def fake_get_existing_directory(*_args, **_kwargs):
        return str(match_root)

    def fail_file_dialog(*_args, **_kwargs):
        raise AssertionError("file dialogs should not be opened after choosing the project root")

    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", staticmethod(fake_get_existing_directory)
    )
    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(fail_file_dialog))
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fail_file_dialog))

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window._open_project_dialog()
        wait_idle(
            qtbot,
            window,
            lambda: window.event_service is not None and window.detection_index is not None,
        )
        db_path = match_root / "data" / "project.sqlite"
        assert db_path.is_file()
        assert window.active_project_path == db_path
        assert window.event_service is not None
        assert window.event_service.project.name == "match"
        assert window.event_service.event_count() == 1
        assert window.detection_dataset is not None
        assert Path(window.detection_dataset.source_path).resolve() == json_path.resolve()
        assert window.workspace_warnings == ()
        assert window.autosave_output_path() == csv_path
        combo = window.event_editor.field_widget("team")
        assert combo is not None
        assert combo.itemText(combo.findData(1)) == "1 — 阿坝"
        assert combo.itemText(combo.findData(2)) == "2 — 广元"
        assert "2 — 广元" in window.event_table.row_texts(0)
        assert window.run_autosave_now() is True
        wait_idle(qtbot, window)
        assert len(list(events_dir.glob("*.csv"))) == 1
        lines = csv_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2
        assert lines[1].startswith("1,")
        assert ",2,7,17.5,34.9,11,40.5,22.1,pass," in lines[1]
        window.flush_workspace_state()
    finally:
        window.close()
        QApplication.processEvents()

    reopened = MainWindow(templates_path=templates_path)
    qtbot.addWidget(reopened)
    reopened.show()
    try:
        reopened.open_project_path(db_path)
        wait_idle(
            qtbot,
            reopened,
            lambda: reopened.event_service is not None and reopened.detection_index is not None,
        )
        assert reopened.event_service is not None
        assert reopened.event_service.event_count() == 1
    finally:
        reopened.close()
        QApplication.processEvents()


def test_opening_project_auto_loads_single_root_video(
    qtbot, templates_path: Path, tmp_path: Path, synthetic_video: Path
) -> None:
    project_root = tmp_path / "project_with_video"
    project_root.mkdir()
    db_path = project_root / "match.sqlite"
    EventService.open(db_path, project_name="Root video")
    root_video = project_root / "match_clip.mp4"
    shutil.copy2(synthetic_video, root_video)

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        wait_idle(
            qtbot,
            window,
            lambda: (
                window.event_service is not None
                and window._metadata is not None
                and window.frame_label.text() == "Frame 0"
            ),
        )
        assert Path(window._metadata.path).resolve() == root_video.resolve()
        assert window.video_canvas.has_frame
        stored = window.event_service.workspace_state() if window.event_service else None
        assert stored is None or stored.get("video_path") is None
    finally:
        window.close()
        QApplication.processEvents()
