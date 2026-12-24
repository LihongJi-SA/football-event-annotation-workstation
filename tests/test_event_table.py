from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QHeaderView

from app.annotation.event_model import EventRecord
from app.annotation.schema import load_event_schema
from app.ui.event_table import EVENT_ID_ROLE, EventTableWidget


def make_event(event_id: int, **overrides) -> EventRecord:
    values = dict(
        id=event_id,
        project_id=1,
        half=1,
        frame_index=1234,
        match_time_ms=15_200,
        event_type="pass",
        team=2,
        from_player=7,
        from_x=17.5,
        from_y=34.9,
        to_player=11,
        to_x=40.5,
        to_y=22.1,
        record_version=1,
    )
    values.update(overrides)
    return EventRecord(**values)


def make_table(qtbot) -> EventTableWidget:
    table = EventTableWidget(load_event_schema())
    qtbot.addWidget(table)
    table.show()
    QApplication.processEvents()
    return table


def click_row(qtbot, table: EventTableWidget, row: int) -> None:
    item = table.item(row, 0)
    assert item is not None
    rect = table.visualItemRect(item)
    qtbot.mouseClick(
        table.viewport(),
        Qt.MouseButton.LeftButton,
        pos=rect.center(),
    )
    QApplication.processEvents()


def test_initial_table_has_schema_headers_without_new_event_row(qtbot) -> None:
    table = make_table(qtbot)
    headers = [table.horizontalHeaderItem(column).text() for column in range(table.columnCount())]
    assert headers == [
        "Count",
        "Half",
        "Frame",
        "Match time",
        "Team",
        "From",
        "From x",
        "From y",
        "To",
        "To x",
        "To y",
        "Event",
        "Score",
    ]
    assert table.rowCount() == 0
    assert table.event_count() == 0
    assert table.selected_event_id() is None
    assert table.current_row() == -1
    assert table.editTriggers() == (
        table.EditTrigger.DoubleClicked | table.EditTrigger.EditKeyPressed
    )
    assert table.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
    header = table.horizontalHeader()
    assert header.stretchLastSection() is False
    assert header.textElideMode() == Qt.TextElideMode.ElideNone
    metrics = header.fontMetrics()
    for column in range(table.columnCount()):
        assert header.sectionResizeMode(column) == QHeaderView.ResizeMode.Interactive
        label = table.horizontalHeaderItem(column).text()
        assert table.columnWidth(column) >= metrics.horizontalAdvance(label)


def test_columns_fill_viewport_evenly_and_fit_full_header_and_values(qtbot) -> None:
    table = make_table(qtbot)
    table.resize(1020, 160)
    QApplication.processEvents()
    table.set_team_labels({"2": "凉山"})
    table.set_events([make_event(1, from_x=105.123, from_y=34.9, to_x=40.5, to_y=22.1)])
    QApplication.processEvents()
    header = table.horizontalHeader()
    widths = [table.columnWidth(column) for column in range(table.columnCount())]
    assert sum(widths) == table.viewport().width()
    for column in range(table.columnCount()):
        label = table.horizontalHeaderItem(column).text()
        assert table.columnWidth(column) >= header.sectionSizeHint(column)
        assert table.columnWidth(column) >= header.fontMetrics().horizontalAdvance(label)
        assert table.columnWidth(column) >= table.sizeHintForColumn(column)
    assert table.row_texts(0)[6:11] == ["105.12", "34.90", "11", "40.50", "22.10"]
    table.resize(500, 160)
    QApplication.processEvents()
    for column in range(table.columnCount()):
        assert table.columnWidth(column) >= table.sizeHintForColumn(column)


def test_table_columns_are_interactively_resizable_and_keep_widths(qtbot) -> None:
    table = make_table(qtbot)
    table.resize(900, 160)
    QApplication.processEvents()
    table.set_events([make_event(1), make_event(2)])
    QApplication.processEvents()
    header = table.horizontalHeader()
    assert table.columnWidth(0) > 0
    header.resizeSection(0, 137)
    QApplication.processEvents()
    assert table.columnWidth(0) == 137
    last = table.columnCount() - 1
    header.resizeSection(last, 91)
    QApplication.processEvents()
    assert table.columnWidth(last) == 91
    table.set_events([make_event(3)])
    QApplication.processEvents()
    assert table.columnWidth(0) == 137
    assert table.columnWidth(last) == 91


def test_set_events_formats_rows_and_sorts_newest_collected_first(qtbot) -> None:
    table = make_table(qtbot)
    events = [
        make_event(2, match_time_ms=45_000, event_type="shot", team=1, score=1),
        make_event(5, half=2, match_time_ms=97_400, event_type="cross", score=0),
    ]
    table.set_events(events)
    assert table.rowCount() == 2
    assert table.event_count() == 2
    assert table.row_for_event(5) == 0
    assert table.row_for_event(2) == 1
    assert table.row_for_event(999) == -1
    assert table.event_id_for_row(-1) is None
    assert table.event_id_for_row(0) == 5
    assert table.event_id_for_row(1) == 2
    assert table.event_id_for_row(2) is None
    assert table.row_texts(0)[:4] == ["2", "2", "1234", "01:37"]
    assert table.row_texts(1) == [
        "1",
        "1",
        "1234",
        "00:45",
        "1",
        "7",
        "17.50",
        "34.90",
        "11",
        "40.50",
        "22.10",
        "shot",
        "1",
    ]
    assert table.item(0, 0).data(EVENT_ID_ROLE) == 5
    assert table.current_row() == -1
    assert table.selected_event_id() is None


def test_count_column_is_newest_first_and_not_editable(qtbot) -> None:
    table = make_table(qtbot)
    schema = load_event_schema()
    assert table.horizontalHeaderItem(0).text() == "Count"
    assert table.horizontalHeaderItem(1).text() == schema.table_fields()[0].label
    table.set_events([make_event(1), make_event(2), make_event(3)])
    assert [table.item(row, 0).text() for row in range(3)] == ["3", "2", "1"]
    count_item = table.item(0, 0)
    assert not (count_item.flags() & Qt.ItemFlag.ItemIsEditable)
    edits: list[tuple[int, str, str]] = []
    table.eventFieldEdited.connect(
        lambda event_id, field, text: edits.append((event_id, field, text))
    )
    count_item.setText("99")
    QApplication.processEvents()
    assert edits == []
    table.set_events([make_event(3), make_event(1)])
    assert [table.item(row, 0).text() for row in range(2)] == ["2", "1"]
    assert table.item(0, 0).data(EVENT_ID_ROLE) == 3


def test_set_events_orders_by_created_at_then_id_descending(qtbot) -> None:
    table = make_table(qtbot)
    table.set_events(
        [
            make_event(9, created_at="2026-12-24T10:00:01+00:00"),
            make_event(3, created_at="2026-12-24T10:00:05+00:00"),
            make_event(4, created_at="2026-12-24T10:00:05+00:00"),
        ]
    )
    assert [table.event_id_for_row(row) for row in range(table.rowCount())] == [4, 3, 9]


def test_scroll_to_top_shows_newest_row(qtbot) -> None:
    table = make_table(qtbot)
    table.resize(900, 120)
    table.set_events([make_event(index) for index in range(1, 20)])
    QApplication.processEvents()
    assert table.verticalScrollBar().maximum() > 0
    table.verticalScrollBar().setValue(table.verticalScrollBar().maximum())
    QApplication.processEvents()
    assert table.verticalScrollBar().value() > 0
    table.scroll_to_top()
    QApplication.processEvents()
    assert table.verticalScrollBar().value() == 0


def test_clicking_rows_emits_selection_once_per_change(qtbot) -> None:
    table = make_table(qtbot)
    table.set_events([make_event(1), make_event(2)])
    selected: list[int] = []
    table.eventSelected.connect(selected.append)

    click_row(qtbot, table, 0)
    assert selected == [2]
    click_row(qtbot, table, 0)
    assert selected == [2]
    click_row(qtbot, table, 1)
    assert selected == [2, 1]
    assert table.selected_event_id() == 1

    table.clear_selection()
    assert table.selected_event_id() is None
    assert table.current_row() == -1
    click_row(qtbot, table, 0)
    assert selected == [2, 1, 2]


def test_keyboard_current_cell_change_selects_existing_event(qtbot) -> None:
    table = make_table(qtbot)
    table.set_events([make_event(1), make_event(2)])
    selected: list[int] = []
    table.eventSelected.connect(selected.append)
    table.setCurrentCell(0, 0)
    QApplication.processEvents()
    assert selected == [2]
    table.setCurrentCell(1, 0)
    QApplication.processEvents()
    assert selected == [2, 1]
    table.setCurrentCell(-1, -1)
    QApplication.processEvents()
    assert selected == [2, 1]


def test_programmatic_selection_is_silent_and_preserved_across_refresh(qtbot) -> None:
    table = make_table(qtbot)
    selected: list[int] = []
    table.eventSelected.connect(selected.append)
    first = [make_event(1), make_event(2)]
    table.set_events(first)
    assert table.select_event_id(2) is True
    assert table.select_event_id(999) is False
    assert table.selected_event_id() == 2
    assert selected == []

    table.set_events([make_event(3), make_event(2), make_event(1)])
    assert table.selected_event_id() == 2
    assert table.row_for_event(2) == 1

    table.set_events([make_event(3)])
    assert table.selected_event_id() is None
    assert table.current_row() == -1

    table.select_event_id(3)
    table.select_new_row()
    assert table.selected_event_id() is None
    assert selected == []


def test_cell_edit_emits_field_edit_and_repopulation_is_silent(qtbot) -> None:
    table = make_table(qtbot)
    table.set_events([make_event(1), make_event(2)])
    edits: list[tuple[int, str, str]] = []
    table.eventFieldEdited.connect(
        lambda event_id, field, text: edits.append((event_id, field, text))
    )
    item = table.item(0, 5)
    assert item is not None
    item.setText("9")
    QApplication.processEvents()
    assert edits == [(2, "from", "9")]
    table.set_events([make_event(2, from_player=9, record_version=2)])
    QApplication.processEvents()
    assert edits == [(2, "from", "9")]


def test_context_menu_for_row_emits_delete_requested_for_event(qtbot) -> None:
    table = make_table(qtbot)
    table.set_events([make_event(1), make_event(2)])
    deleted: list[int] = []
    table.deleteRequested.connect(deleted.append)
    assert table.context_menu_for_row(-1) is None
    assert table.context_menu_for_row(2) is None
    menu = table.context_menu_for_row(0)
    assert menu is not None
    actions = menu.actions()
    assert [action.text() for action in actions] == ["Delete event #2"]
    actions[0].trigger()
    QApplication.processEvents()
    assert deleted == [2]


def test_sort_by_frame_orders_rows_and_preserves_collection_counts(qtbot) -> None:
    table = make_table(qtbot)
    events = [
        make_event(
            1, half=1, frame_index=300, match_time_ms=10_000, created_at="2026-12-24T10:00:03"
        ),
        make_event(
            2, half=1, frame_index=100, match_time_ms=3_000, created_at="2026-12-24T10:00:01"
        ),
        make_event(
            3, half=1, frame_index=500, match_time_ms=16_000, created_at="2026-12-24T10:00:02"
        ),
        make_event(
            4, half=2, frame_index=50, match_time_ms=91_000, created_at="2026-12-24T10:00:04"
        ),
        make_event(
            5, half=1, frame_index=None, match_time_ms=20_000, created_at="2026-12-24T10:00:05"
        ),
    ]
    table.set_events(events)
    assert [table.event_id_for_row(row) for row in range(5)] == [5, 4, 1, 3, 2]
    assert [table.item(row, 0).text() for row in range(5)] == ["5", "4", "3", "2", "1"]
    table.select_event_id(3)

    table.sort_by_frame()
    assert [table.event_id_for_row(row) for row in range(5)] == [4, 3, 1, 2, 5]
    assert [table.item(row, 0).text() for row in range(5)] == ["4", "2", "3", "1", "5"]
    assert table.selected_event_id() == 3

    table.set_events(
        [
            *events,
            make_event(
                6,
                half=1,
                frame_index=150,
                match_time_ms=5_000,
                created_at="2026-12-24T10:00:06",
            ),
        ]
    )
    assert [table.event_id_for_row(row) for row in range(6)] == [4, 3, 1, 6, 2, 5]
    assert [table.item(row, 0).text() for row in range(6)] == ["4", "2", "3", "6", "1", "5"]
    assert table.selected_event_id() == 3

    table.set_display_order("collection")
    assert [table.event_id_for_row(row) for row in range(6)] == [6, 5, 4, 1, 3, 2]
    assert table.selected_event_id() == 3


def test_sort_by_frame_breaks_ties_by_match_time_then_id(qtbot) -> None:
    table = make_table(qtbot)
    table.set_events(
        [
            make_event(9, half=1, frame_index=100, match_time_ms=5_000),
            make_event(4, half=1, frame_index=100, match_time_ms=5_000),
            make_event(7, half=1, frame_index=100, match_time_ms=4_000),
        ]
    )
    table.sort_by_frame()
    assert [table.event_id_for_row(row) for row in range(3)] == [9, 4, 7]
