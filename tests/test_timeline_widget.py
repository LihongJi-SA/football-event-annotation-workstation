from __future__ import annotations

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from app.ui.timeline_widget import (
    TimelineWidget,
    clamp_ms,
    ms_to_x,
    normalize_ranges_ms,
    x_to_ms,
)


def test_clamp_ms() -> None:
    assert clamp_ms(-5, 1000) == 0
    assert clamp_ms(500, 1000) == 500
    assert clamp_ms(1500, 1000) == 1000
    assert clamp_ms(500, 0) == 0
    assert clamp_ms(500, -10) == 0


def test_ms_x_mapping_roundtrip_and_clamping() -> None:
    width = 428
    assert ms_to_x(0, 10_000, width) == pytest.approx(14.0)
    assert ms_to_x(10_000, 10_000, width) == pytest.approx(414.0)
    assert ms_to_x(5000, 10_000, width) == pytest.approx(214.0)
    assert x_to_ms(14.0, 10_000, width) == 0
    assert x_to_ms(414.0, 10_000, width) == 10_000
    assert x_to_ms(214.0, 10_000, width) == 5000
    assert x_to_ms(-100.0, 10_000, width) == 0
    assert x_to_ms(9999.0, 10_000, width) == 10_000
    assert ms_to_x(100, 0, width) == pytest.approx(14.0)
    assert x_to_ms(100.0, 0, width) == 0
    assert ms_to_x(100, 10_000, 20) == pytest.approx(14.0)


def test_timeline_state_and_clamping(qtbot) -> None:
    widget = TimelineWidget()
    qtbot.addWidget(widget)
    widget.resize(400, 48)
    widget.show()
    widget.set_duration_ms(10_000)
    widget.set_anchor_ms(45 * 60 * 1000)
    widget.set_value_ms(2500)
    assert widget.duration_ms == 10_000
    assert widget.anchor_ms == 45 * 60 * 1000
    assert widget.value_ms == 2500
    widget.set_value_ms(-50)
    assert widget.value_ms == 0
    widget.set_value_ms(99_999)
    assert widget.value_ms == 10_000
    widget.set_duration_ms(5000)
    assert widget.duration_ms == 5000
    assert widget.value_ms == 5000


def test_normalize_ranges_ms_clamps_sorts_and_merges() -> None:
    assert normalize_ranges_ms([(2000, 3000), (1000, 2500), (4000, 4000)], 10_000) == [(1000, 3000)]
    assert normalize_ranges_ms([(-100, 1500), (500, 2000), (9000, 12_000)], 10_000) == [
        (0, 2000),
        (9000, 10_000),
    ]
    assert normalize_ranges_ms([], 10_000) == []
    assert normalize_ranges_ms([(5000, 1000)], 10_000) == []


def test_timeline_processed_ranges_state_and_rendering(qtbot) -> None:
    widget = TimelineWidget()
    qtbot.addWidget(widget)
    widget.resize(400, 48)
    widget.show()
    widget.set_duration_ms(10_000)
    widget.set_processed_ranges([(4000, 6000), (2000, 3000), (2500, 4500), (9000, 12_000)])
    assert widget.processed_ranges_ms == ((2000, 6000), (9000, 10_000))

    image = widget.grab().toImage()
    y = int(round(widget._track_center_y()))
    processed_x = int(round(ms_to_x(3000, 10_000, widget.width())))
    unprocessed_x = int(round(ms_to_x(7500, 10_000, widget.width())))
    assert image.pixelColor(processed_x, y).name() == "#22c55e"
    assert image.pixelColor(unprocessed_x, y).name() != "#22c55e"
    assert image.pixelColor(processed_x, y - 9).name() != "#22c55e"

    widget.set_duration_ms(5000)
    assert widget.processed_ranges_ms == ((2000, 5000),)
    widget.set_processed_ranges(())
    assert widget.processed_ranges_ms == ()


def test_timeline_click_emits_seek_requested(qtbot) -> None:
    widget = TimelineWidget()
    qtbot.addWidget(widget)
    widget.resize(400, 48)
    widget.show()
    widget.set_duration_ms(10_000)
    requested: list[int] = []
    widget.seekRequested.connect(requested.append)

    target_x = int(round(ms_to_x(2500, 10_000, widget.width())))
    qtbot.mouseClick(
        widget,
        Qt.MouseButton.LeftButton,
        pos=QPoint(target_x, int(widget.height() * 0.4)),
    )
    assert requested
    assert requested[-1] == pytest.approx(2500, abs=40)
    assert widget.value_ms == requested[-1]


def test_timeline_drag_emits_progressive_seeks(qtbot) -> None:
    widget = TimelineWidget()
    qtbot.addWidget(widget)
    widget.resize(400, 48)
    widget.show()
    widget.set_duration_ms(10_000)
    requested: list[int] = []
    widget.seekRequested.connect(requested.append)

    y = widget.height() * 0.4
    start_x = ms_to_x(1000, 10_000, widget.width())
    mid_x = ms_to_x(5000, 10_000, widget.width())
    end_x = ms_to_x(9000, 10_000, widget.width())

    press = QMouseEvent(
        QEvent.Type.MouseButtonPress,
        QPointF(start_x, y),
        QPointF(start_x, y),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.mousePressEvent(press)
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(mid_x, y),
        QPointF(mid_x, y),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.mouseMoveEvent(move)
    release = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(end_x, y),
        QPointF(end_x, y),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    widget.mouseReleaseEvent(release)
    QApplication.processEvents()

    assert len(requested) >= 3
    assert requested[0] == pytest.approx(1000, abs=40)
    assert requested[1] == pytest.approx(5000, abs=40)
    assert requested[-1] == pytest.approx(9000, abs=40)
    assert widget.value_ms == requested[-1]
