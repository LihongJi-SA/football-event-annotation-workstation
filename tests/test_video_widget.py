from __future__ import annotations

import numpy as np
import pytest
from PySide6.QtCore import QPointF

from app.ui.video_widget import (
    VideoCanvas,
    letterbox_rect,
    video_bbox_to_widget_rect,
    video_to_widget_point,
    widget_to_video_point,
)
from app.video.decoder import DecodedFrame


def make_frame(width: int = 64, height: int = 48) -> DecodedFrame:
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:] = 128
    return DecodedFrame(
        index=0,
        pts=0,
        pts_time=0.0,
        elapsed=0.0,
        width=width,
        height=height,
        rgb=rgb,
    )


def test_letterbox_rect_aspect_preserved() -> None:
    assert letterbox_rect(800, 600, 64, 48) == pytest.approx((0.0, 0.0, 800.0, 600.0))
    assert letterbox_rect(800, 800, 64, 48) == pytest.approx((0.0, 100.0, 800.0, 600.0))
    x, y, w, h = letterbox_rect(1000, 500, 64, 48)
    assert (x, y) == pytest.approx((500 - 500 * 4 / 3 / 2, 0.0))
    assert w == pytest.approx(500 * 4 / 3)
    assert h == pytest.approx(500.0)
    assert letterbox_rect(0, 600, 64, 48) == (0.0, 0.0, 0.0, 0.0)
    assert letterbox_rect(800, 600, 0, 48) == (0.0, 0.0, 0.0, 0.0)


def test_widget_to_video_point_maps_only_inside_letterbox() -> None:
    assert widget_to_video_point(400, 400, 800, 800, 64, 48) == pytest.approx((32.0, 24.0))
    assert widget_to_video_point(0, 100, 800, 800, 64, 48) == pytest.approx((0.0, 0.0))
    assert widget_to_video_point(799.9, 699.9, 800, 800, 64, 48) == pytest.approx((63.992, 47.992))
    assert widget_to_video_point(400, 50, 800, 800, 64, 48) is None
    assert widget_to_video_point(400, 700, 800, 800, 64, 48) is None
    assert widget_to_video_point(800, 400, 800, 800, 64, 48) is None
    assert widget_to_video_point(-1, 400, 800, 800, 64, 48) is None
    assert widget_to_video_point(10, 10, 800, 800, 0, 0) is None


def test_video_to_widget_point_and_bbox_roundtrip_across_container_sizes() -> None:
    assert video_to_widget_point(0, 0, 800, 800, 64, 48) == pytest.approx((0.0, 100.0))
    assert video_to_widget_point(32, 24, 800, 800, 64, 48) == pytest.approx((400.0, 400.0))
    assert video_to_widget_point(64, 48, 800, 800, 64, 48) == pytest.approx((800.0, 700.0))
    assert video_to_widget_point(0, 0, 800, 800, 0, 0) is None
    assert video_to_widget_point(0, 0, 0, 800, 64, 48) is None

    for container in ((800, 800), (1000, 500), (400, 400), (1280, 720)):
        for video_point in ((0.0, 0.0), (10.0, 20.0), (32.0, 24.0), (63.0, 47.0)):
            widget_point = video_to_widget_point(*video_point, *container, 64, 48)
            assert widget_point is not None
            roundtrip = widget_to_video_point(*widget_point, *container, 64, 48)
            assert roundtrip == pytest.approx(video_point)

    rect = video_bbox_to_widget_rect((16, 12, 48, 36), 800, 800, 64, 48)
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == pytest.approx(
        (200.0, 250.0, 400.0, 300.0)
    )
    assert video_bbox_to_widget_rect((0, 0, 1, 1), 800, 800, 0, 0).isNull()


def test_video_canvas_maps_coordinates_with_letterbox(qtbot) -> None:
    canvas = VideoCanvas()
    qtbot.addWidget(canvas)
    canvas.resize(400, 400)
    canvas.show()
    assert not canvas.has_frame
    assert canvas.frame_size() == (0, 0)
    assert canvas.video_rect().width() == 0.0

    canvas.set_frame(make_frame(64, 48))
    assert canvas.has_frame
    assert canvas.frame_size() == (64, 48)
    rect = canvas.video_rect()
    assert (rect.x(), rect.y(), rect.width(), rect.height()) == pytest.approx(
        (0.0, 50.0, 400.0, 300.0)
    )
    assert canvas.widget_to_video_point(QPointF(200, 200)) == pytest.approx((32.0, 24.0))
    assert canvas.widget_to_video_point(QPointF(200, 10)) is None
    mapped = canvas.video_to_widget_point(32.0, 24.0)
    assert mapped is not None
    assert (mapped.x(), mapped.y()) == pytest.approx((200.0, 200.0))
    bbox_rect = canvas.video_bbox_to_widget_rect((16, 12, 48, 36))
    assert (bbox_rect.x(), bbox_rect.y(), bbox_rect.width(), bbox_rect.height()) == (
        pytest.approx((100.0, 125.0, 200.0, 150.0))
    )

    canvas.clear()
    assert not canvas.has_frame
    assert canvas.frame_size() == (0, 0)
