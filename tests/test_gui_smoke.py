from __future__ import annotations

from app.main_window import APP_TITLE, MainWindow


def test_main_window_constructs(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        assert window.windowTitle() == APP_TITLE
        assert window.statusBar().currentMessage() == "Not connected to a project."
        assert window.centralWidget() is not None
        assert window.video_canvas is not None
        assert window.timeline_widget is not None
        assert window.play_button.text() == "Play"
    finally:
        window.close()
