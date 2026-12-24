from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from app.core.logging import setup_logging
from app.core.paths import APP_ICON_PATH, DEFAULT_DATA_DIR
from app.main_window import MainWindow
from app.ui.responsive import apply_app_stylesheet


def _build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Football Event Annotation Workstation")
    parser.add_argument(
        "--no-infer",
        type=int,
        choices=(0, 1),
        default=0,
        help=(
            "Set to 1 to disable all match processing/inference and enable local file "
            "path inputs for project, video, detection JSON, and metadata files. Default 0 "
            "keeps the existing behavior."
        ),
    )
    return parser


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    args, _unknown = _build_argument_parser().parse_known_args(argv)
    return args


def main(argv: Sequence[str] | None = None) -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    parser = _build_argument_parser()
    args, qt_args = parser.parse_known_args(raw_args)
    mac_mode = args.no_infer == 1
    setup_logging(log_file=DEFAULT_DATA_DIR / "logs" / "app.log")
    app = QApplication([sys.argv[0], *qt_args])
    font = app.font()
    font.setFamily("Cascadia Mono")
    if font.pointSizeF() > 0:
        font.setPointSizeF(font.pointSizeF() + 1.0)
    elif font.pixelSize() > 0:
        font.setPixelSize(font.pixelSize() + 1)
    app.setFont(font)
    apply_app_stylesheet(app)
    app.setApplicationName("Football Event Annotation Workstation")
    app_icon = QIcon(str(APP_ICON_PATH))
    app.setWindowIcon(app_icon)
    window = MainWindow(mac_mode=mac_mode)
    window.setWindowIcon(app_icon)
    window.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
