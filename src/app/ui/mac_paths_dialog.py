from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QGridLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class MacPathsDialog(QDialog):
    loadProjectRoot = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("MacPathsDialog")
        self.setWindowTitle("Project Folder")
        self.setModal(False)
        self.resize(620, 140)
        self._build_ui()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(6)
        grid = QGridLayout()
        grid.setHorizontalSpacing(6)
        grid.setVerticalSpacing(6)
        self.project_root_edit = QLineEdit(self)
        self.project_root_edit.setObjectName("project_root_edit")
        self.project_root_edit.setPlaceholderText("Path to project folder")
        self.project_root_browse_button = QPushButton("Browse...", self)
        self.project_root_browse_button.setObjectName("project_root_browse_button")
        self.project_root_browse_button.clicked.connect(self._browse_project_root)
        self.project_root_load_button = QPushButton("Load", self)
        self.project_root_load_button.setObjectName("project_root_load_button")
        self.project_root_load_button.clicked.connect(self._load_project_root)
        grid.addWidget(QLabel("Project folder", self), 0, 0)
        grid.addWidget(self.project_root_edit, 0, 1)
        grid.addWidget(self.project_root_browse_button, 0, 2)
        grid.addWidget(self.project_root_load_button, 0, 3)
        grid.setColumnStretch(1, 1)
        layout.addLayout(grid)
        self.error_label = QLabel("", self)
        self.error_label.setObjectName("error_label")
        self.error_label.setWordWrap(True)
        self.error_label.setVisible(False)
        layout.addWidget(self.error_label)
        layout.addStretch(1)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, self)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def set_project_root(self, path: str) -> None:
        self.project_root_edit.setText(path)

    def set_error(self, message: str) -> None:
        self.error_label.setText(message)
        self.error_label.setVisible(bool(message))

    def clear_error(self) -> None:
        self.error_label.clear()
        self.error_label.setVisible(False)

    def focus_path(self, name: str = "project_root") -> None:
        if name != "project_root":
            return
        self.project_root_edit.setFocus()
        self.project_root_edit.selectAll()

    @staticmethod
    def _directory_start(text: str) -> str:
        value = text.strip()
        if not value:
            return ""
        path = Path(value).expanduser()
        if path.is_dir():
            return str(path)
        if path.parent.is_dir():
            return str(path.parent)
        return ""

    def _browse_project_root(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self,
            "Choose project folder",
            self._directory_start(self.project_root_edit.text()),
        )
        if directory:
            self.project_root_edit.setText(directory)

    def _load_project_root(self) -> None:
        value = self.project_root_edit.text().strip()
        if not value:
            self.set_error("Enter a project folder path.")
            return
        self.clear_error()
        self.loadProjectRoot.emit(value)
