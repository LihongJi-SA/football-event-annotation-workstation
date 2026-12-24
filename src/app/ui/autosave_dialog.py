from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from app.ui.responsive import fit_dialog_size

AUTOSAVE_INTERVAL_MIN = 1
AUTOSAVE_INTERVAL_MAX = 1440


class AutoSaveDialog(QDialog):
    settingsAccepted = Signal(bool, int)

    def __init__(
        self,
        parent=None,
        *,
        enabled: bool = True,
        interval_minutes: int = 5,
        output_path: str = "",
        last_status: str = "",
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Auto-save Events CSV")
        fit_dialog_size(self, 460, 220, minimum_width=420, minimum_height=200)

        layout = QVBoxLayout(self)
        note = QLabel(
            "Automatically export the project's events to the same legacy CSV file used by "
            "Export Events CSV while you annotate. Match folders write to input/events and "
            "replace the existing single event CSV atomically; flat projects write to the "
            "project root.",
            self,
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        self.enabled_checkbox = QCheckBox("Enable automatic CSV export", self)
        self.enabled_checkbox.setChecked(bool(enabled))
        layout.addWidget(self.enabled_checkbox)

        interval_row = QHBoxLayout()
        interval_row.addWidget(QLabel("Interval:", self))
        self.interval_spin = QSpinBox(self)
        self.interval_spin.setRange(AUTOSAVE_INTERVAL_MIN, AUTOSAVE_INTERVAL_MAX)
        self.interval_spin.setSuffix(" min")
        self.interval_spin.setValue(
            max(AUTOSAVE_INTERVAL_MIN, min(AUTOSAVE_INTERVAL_MAX, int(interval_minutes)))
        )
        interval_row.addWidget(self.interval_spin)
        interval_row.addStretch(1)
        layout.addLayout(interval_row)

        self.output_label = QLabel(self)
        self.output_label.setWordWrap(True)
        layout.addWidget(self.output_label)
        self.last_status_label = QLabel(self)
        self.last_status_label.setWordWrap(True)
        layout.addWidget(self.last_status_label)
        self.set_output_path(output_path)
        self.set_last_status(last_status)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.save_button = QPushButton("Save", self)
        self.save_button.clicked.connect(self._accept_settings)
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.cancel_button)
        layout.addLayout(buttons)

        self.enabled_checkbox.toggled.connect(self.interval_spin.setEnabled)
        self.interval_spin.setEnabled(self.enabled_checkbox.isChecked())

    def set_output_path(self, path: str) -> None:
        if path:
            self.output_label.setText(f"Output file: {path}")
        else:
            self.output_label.setText("Output file: open a project to choose an output file.")

    def set_last_status(self, text: str) -> None:
        self.last_status_label.setText(text or "Last auto-save: not run yet.")

    def set_last_status_text(self, text: str) -> None:
        self.set_last_status(text)

    @property
    def enabled(self) -> bool:
        return bool(self.enabled_checkbox.isChecked())

    @property
    def interval_minutes(self) -> int:
        return int(self.interval_spin.value())

    def _accept_settings(self) -> None:
        self.settingsAccepted.emit(self.enabled, self.interval_minutes)
        self.accept()
