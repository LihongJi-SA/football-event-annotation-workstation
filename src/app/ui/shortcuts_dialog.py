from __future__ import annotations

from PySide6.QtCore import QKeyCombination, Qt, Signal
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from app.core.shortcuts import (
    SHORTCUT_GROUPS,
    SHORTCUT_SPECS,
    canonical_sequence,
    default_bindings,
    display_sequence,
    display_sequences,
    normalize_bindings,
    validate_shortcut_bindings,
)
from app.ui.responsive import fit_dialog_size, scaled_px

__all__ = ["SHORTCUT_GROUPS", "ShortcutBookDialog", "ShortcutCaptureButton"]


class ShortcutCaptureButton(QPushButton):
    sequenceCaptured = Signal(str)

    def __init__(self, display_text: str, parent=None) -> None:
        super().__init__(parent)
        self._idle_text = display_text or "Unassigned"
        self._capturing = False
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setToolTip(
            "Click, then press the new shortcut. Backspace/Delete clears it; Esc cancels."
        )
        self.clicked.connect(self._begin_capture)
        self.setText(self._idle_text)

    def is_capturing(self) -> bool:
        return self._capturing

    def set_display_text(self, display_text: str) -> None:
        self._idle_text = display_text or "Unassigned"
        if not self._capturing:
            self.setText(self._idle_text)

    def _begin_capture(self) -> None:
        self._capturing = True
        self.setText("Press shortcut...")
        self.setFocus(Qt.FocusReason.OtherFocusReason)

    def _cancel_capture(self) -> None:
        if self._capturing:
            self._capturing = False
            self.setText(self._idle_text)

    def focusOutEvent(self, event) -> None:
        self._cancel_capture()
        super().focusOutEvent(event)

    def keyPressEvent(self, event) -> None:
        if not self._capturing:
            super().keyPressEvent(event)
            return
        if event.isAutoRepeat():
            event.accept()
            return
        key = Qt.Key(event.key())
        modifier_keys = (
            Qt.Key.Key_Control,
            Qt.Key.Key_Shift,
            Qt.Key.Key_Alt,
            Qt.Key.Key_Meta,
            Qt.Key.Key_AltGr,
            Qt.Key.Key_Super_L,
            Qt.Key.Key_Super_R,
            Qt.Key.Key_CapsLock,
            Qt.Key.Key_NumLock,
            Qt.Key.Key_ScrollLock,
        )
        if key in modifier_keys:
            event.accept()
            return
        if key == Qt.Key.Key_Escape:
            self._cancel_capture()
            event.accept()
            return
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if key in (Qt.Key.Key_Backspace, Qt.Key.Key_Delete) and (
            modifiers == Qt.KeyboardModifier.NoModifier
        ):
            self._capturing = False
            self._idle_text = "Unassigned"
            self.setText(self._idle_text)
            self.sequenceCaptured.emit("")
            event.accept()
            return
        sequence = QKeySequence(QKeyCombination(modifiers, key)).toString(
            QKeySequence.SequenceFormat.PortableText
        )
        canonical = canonical_sequence(sequence)
        if not canonical:
            event.accept()
            return
        self._capturing = False
        self._idle_text = display_sequence(canonical)
        self.setText(self._idle_text)
        self.sequenceCaptured.emit(canonical)
        event.accept()


class ShortcutBookDialog(QDialog):
    shortcutsSaved = Signal(object)

    def __init__(self, parent=None, bindings: dict[str, tuple[str, ...]] | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Keyboard Shortcuts")
        fit_dialog_size(self, 640, 700, minimum_width=560, minimum_height=520)
        self._rows = tuple(SHORTCUT_SPECS)
        self._row_for_key = {spec.key: index for index, spec in enumerate(self._rows)}
        self._draft = normalize_bindings(default_bindings() if bindings is None else bindings)

        layout = QVBoxLayout(self)
        self.note_label = QLabel(
            "Click a shortcut to record a new key, press Backspace/Delete to clear it, "
            "or press Esc to cancel. Duplicate shortcuts are not allowed. Playback shortcuts "
            "work when no text field, drop-down, table, or list is focused; hold an arrow "
            "key to repeat its action.",
            self,
        )
        self.note_label.setWordWrap(True)
        layout.addWidget(self.note_label)

        self.table = QTableWidget(len(self._rows), 3, self)
        self.table.setHorizontalHeaderLabels(["Category", "Shortcut", "Action"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self._buttons: dict[str, ShortcutCaptureButton] = {}
        for row_index, spec in enumerate(self._rows):
            group_item = QTableWidgetItem(spec.group)
            shortcut_item = QTableWidgetItem("")
            action_item = QTableWidgetItem(spec.label)
            self.table.setItem(row_index, 0, group_item)
            self.table.setItem(row_index, 1, shortcut_item)
            self.table.setItem(row_index, 2, action_item)
            button = ShortcutCaptureButton(self._display_for_key(spec.key), self.table)
            button.setMinimumWidth(max(170, scaled_px(170, self)))
            button.clicked.connect(
                lambda _checked=False, key=spec.key: self._select_row_for_key(key)
            )
            button.sequenceCaptured.connect(
                lambda sequence, key=spec.key: self._on_sequence_captured(key, sequence)
            )
            self.table.setCellWidget(row_index, 1, button)
            self._buttons[spec.key] = button
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self.table, 1)

        self.error_label = QLabel("", self)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #ef4444;")
        layout.addWidget(self.error_label)
        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        layout.addWidget(self.status_label)

        buttons = QHBoxLayout()
        self.restore_selected_button = QPushButton("Reset Selected", self)
        self.restore_selected_button.setEnabled(False)
        self.restore_selected_button.clicked.connect(self._restore_selected_defaults)
        buttons.addWidget(self.restore_selected_button)
        self.restore_defaults_button = QPushButton("Restore Defaults", self)
        self.restore_defaults_button.clicked.connect(self._restore_all_defaults)
        buttons.addWidget(self.restore_defaults_button)
        buttons.addStretch(1)
        self.save_button = QPushButton("Save", self)
        self.save_button.clicked.connect(self._save_shortcuts)
        buttons.addWidget(self.save_button)
        self.close_button = QPushButton("Close", self)
        self.close_button.clicked.connect(self.close)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)
        self._refresh_validation()

    def _display_for_key(self, key: str) -> str:
        return display_sequences(self._draft.get(key, ()))

    def _select_row_for_key(self, key: str) -> None:
        row = self._row_for_key.get(key)
        if row is not None:
            self.table.selectRow(row)

    def _on_selection_changed(self) -> None:
        self.restore_selected_button.setEnabled(self.table.currentRow() >= 0)

    def _on_sequence_captured(self, key: str, sequence: str) -> None:
        self._draft[key] = (sequence,) if sequence else ()
        row = self._row_for_key[key]
        self._buttons[key].set_display_text(self._display_for_key(key))
        self.status_label.setText("")
        self.table.selectRow(row)
        self._refresh_validation()

    def _refresh_validation(self) -> None:
        error = validate_shortcut_bindings(self._draft)
        self.error_label.setText(error or "")
        self.save_button.setEnabled(error is None)

    def _restore_selected_defaults(self) -> None:
        row = self.table.currentRow()
        if row < 0 or row >= len(self._rows):
            return
        spec = self._rows[row]
        self._set_key_bindings(spec.key, spec.defaults)
        self.status_label.setText("")
        self._refresh_validation()

    def _restore_all_defaults(self) -> None:
        defaults = default_bindings()
        for spec in self._rows:
            self._set_key_bindings(spec.key, defaults[spec.key])
        self.status_label.setText("Defaults restored. Click Save to apply.")
        self._refresh_validation()

    def _set_key_bindings(self, key: str, sequences: tuple[str, ...]) -> None:
        self._draft[key] = tuple(sequences)
        self._buttons[key].set_display_text(self._display_for_key(key))

    def _save_shortcuts(self) -> None:
        error = validate_shortcut_bindings(self._draft)
        if error:
            self.error_label.setText(error)
            self.save_button.setEnabled(False)
            return
        self.shortcutsSaved.emit(
            {spec.key: tuple(self._draft.get(spec.key, ())) for spec in self._rows}
        )
        self.status_label.setText("Shortcuts applied.")

    @property
    def entries(self) -> tuple[tuple[str, str, str], ...]:
        return tuple(
            (spec.group, self._display_for_key(spec.key), spec.label) for spec in self._rows
        )

    @property
    def bindings(self) -> dict[str, tuple[str, ...]]:
        return {spec.key: tuple(self._draft.get(spec.key, ())) for spec in self._rows}

    def shortcut_button(self, key: str) -> ShortcutCaptureButton:
        return self._buttons[key]
