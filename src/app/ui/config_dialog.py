from __future__ import annotations

import copy
import math
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.formation import POSITION_CODES
from app.project_config import TEAM_IDS
from app.ui.responsive import fit_dialog_size, scaled_px


class _NoWheelComboBox(QComboBox):
    def wheelEvent(self, event: QWheelEvent) -> None:
        event.ignore()


class ConfigDialog(QDialog):
    saveRequested = Signal(object)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Project Config")
        fit_dialog_size(self, 820, 620, minimum_width=640, minimum_height=440)
        self._config: dict = {}
        self._config_path: Path | None = None
        self._loaded = False
        self._busy = False

        layout = QVBoxLayout(self)
        info = QLabel(
            "Edit project config.json values used by team labels, formation figures, "
            "reports, and shot clips. Other sections and hints already in the file are preserved.",
            self,
        )
        info.setWordWrap(True)
        layout.addWidget(info)

        self.path_label = QLabel(self)
        self.path_label.setWordWrap(True)
        self.path_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.path_label)

        self.tabs = QTabWidget(self)
        layout.addWidget(self.tabs, 1)

        general = QWidget(self)
        grid = QGridLayout(general)
        grid.setColumnStretch(1, 1)
        self.team_name_edits: dict[str, QLineEdit] = {}
        for row, team_id in enumerate(TEAM_IDS):
            edit = QLineEdit(general)
            edit.setPlaceholderText(f"Team {team_id} display name, e.g. 阿坝")
            grid.addWidget(QLabel(f"Team {team_id} name:", general), row, 0)
            grid.addWidget(edit, row, 1)
            self.team_name_edits[team_id] = edit

        self.language_combo = QComboBox(general)
        self.language_combo.addItem("Chinese (中文)", 1)
        self.language_combo.addItem("English", 0)
        grid.addWidget(QLabel("Language:", general), 2, 0)
        grid.addWidget(self.language_combo, 2, 1)

        self.match_time_edit = QLineEdit(general)
        self.match_time_edit.setPlaceholderText(
            "e.g. 2026年11月28日 19:35 (blank prints an em dash)"
        )
        grid.addWidget(QLabel("Report match time:", general), 3, 0)
        grid.addWidget(self.match_time_edit, 3, 1)

        self.offset_edits: dict[str, QLineEdit] = {}
        offset_labels = {
            "first_half": "First-half offset (s):",
            "second_half": "Second-half offset (s):",
        }
        for row, half_key in enumerate(("first_half", "second_half"), start=4):
            edit = QLineEdit(general)
            edit.setPlaceholderText(
                "Signed seconds: video time - match time in half (e.g. 11 or -11); blank if unknown"
            )
            edit.setToolTip(
                "offset_seconds = video time - match time within the same half, in seconds.\n"
                "Positive when video time is ahead of the match clock (e.g. 11 for an 11 s "
                "gap); negative when video time is behind (e.g. -11). Blank if unknown."
            )
            grid.addWidget(QLabel(offset_labels[half_key], general), row, 0)
            grid.addWidget(edit, row, 1)
            self.offset_edits[half_key] = edit
        grid.setRowStretch(6, 1)
        self.tabs.addTab(general, "General")

        self.formation_tables: dict[str, QTableWidget] = {}
        self.add_row_buttons: dict[str, QPushButton] = {}
        self.remove_row_buttons: dict[str, QPushButton] = {}
        for team_id in TEAM_IDS:
            page = QWidget(self)
            page_layout = QVBoxLayout(page)
            note = QLabel(
                f"Team {team_id} lineup: player number and position. "
                "config.json stores the starting lineup; substitutions do not modify it. "
                "Leave the table empty if unknown.",
                page,
            )
            note.setWordWrap(True)
            page_layout.addWidget(note)
            table = QTableWidget(0, 2, page)
            table.setHorizontalHeaderLabels(["Player", "Pos"])
            table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
            table.verticalHeader().setVisible(False)
            table.horizontalHeader().setStretchLastSection(True)
            table.setColumnWidth(0, max(120, scaled_px(120, self)))
            page_layout.addWidget(table, 1)
            row_buttons = QHBoxLayout()
            add_button = QPushButton("Add Player", page)
            remove_button = QPushButton("Remove Selected", page)
            add_button.clicked.connect(
                lambda _checked=False, tid=team_id: self.add_formation_row(tid)
            )
            remove_button.clicked.connect(
                lambda _checked=False, tid=team_id: self.remove_selected_row(tid)
            )
            row_buttons.addWidget(add_button)
            row_buttons.addWidget(remove_button)
            row_buttons.addStretch(1)
            page_layout.addLayout(row_buttons)
            self.formation_tables[team_id] = table
            self.add_row_buttons[team_id] = add_button
            self.remove_row_buttons[team_id] = remove_button
            self.tabs.addTab(page, f"Team {team_id} Formation")

        self.error_label = QLabel(self)
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #ef4444;")
        layout.addWidget(self.error_label)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.save_button = QPushButton("Save", self)
        self.save_button.clicked.connect(self._on_save_clicked)
        self.close_button = QPushButton("Close", self)
        self.close_button.clicked.connect(self.reject)
        buttons.addWidget(self.save_button)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self.save_button.setEnabled(False)

    @property
    def config_path(self) -> Path | None:
        return self._config_path

    @property
    def is_busy(self) -> bool:
        return self._busy

    def set_loading(self, path: Path) -> None:
        self._config_path = Path(path)
        self._loaded = False
        self.path_label.setText(f"Config file: {self._config_path} (loading...)")
        self.error_label.clear()
        self.save_button.setEnabled(False)

    def set_config(self, path: str | Path, config: dict) -> None:
        self._config_path = Path(path)
        self._config = copy.deepcopy(config) if isinstance(config, dict) else {}
        self._loaded = True
        self.path_label.setText(f"Config file: {self._config_path}")
        self.error_label.clear()

        names = self._config.get("team_names")
        names = names if isinstance(names, dict) else {}
        for team_id in TEAM_IDS:
            value = names.get(team_id)
            self.team_name_edits[team_id].setText(value.strip() if isinstance(value, str) else "")

        language = self._config.get("language", 1)
        if language not in (0, 1) or isinstance(language, bool):
            language = 1
        index = self.language_combo.findData(language)
        self.language_combo.setCurrentIndex(index if index >= 0 else 0)

        report = self._config.get("report")
        report = report if isinstance(report, dict) else {}
        match_time = report.get("match_time")
        self.match_time_edit.setText(match_time.strip() if isinstance(match_time, str) else "")

        shot_clips = self._config.get("shot_clips")
        shot_clips = shot_clips if isinstance(shot_clips, dict) else {}
        for half_key in ("first_half", "second_half"):
            section = shot_clips.get(half_key)
            section = section if isinstance(section, dict) else {}
            value = section.get("offset_seconds")
            if value is None:
                text = ""
            elif isinstance(value, bool):
                text = ""
            else:
                text = str(value)
            self.offset_edits[half_key].setText(text)

        formation = self._config.get("formation")
        formation = formation if isinstance(formation, dict) else {}
        for team_id in TEAM_IDS:
            table = self.formation_tables[team_id]
            table.setRowCount(0)
            team_raw = formation.get(team_id)
            if not isinstance(team_raw, dict):
                continue
            for player_id, value in team_raw.items():
                if not isinstance(player_id, str) or player_id.startswith("_"):
                    continue
                if isinstance(value, str):
                    pos_text = value.strip().upper()
                elif isinstance(value, dict):
                    role_value = value.get("role")
                    pos_text = role_value.strip().upper() if isinstance(role_value, str) else ""
                else:
                    pos_text = ""
                if not player_id.strip() and not pos_text:
                    continue
                self.add_formation_row(team_id, player_id=player_id.strip(), pos=pos_text)
        self._busy = False
        self.save_button.setEnabled(True)
        self.close_button.setEnabled(True)

    def _pos_combo(self, pos: str) -> QComboBox:
        combo = _NoWheelComboBox(self)
        combo.addItems(["", *POSITION_CODES])
        cleaned = pos.strip().upper()
        if cleaned:
            index = combo.findText(cleaned)
            if index < 0:
                combo.addItem(cleaned)
                index = combo.count() - 1
            combo.setCurrentIndex(index)
        return combo

    def add_formation_row(self, team_id: str, *, player_id: str = "", pos: str = "") -> int:
        table = self.formation_tables[team_id]
        row = table.rowCount()
        table.insertRow(row)
        table.setItem(row, 0, QTableWidgetItem(player_id))
        table.setCellWidget(row, 1, self._pos_combo(pos))
        return row

    def remove_selected_row(self, team_id: str) -> None:
        table = self.formation_tables[team_id]
        rows = sorted({index.row() for index in table.selectedIndexes()}, reverse=True)
        if not rows and table.rowCount() > 0:
            rows = [table.rowCount() - 1]
        for row in rows:
            table.removeRow(row)

    def formation_rows(self, team_id: str) -> list[tuple[str, str]]:
        table = self.formation_tables[team_id]
        rows: list[tuple[str, str]] = []
        for row in range(table.rowCount()):
            item = table.item(row, 0)
            player = item.text().strip() if item is not None else ""
            pos_combo = table.cellWidget(row, 1)
            pos = pos_combo.currentText().strip() if isinstance(pos_combo, QComboBox) else ""
            rows.append((player, pos))
        return rows

    def _fail(self, message: str) -> None:
        self.error_label.setText(message)
        self.save_button.setEnabled(not self._busy and self._loaded)

    def _parse_offset(self, half_key: str) -> tuple[float | str, str | None]:
        raw = self.offset_edits[half_key].text().strip()
        if not raw:
            return "", None
        try:
            value = float(raw)
        except ValueError:
            return "", f"{half_key} offset_seconds must be a number or blank."
        if not math.isfinite(value):
            return "", f"{half_key} offset_seconds must be finite."
        return value, None

    def _read_formation(self, team_id: str) -> tuple[dict[str, str] | None, str | None]:
        positions: dict[str, str] = {}
        for index, (player, pos) in enumerate(self.formation_rows(team_id), start=1):
            if not player and not pos:
                continue
            if not player:
                return None, f"Team {team_id} row {index}: player number is required."
            if not pos:
                return None, f"Team {team_id} row {index}: position is required."
            if player in positions:
                return None, f"Team {team_id}: duplicate player number {player}."
            positions[player] = pos
        return positions, None

    def build_updated_config(self) -> dict | None:
        self.error_label.clear()
        data = copy.deepcopy(self._config) if isinstance(self._config, dict) else {}

        names = data.get("team_names")
        names = dict(names) if isinstance(names, dict) else {}
        for team_id in TEAM_IDS:
            names[team_id] = self.team_name_edits[team_id].text().strip()
        data["team_names"] = names

        language = self.language_combo.currentData()
        data["language"] = int(language) if language in (0, 1) else 1

        report = data.get("report")
        report = dict(report) if isinstance(report, dict) else {}
        report["match_time"] = self.match_time_edit.text().strip()
        data["report"] = report

        shot_clips = data.get("shot_clips")
        shot_clips = dict(shot_clips) if isinstance(shot_clips, dict) else {}
        for half_key in ("first_half", "second_half"):
            value, error = self._parse_offset(half_key)
            if error is not None:
                self._fail(error)
                return None
            section = shot_clips.get(half_key)
            section = dict(section) if isinstance(section, dict) else {}
            section["offset_seconds"] = value
            shot_clips[half_key] = section
        data["shot_clips"] = shot_clips

        formation = data.get("formation")
        formation = dict(formation) if isinstance(formation, dict) else {}
        for team_id in TEAM_IDS:
            positions, error = self._read_formation(team_id)
            if error is not None:
                self._fail(error)
                return None
            formation[team_id] = positions
        data["formation"] = formation
        return data

    def _on_save_clicked(self) -> None:
        if self._busy or not self._loaded:
            return
        updated = self.build_updated_config()
        if updated is None:
            return
        self.error_label.clear()
        self.saveRequested.emit(updated)

    def set_busy(self, busy: bool) -> None:
        self._busy = busy
        self.save_button.setEnabled(not busy and self._loaded)
        self.close_button.setEnabled(not busy)
        for team_id in TEAM_IDS:
            self.add_row_buttons[team_id].setEnabled(not busy)
            self.remove_row_buttons[team_id].setEnabled(not busy)
            self.formation_tables[team_id].setEnabled(not busy)

    def on_save_failed(self, message: str) -> None:
        self.set_busy(False)
        self.error_label.setText(message)

    def on_save_succeeded(self, path: str | Path) -> None:
        self._config_path = Path(path)
        self.path_label.setText(f"Config file: {self._config_path}")
        self.set_busy(False)
