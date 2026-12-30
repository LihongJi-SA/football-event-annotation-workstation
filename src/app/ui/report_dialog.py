from __future__ import annotations

import os
import subprocess
import threading
from collections.abc import Sequence
from pathlib import Path

from PySide6.QtCore import Qt, QThread, QUrl, Signal, Slot
from PySide6.QtGui import QAction, QColor, QDesktopServices, QFontMetrics, QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.report.report_service import (
    DEFAULT_REPORT_PROJECT_ROOT,
    REPORT_PDF_NAME,
    REPORT_TEX_NAME,
    REPORT_ZIP_NAME,
    STATUS_INVALID,
    STATUS_MISSING,
    STATUS_OK,
    ReportCommand,
    ReportPlan,
    blocking_summary,
    copy_named_report,
    plan_for_focus_teams,
    prepare_report_inputs,
    report_commands,
    report_named_path,
    scan_report_plan,
)
from app.ui.event_table import StayOpenCheckableMenu
from app.ui.responsive import fit_dialog_size, scaled_px

COLOR_OK = "#86efac"
COLOR_WARN = "#fbbf24"
COLOR_ERROR = "#f87171"
FILE_ITEM_KEYS = ("project", "config", "events_csv", "shot_json")
TEAM_IDS = ("1", "2")
REPORT_TARGETS = ("both", "1", "2")
REPORT_TARGET_FOCUS = {
    "both": ("1", "2"),
    "1": ("1",),
    "2": ("2",),
}
_PREPARE_PROGRESS = 3.0
_REPORT_COMMAND_UNITS: dict[str, float] = {}


def _process_creation_flags() -> int:
    if os.name != "nt":
        return 0
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) | int(
        getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    )


def _terminate_process_tree(process: subprocess.Popen[str]) -> None:
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(process.pid)],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=int(getattr(subprocess, "CREATE_NO_WINDOW", 0)),
                check=False,
            )
            return
        except OSError:
            pass
    try:
        process.terminate()
    except OSError:
        pass


class ReportRunThread(QThread):
    outputLine = Signal(str)
    stageChanged = Signal(str)
    progressChanged = Signal(int)
    runFinished = Signal(bool, str)

    def __init__(
        self,
        plans: ReportPlan | Sequence[ReportPlan],
        python_executable: str | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        if isinstance(plans, ReportPlan):
            self._plans: tuple[ReportPlan, ...] = (plans,)
        else:
            self._plans = tuple(plans)
        self._plan = self._plans[0]
        self._commands = report_commands(self._plans[0], python_executable)
        self._extra_commands = [
            (plan, report_commands(plan, python_executable)) for plan in self._plans[1:]
        ]
        self._flat_commands: list[ReportCommand] = []
        self._cancel_event = threading.Event()
        self._process: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._ranges: list[tuple[float, float]] = []
        self._command_units: list[float] = []
        self._progress = 0.0
        self._last_percent = 0

    def cancel(self) -> None:
        self._cancel_event.set()
        with self._lock:
            process = self._process
        if process is not None:
            _terminate_process_tree(process)

    def _segments(self) -> list[tuple[ReportPlan, list[ReportCommand]]]:
        segments = [(self._plans[0], list(self._commands))]
        for plan, commands in self._extra_commands:
            segments.append((plan, list(commands)))
        return segments

    def _begin_progress(self) -> None:
        count = len(self._flat_commands)
        self._command_units = [0.0] * count
        self._ranges = []
        self._progress = 0.0
        self._last_percent = 0
        weights: list[float] = []
        for index, command in enumerate(self._flat_commands):
            learned = _REPORT_COMMAND_UNITS.get(command.name, 0.0)
            if learned > 0.0:
                weights.append(learned)
            elif index == 0:
                weights.append(20.0)
            else:
                weights.append(1.0)
        if count:
            remaining = 100.0 - _PREPARE_PROGRESS
            total = sum(weights) or 1.0
            cursor = _PREPARE_PROGRESS
            for weight in weights:
                span = remaining * weight / total
                self._ranges.append((cursor, cursor + span))
                cursor += span
        self.progressChanged.emit(0)

    def _emit_progress(self, value: float) -> None:
        clamped = max(0.0, min(100.0, value))
        if clamped <= self._progress:
            return
        self._progress = clamped
        percent = int(round(clamped))
        if percent > self._last_percent:
            self._last_percent = percent
            self.progressChanged.emit(percent)

    def _record_line(self, index: int, line: str) -> None:
        stripped = line.strip()
        if not stripped or index < 0 or index >= len(self._command_units):
            return
        if stripped.startswith("== ") and stripped.endswith(" =="):
            weight = 10.0
        elif stripped.startswith("$ "):
            weight = 3.0
        else:
            weight = 1.0
        units = self._command_units[index] + weight
        self._command_units[index] = units
        if index >= len(self._ranges):
            return
        start, end = self._ranges[index]
        known = _REPORT_COMMAND_UNITS.get(self._flat_commands[index].name, 0.0)
        if known > 4.0:
            denominator = max(known, units) + max(2.0, known * 0.02)
        else:
            denominator = units + 15.0
        self._emit_progress(start + (end - start) * (units / denominator))

    def _finish_command_progress(self, index: int) -> None:
        if index < 0 or index >= len(self._command_units):
            return
        units = self._command_units[index]
        if units > 0.0 and index < len(self._flat_commands):
            _REPORT_COMMAND_UNITS[self._flat_commands[index].name] = units
        if index < len(self._ranges):
            self._emit_progress(self._ranges[index][1])

    def _run_command(self, command: ReportCommand, environment: dict[str, str], index: int) -> int:
        process = subprocess.Popen(
            list(command.command),
            cwd=command.cwd,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            creationflags=_process_creation_flags(),
        )
        with self._lock:
            self._process = process
        try:
            stream = process.stdout
            if stream is not None:
                for line in stream:
                    self._record_line(index, line)
                    self.outputLine.emit(line.rstrip("\r\n"))
                    if self._cancel_event.is_set():
                        break
            return process.wait()
        finally:
            with self._lock:
                self._process = None

    def _plan_result_message(self, plan: ReportPlan) -> tuple[bool, str]:
        if not plan.tex_path.is_file():
            return False, f"Report was not generated: {plan.tex_path} is missing."
        if plan.xelatex_path and not plan.pdf_path.is_file():
            return False, f"PDF was not generated: {plan.pdf_path} is missing."
        try:
            named_path = copy_named_report(plan)
        except OSError:
            named_path = None
        if plan.xelatex_path:
            generated_path = plan.pdf_path if plan.pdf_path.is_file() else named_path
            if generated_path is None:
                generated_path = plan.pdf_path
            message = f"Report generated: {generated_path}"
        else:
            message = f"Report generated: {plan.tex_path} (PDF skipped: XeLaTeX not found)"
            generated_path = plan.tex_path
        if named_path is not None and named_path != generated_path:
            message += f" — named copy: {named_path}"
        return True, message

    def _run_all(self) -> tuple[bool, str]:
        plan = self._plan
        root = plan.project_root
        if root is None:
            return False, "No project folder is open."
        segments = self._segments()
        self._flat_commands = [command for _plan, commands in segments for command in commands]
        environment = {
            **os.environ,
            "PYTHONIOENCODING": "utf-8",
            "PYTHONUNBUFFERED": "1",
            "FOOTBALL_ROOT": str(root),
        }
        if self._cancel_event.is_set():
            return False, "Report generation cancelled."
        self._begin_progress()
        self.stageChanged.emit("Preparing report inputs")
        try:
            preparation = prepare_report_inputs(plan)
        except Exception as exc:
            return False, f"Report input preparation failed: {exc}"
        for message in preparation.messages:
            self.outputLine.emit(message)
        self._emit_progress(_PREPARE_PROGRESS)
        messages: list[str] = []
        command_index = 0
        for segment_plan, commands in segments:
            team_text = ", ".join(f"team{team}" for team in segment_plan.focus_teams)
            self.outputLine.emit(f"Report teams: {team_text}")
            segment_environment = {
                **environment,
                "FOOTBALL_REPORT_FOCUS_TEAM": ",".join(segment_plan.focus_teams),
            }
            for command in commands:
                index = command_index
                command_index += 1
                if self._cancel_event.is_set():
                    return False, "Report generation cancelled."
                self.stageChanged.emit(command.name)
                printable = " ".join(str(part) for part in command.command)
                self.outputLine.emit(f"\n$ {printable}")
                returncode = self._run_command(command, segment_environment, index)
                if self._cancel_event.is_set():
                    return False, "Report generation cancelled."
                if returncode != 0:
                    return (
                        False,
                        f"{command.name} failed with exit code {returncode}. "
                        "See the log for details.",
                    )
                self._finish_command_progress(index)
            ok, message = self._plan_result_message(segment_plan)
            if not ok:
                return False, message
            messages.append(message)
        if len(messages) == 1:
            return True, messages[0]
        return True, " | ".join(messages)

    def run(self) -> None:
        ok = False
        message = ""
        try:
            ok, message = self._run_all()
        except Exception as exc:
            message = f"Report generation failed: {exc}"
        self.runFinished.emit(ok, message)


class ReportDialog(QDialog):
    reportFinished = Signal(bool, str)

    def __init__(
        self,
        project_root: str | Path | None = None,
        parent: QWidget | None = None,
        python_executable: str | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("ReportDialog")
        self.setWindowTitle("Match Report")
        self.setModal(False)
        fit_dialog_size(self, 920, 720, minimum_width=660, minimum_height=520)
        if project_root is not None and str(project_root).strip():
            self.project_root: Path | None = Path(project_root)
        else:
            self.project_root = DEFAULT_REPORT_PROJECT_ROOT
        self._python_executable = python_executable
        self._plan: ReportPlan | None = None
        self._target_plans: tuple[ReportPlan, ...] = ()
        self._thread: ReportRunThread | None = None
        self._log_is_warning = True
        self._column_widths_cache: list[int] | None = None
        self._build_ui()
        if project_root is not None and str(project_root).strip():
            self.refresh()
        else:
            self._reset_check_state()

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        margin = scaled_px(10, self, minimum=6)
        spacing = scaled_px(8, self, minimum=4)
        layout.setContentsMargins(margin, margin, margin, margin)
        layout.setSpacing(spacing)

        folder_row = QHBoxLayout()
        folder_row.setSpacing(spacing)
        self.project_folder_label = QLabel("Project folder:", self)
        folder_row.addWidget(self.project_folder_label)
        self.project_folder_edit = QLineEdit(self)
        self.project_folder_edit.setPlaceholderText("Select or browse a project folder...")
        self.project_folder_edit.setClearButtonEnabled(True)
        self.project_folder_edit.editingFinished.connect(self._on_project_folder_edited)
        if self.project_root is not None:
            self.project_folder_edit.setText(str(self.project_root))
        folder_row.addWidget(self.project_folder_edit, 1)
        self.browse_button = QPushButton("Browse...", self)
        self.browse_button.clicked.connect(self._browse_project_folder)
        folder_row.addWidget(self.browse_button)
        layout.addLayout(folder_row)

        self.requirements_table = QTableWidget(0, 3, self)
        self.requirements_table.setHorizontalHeaderLabels(
            ["Requirement", "Status", "File / Detail"]
        )
        self.requirements_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.requirements_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.requirements_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.requirements_table.verticalHeader().setVisible(False)
        header = self.requirements_table.horizontalHeader()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.requirements_table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.requirements_table.setMinimumHeight(scaled_px(190, self))
        layout.addWidget(self.requirements_table, 1)

        output_row = QHBoxLayout()
        output_row.setSpacing(spacing)
        self.output_label = QLabel(self)
        self.output_label.setWordWrap(True)
        self.output_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        output_row.addWidget(self.output_label, 1)
        self.open_folder_button = QPushButton("Open Folder", self)
        self.open_folder_button.clicked.connect(self._open_report_folder)
        output_row.addWidget(self.open_folder_button)
        self.open_pdf_button = QPushButton("Open PDF", self)
        self.open_pdf_button.clicked.connect(self._open_pdf)
        output_row.addWidget(self.open_pdf_button)
        layout.addLayout(output_row)

        self.log_view = QPlainTextEdit(self)
        self.log_view.setReadOnly(True)
        self.log_view.setPlaceholderText(
            "Report generation output and missing-file warnings will appear here."
        )
        self.log_view.document().setMaximumBlockCount(5000)
        self.log_view.setMinimumHeight(scaled_px(140, self))
        layout.addWidget(self.log_view, 1)

        self.status_label = QLabel("", self)
        self.status_label.setWordWrap(True)
        self.status_label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status_label)

        self.progress_bar = QProgressBar(self)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setFormat("%p%")
        self.progress_bar.setRange(0, 1)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        buttons = QHBoxLayout()
        buttons.setSpacing(spacing)
        self.refresh_button = QPushButton("Refresh", self)
        self.refresh_button.setToolTip("Re-scan the project folder for report inputs and tools")
        self.refresh_button.clicked.connect(self.refresh)
        buttons.addWidget(self.refresh_button)
        buttons.addStretch(1)
        self.cancel_button = QPushButton("Cancel", self)
        self.cancel_button.clicked.connect(self.cancel_generation)
        self.cancel_button.setVisible(False)
        buttons.addWidget(self.cancel_button)
        self.team_label = QLabel("Report teams:", self)
        buttons.addWidget(self.team_label)
        self.team_button = QPushButton(self)
        self.team_menu = StayOpenCheckableMenu(self)
        self.team_actions: dict[str, QAction] = {}
        for target in REPORT_TARGETS:
            label = "Both teams" if target == "both" else f"Team {target}"
            action = QAction(label, self.team_menu)
            action.setCheckable(True)
            action.setChecked(target == "both")
            action.toggled.connect(
                lambda checked, target=target: self._on_target_action_toggled(target, checked)
            )
            self.team_menu.addAction(action)
            self.team_actions[target] = action
        self.team_button.setMenu(self.team_menu)
        self._selected_targets: set[str] = {"both"}
        self._team_names: dict[str, str] = {}
        self._update_team_button_text()
        buttons.addWidget(self.team_button)
        self.generate_button = QPushButton("Generate Report", self)
        self.generate_button.setDefault(True)
        self.generate_button.clicked.connect(self.start_generation)
        buttons.addWidget(self.generate_button)
        self.close_button = QPushButton("Close", self)
        self.close_button.clicked.connect(self.reject)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

    @property
    def plan(self) -> ReportPlan | None:
        return self._plan

    @property
    def plans(self) -> tuple[ReportPlan, ...]:
        return self._target_plans

    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.isRunning()

    def set_project_root(self, project_root: str | Path | None) -> None:
        new_root = Path(project_root) if project_root is not None else None
        self.project_root = new_root
        text = str(new_root) if new_root is not None else ""
        if self.project_folder_edit.text() != text:
            self.project_folder_edit.setText(text)
        if not self.is_running():
            self.refresh()

    @Slot()
    def _on_project_folder_edited(self) -> None:
        if self.is_running():
            return
        text = self.project_folder_edit.text().strip()
        new_root = Path(text).expanduser() if text else None
        if new_root != self.project_root:
            self.project_root = new_root
            self.refresh()

    @Slot()
    def _browse_project_folder(self) -> None:
        if self.is_running():
            return
        if self.project_root is not None and self.project_root.is_dir():
            start_dir = str(self.project_root)
        else:
            start_dir = self.project_folder_edit.text().strip()
        selected = QFileDialog.getExistingDirectory(self, "Select project folder", start_dir)
        if selected:
            self.set_project_root(selected)

    @property
    def selected_targets(self) -> tuple[str, ...]:
        selected = tuple(target for target in REPORT_TARGETS if target in self._selected_targets)
        return selected or ("both",)

    @property
    def selected_focus_teams(self) -> tuple[str, ...]:
        teams: list[str] = []
        for target in self.selected_targets:
            for team_id in REPORT_TARGET_FOCUS[target]:
                if team_id not in teams:
                    teams.append(team_id)
        return tuple(teams) or TEAM_IDS

    def _team_label_text(self, team_id: str) -> str:
        return self._team_names.get(team_id) or f"Team {team_id}"

    def _target_label_text(self, target: str) -> str:
        if target == "both":
            return "Both teams"
        return self._team_label_text(target)

    def _update_team_button_text(self) -> None:
        labels = [self._target_label_text(target) for target in self.selected_targets]
        self.team_button.setText(", ".join(labels))
        for target, action in self.team_actions.items():
            action.setText(self._target_label_text(target))

    def _sync_team_actions(self) -> None:
        for target, action in self.team_actions.items():
            action.blockSignals(True)
            action.setChecked(target in self._selected_targets)
            action.blockSignals(False)

    def set_selected_targets(self, targets: Sequence[str]) -> None:
        cleaned = {
            str(target).strip() for target in targets if str(target).strip() in REPORT_TARGETS
        }
        if not cleaned:
            cleaned = {"both"}
        changed = cleaned != self._selected_targets
        self._selected_targets = cleaned
        self._sync_team_actions()
        self._update_team_button_text()
        if changed and not self.is_running() and self._plan is not None:
            self.refresh()

    def _on_target_action_toggled(self, target: str, checked: bool) -> None:
        updated = set(self._selected_targets)
        if checked:
            updated.add(target)
        else:
            updated.discard(target)
        if not updated:
            self._sync_team_actions()
            return
        changed = updated != self._selected_targets
        self._selected_targets = updated
        self._sync_team_actions()
        self._update_team_button_text()
        if changed and not self.is_running() and self._plan is not None:
            self.refresh()

    def _build_target_plans(self, plan: ReportPlan) -> tuple[ReportPlan, ...]:
        plans: list[ReportPlan] = []
        for target in self.selected_targets:
            focus = REPORT_TARGET_FOCUS[target]
            if tuple(plan.focus_teams) == focus:
                plans.append(plan)
            else:
                plans.append(plan_for_focus_teams(plan, focus))
        return tuple(plans)

    def _reset_check_state(self) -> None:
        self._plan = None
        self._target_plans = ()
        self.requirements_table.setRowCount(0)
        self.requirements_table.setVisible(False)
        self.log_view.clear()
        self._log_is_warning = False
        self.output_label.setText("")
        self.generate_button.setEnabled(False)
        self.open_folder_button.setEnabled(False)
        self.open_pdf_button.setEnabled(False)
        self.refresh_button.setEnabled(not self.is_running())
        self._set_status("Select or browse a project folder to check report inputs.", COLOR_WARN)

    @Slot()
    def refresh(self) -> None:
        if self.is_running():
            return
        if self.project_root is None or not str(self.project_root).strip():
            self._reset_check_state()
            return
        self._apply_plan(scan_report_plan(self.project_root, focus_teams=self.selected_focus_teams))

    def _refresh_after_run(self) -> None:
        self._apply_plan(
            scan_report_plan(self.project_root, focus_teams=self.selected_focus_teams),
            preserve_log=True,
        )

    def _set_label_color(self, label: QLabel, color: str) -> None:
        label.setStyleSheet(f"color: {color};")

    def _apply_plan(self, plan: ReportPlan, preserve_log: bool = False) -> None:
        self._plan = plan
        self._target_plans = self._build_target_plans(plan)
        self.requirements_table.setVisible(True)
        names = dict(plan.team_names)
        self._team_names = {team_id: names.get(team_id, "") for team_id in TEAM_IDS}
        self._update_team_button_text()
        if not plan.ready:
            if not preserve_log:
                self.log_view.setPlainText(blocking_summary(plan))
                self._log_is_warning = True
        elif self._log_is_warning:
            self.log_view.clear()
            self._log_is_warning = False

        items = [item for item in plan.items if item.key in FILE_ITEM_KEYS]
        self.requirements_table.setRowCount(len(items))
        for row, item in enumerate(items):
            label_item = QTableWidgetItem(item.label)
            detail = item.path
            if item.detail:
                detail = f"{detail} — {item.detail}" if detail else item.detail
            path_item = QTableWidgetItem(detail)
            path_item.setToolTip(detail)
            if item.status == STATUS_OK:
                status_text = "OK"
                color = COLOR_OK
            elif item.status == STATUS_MISSING:
                status_text = "Missing" if item.required else "Missing (optional)"
                color = COLOR_ERROR if item.required else COLOR_WARN
            elif item.status == STATUS_INVALID:
                status_text = "Invalid"
                color = COLOR_ERROR
            else:
                status_text = item.status
                color = COLOR_WARN
            status_item = QTableWidgetItem(status_text)
            if not item.ok:
                status_item.setForeground(QColor(color))
                label_item.setForeground(QColor(color))
            self.requirements_table.setItem(row, 0, label_item)
            self.requirements_table.setItem(row, 1, status_item)
            self.requirements_table.setItem(row, 2, path_item)
        self._fit_table_width()

        output_dir = plan.report_output_dir
        existing: list[str] = []
        for target_plan in self._target_plans or (plan,):
            team_dir = target_plan.team_report_dir
            candidates = [
                report_named_path(target_plan, ".pdf"),
                report_named_path(target_plan, ".tex"),
                team_dir / REPORT_TEX_NAME,
                team_dir / REPORT_PDF_NAME,
                team_dir / REPORT_ZIP_NAME,
            ]
            for candidate in candidates:
                if candidate.is_file() and candidate.name not in existing:
                    existing.append(candidate.name)
        output_text = f"Report folder: {output_dir}"
        if existing:
            output_text += f" — existing: {', '.join(existing)}"
        else:
            output_text += " — no report generated yet"
        self.output_label.setText(output_text)

        self.generate_button.setEnabled(plan.ready and not self.is_running())
        self.refresh_button.setEnabled(not self.is_running())
        self.open_folder_button.setEnabled(
            plan.project_root is not None and output_dir.is_dir() and not self.is_running()
        )
        self.open_pdf_button.setEnabled(
            self._selected_pdf_path() is not None and not self.is_running()
        )
        if plan.ready:
            self._set_status("Ready to generate the report.", COLOR_OK)
        else:
            self._set_status(
                "Resolve the missing or invalid items before generating the report.",
                COLOR_ERROR,
            )

    def _set_status(self, message: str, color: str) -> None:
        self.status_label.setText(message)
        self._set_label_color(self.status_label, color)

    def _text_column_width(self, column: int) -> int:
        table = self.requirements_table
        header = table.horizontalHeader()
        header_item = table.horizontalHeaderItem(column)
        header_text = header_item.text() if header_item is not None else ""
        width = QFontMetrics(header.font()).horizontalAdvance(header_text)
        cell_metrics = QFontMetrics(table.font())
        for row in range(table.rowCount()):
            item = table.item(row, column)
            if item is not None:
                width = max(width, cell_metrics.horizontalAdvance(item.text()))
        return width + scaled_px(28, self)

    def _content_column_widths(self) -> list[int]:
        table = self.requirements_table
        header = table.horizontalHeader()
        widths: list[int] = []
        for column in range(table.columnCount()):
            width = max(
                table.sizeHintForColumn(column),
                header.sectionSizeHint(column),
                scaled_px(40, self),
            )
            if column in (0, 1):
                width = max(width, self._text_column_width(column))
            widths.append(width)
        return widths

    def _apply_column_widths(self, widths: list[int] | None = None) -> None:
        table = self.requirements_table
        if widths is None:
            widths = self._column_widths_cache
            if widths is None:
                widths = self._content_column_widths()
                self._column_widths_cache = list(widths)
        if not widths:
            return
        widths = list(widths)
        viewport = table.viewport().width()
        total = sum(widths)
        if viewport > total:
            widths[-1] += viewport - total
        for column, width in enumerate(widths):
            if table.columnWidth(column) != width:
                table.setColumnWidth(column, width)

    def _fit_table_width(self) -> None:
        table = self.requirements_table
        table.resizeRowsToContents()
        widths = self._content_column_widths()
        self._column_widths_cache = list(widths)
        columns_width = sum(widths)
        margins = self.layout().contentsMargins()
        scrollbar_width = table.verticalScrollBar().sizeHint().width()
        needed = (
            columns_width
            + table.frameWidth() * 2
            + scrollbar_width
            + margins.left()
            + margins.right()
        )
        target = max(self.minimumWidth(), needed)
        screen = self.screen() or QGuiApplication.primaryScreen()
        if screen is not None:
            limit = int(round(screen.availableGeometry().width() * 0.95))
            target = min(target, limit)
        if target > self.width():
            self.resize(target, self.height())
        self._apply_column_widths(widths)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "requirements_table"):
            self._apply_column_widths()

    @Slot(int)
    def _on_progress_changed(self, percent: int) -> None:
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(max(0, min(percent, 100)))

    def _set_running(self, running: bool) -> None:
        plan = self._plan
        ready = plan is not None and plan.ready
        self.generate_button.setEnabled(ready and not running)
        self.refresh_button.setEnabled(not running)
        self.team_button.setEnabled(not running)
        self.project_folder_edit.setEnabled(not running)
        self.browse_button.setEnabled(not running)
        self.close_button.setEnabled(not running)
        self.cancel_button.setVisible(running)
        self.cancel_button.setEnabled(running)
        self.progress_bar.setVisible(running)
        if running:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
        else:
            self.progress_bar.setRange(0, 1)
            self.progress_bar.setValue(0)
        self.open_folder_button.setEnabled(
            not running and plan is not None and plan.report_output_dir.is_dir()
        )
        self.open_pdf_button.setEnabled(
            not running and plan is not None and self._selected_pdf_path() is not None
        )

    @Slot()
    def start_generation(self) -> None:
        if self.is_running():
            return
        plan = self._plan
        if plan is None:
            self._set_status(
                "Select or browse a project folder to check report inputs.",
                COLOR_ERROR,
            )
            return
        if not plan.ready:
            self._set_status(
                "Resolve the missing or invalid items before generating the report.",
                COLOR_ERROR,
            )
            return
        self.log_view.clear()
        self._log_is_warning = False
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        thread = ReportRunThread(self._target_plans or (plan,), self._python_executable, self)
        thread.outputLine.connect(self._on_output_line)
        thread.stageChanged.connect(self._on_stage_changed)
        thread.progressChanged.connect(self._on_progress_changed)
        thread.runFinished.connect(self._on_run_finished)
        self._thread = thread
        self._set_running(True)
        self._set_status("Starting report generation...", COLOR_WARN)
        thread.start()

    @Slot()
    def cancel_generation(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self.cancel_button.setEnabled(False)
        self._set_status("Cancelling report generation...", COLOR_WARN)
        thread.cancel()

    @Slot(str)
    def _on_output_line(self, line: str) -> None:
        self.log_view.appendPlainText(line)

    @Slot(str)
    def _on_stage_changed(self, stage: str) -> None:
        self._set_status(f"Running: {stage}", COLOR_WARN)

    @Slot(bool, str)
    def _on_run_finished(self, ok: bool, message: str) -> None:
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.wait(2000)
            thread.deleteLater()
        self._set_running(False)
        self._refresh_after_run()
        self._set_status(message, COLOR_OK if ok else COLOR_ERROR)
        self.reportFinished.emit(ok, message)

    def _team_pdf_path(self, plan: ReportPlan) -> Path | None:
        for candidate in (report_named_path(plan, ".pdf"), plan.pdf_path):
            if candidate.is_file():
                return candidate
        return None

    def _selected_pdf_path(self) -> Path | None:
        plans = self._target_plans or ((self._plan,) if self._plan is not None else ())
        for plan in plans:
            pdf_path = self._team_pdf_path(plan)
            if pdf_path is not None:
                return pdf_path
        return None

    def _open_report_folder(self) -> None:
        plan = self._plan
        if plan is None or not plan.report_output_dir.is_dir():
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(plan.report_output_dir)))

    def _open_pdf(self) -> None:
        pdf_path = self._selected_pdf_path()
        if pdf_path is None:
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(pdf_path)))

    def reject(self) -> None:
        if self.is_running():
            self._set_status("Report generation is running. Cancel it before closing.", COLOR_ERROR)
            return
        super().reject()

    def closeEvent(self, event) -> None:
        if self.is_running():
            self._set_status("Report generation is running. Cancel it before closing.", COLOR_ERROR)
            event.ignore()
            return
        super().closeEvent(event)
