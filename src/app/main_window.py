from __future__ import annotations

from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path

from PySide6.QtCore import (
    QEvent,
    QKeyCombination,
    QObject,
    QPoint,
    QPointF,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QAction, QIcon, QKeyEvent, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStyle,
    QTextEdit,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
    QWidgetAction,
)

from app.annotation.event_controller import EventTaskRunner
from app.annotation.event_model import EventRecord
from app.annotation.event_service import (
    EventService,
    ImportResult,
    ShotImportResult,
    duplicate_event_message,
)
from app.annotation.schema import SchemaValidationError, load_event_schema
from app.annotation.templates import (
    EventTemplate,
    TemplateManager,
    TemplateValidationError,
)
from app.annotation.validation import parse_field_text
from app.core.app_settings import load_match_library_root, save_match_library_root
from app.core.paths import APP_ICON_PATH, MATCH_LIBRARY_SETTINGS_PATH, SHORTCUTS_PATH
from app.core.shortcuts import (
    ACTION_SHORTCUT_KEYS,
    SHORTCUT_SPECS,
    canonical_sequence,
    display_sequences,
    load_shortcut_bindings,
    playback_shortcut_map,
    save_shortcut_bindings,
    validate_shortcut_bindings,
)
from app.database.integrity import IntegrityReport
from app.detection.coordinate_service import (
    format_bbox,
    format_detection_name,
    format_pitch_coordinates,
)
from app.detection.detection_controller import DetectionLoadController
from app.detection.detection_index import DetectionIndex
from app.detection.detection_loader import (
    DetectionDataset,
    DetectionRecord,
)
from app.detection.project_assets import (
    ProjectAssetError,
    copy_detection_assets,
    default_project_database_path,
    discover_project_videos,
    find_project_database,
    find_project_detection,
    find_project_events_csv,
    find_project_video,
    is_structured_project_root,
    project_events_csv_path,
    project_root_for,
    sanitize_project_filename,
)
from app.formation import (
    FormationDisplay,
    display_with_substitutions,
    formation_lineups_with_substitutions,
    load_formation_display,
    substitution_swaps,
)
from app.history.command_manager import HistoryActionResult
from app.processing.device_metrics import (
    METRIC_KEYS,
    METRIC_OPTIONS,
    DeviceMetrics,
    DeviceMetricsMonitor,
    format_device_metrics,
    format_device_metrics_tooltip,
)
from app.processing.live_pipeline import (
    PipelineConfig,
    is_match_fully_processed,
    processed_ranges_ms,
)
from app.processing.match_queue import (
    DEFAULT_MATCH_LIBRARY_ROOT,
    MatchQueueManager,
)
from app.processing.processing_controller import LiveProcessingController
from app.project_config import editable_config_path, load_editable_config, save_project_config
from app.report.report_service import DEFAULT_REPORT_PROJECT_ROOT
from app.ui.autosave_dialog import (
    AUTOSAVE_INTERVAL_MAX,
    AUTOSAVE_INTERVAL_MIN,
    AutoSaveDialog,
)
from app.ui.config_dialog import ConfigDialog
from app.ui.detection_overlay import DetectionOverlayWidget
from app.ui.event_editor import EDITOR_CYCLE_KEYS, EventEditorWidget, VideoFrameContext
from app.ui.event_table import EventTableWidget, StayOpenCheckableMenu
from app.ui.formation_panel import FormationPanel
from app.ui.history_dialog import HistoryDialog
from app.ui.loading_overlay import (
    LOADING_STAGE_ACTIVE,
    LOADING_STAGE_DONE,
    LOADING_STAGE_FAILED,
    LOADING_STAGE_PENDING,
    LOADING_STAGE_SKIPPED,
)
from app.ui.mac_paths_dialog import MacPathsDialog
from app.ui.match_queue_dialog import MatchQueueDialog
from app.ui.report_dialog import ReportDialog
from app.ui.resize_handle import VerticalResizeHandle
from app.ui.responsive import (
    apply_app_stylesheet,
    scaled_margins,
    scaled_px,
)
from app.ui.shortcuts_dialog import ShortcutBookDialog
from app.ui.status_history_dialog import (
    StatusHistoryDialog,
    StatusMessageLog,
    deserialize_status_entries,
    serialize_status_entries,
)
from app.ui.template_editor import TemplateEditorDialog
from app.ui.timeline_widget import TimelineWidget
from app.ui.video_widget import VideoCanvas
from app.video.decoder import VideoMetadata
from app.video.playback_controller import FramePresentation, PlaybackController
from app.video.time_mapping import HalfTimeline, format_clock, parse_clock

APP_TITLE = "Football Event Annotation Workstation"
SPEED_OPTIONS = ("0.25x", "0.5x", "1x", "2x", "4x")
DEFAULT_AUTOSAVE_INTERVAL_MINUTES = 5
TRANSPORT_LEFT_MARGIN = 10
EVENT_EDITOR_MAX_HEIGHT = 440
EVENT_EDITOR_MIN_MAX_HEIGHT = 280
EVENT_EDITOR_HEIGHT_RATIO = 0.49
EVENT_TABLE_HEIGHT_RATIO = 0.16
DEFAULT_RIGHT_PANEL_RATIO = 0.24
MIN_RIGHT_PANEL_WIDTH = 250
MIN_VIDEO_WIDTH = 200
ANCHOR_TOOLTIP = (
    "Anchor = match clock time at the start of the current video (video time 00:00).\n"
    "Enter MM:SS, optionally negative — for example 00:00 for the first half, 45:00 for "
    "the second half, or -00:11 when video starts 11 s before the match clock.\n"
    "Match clock = anchor + elapsed video time. Each half keeps its own anchor."
)


class MainWindow(QMainWindow):
    loadingStageReported = Signal(int, str)

    def __init__(
        self,
        *,
        schema_path: str | Path | None = None,
        templates_path: str | Path | None = None,
        shortcuts_path: str | Path | None = None,
        match_library_root: str | Path | None = None,
        match_library_settings_path: str | Path | None = None,
        mac_mode: bool = False,
    ) -> None:
        super().__init__()
        apply_app_stylesheet()
        self.mac_mode = bool(mac_mode)
        self._match_library_settings_path = (
            Path(match_library_settings_path)
            if match_library_settings_path is not None
            else Path(MATCH_LIBRARY_SETTINGS_PATH)
        )
        if match_library_root is not None:
            self.match_library_root = Path(match_library_root)
        elif self.mac_mode:
            self.match_library_root = DEFAULT_MATCH_LIBRARY_ROOT
        else:
            self.match_library_root = load_match_library_root(
                self._match_library_settings_path,
                DEFAULT_MATCH_LIBRARY_ROOT,
            )
        self.status_message_log = StatusMessageLog(self)
        self.setStatusBar(self.status_message_log)
        self.setWindowTitle(APP_TITLE)
        self.setWindowIcon(QIcon(str(APP_ICON_PATH)))
        self.resize(1400, 900)
        self._shortcut_path = (
            Path(shortcuts_path) if shortcuts_path is not None else Path(SHORTCUTS_PATH)
        )
        self._shortcut_bindings = load_shortcut_bindings(self._shortcut_path)
        self._shortcut_actions: dict[str, QAction] = {}
        self._playback_shortcuts: dict[str, str] = {}

        self._config_error: str | None = None
        try:
            self._schema = load_event_schema(schema_path)
            self._templates = TemplateManager(self._schema, templates_path)
        except (SchemaValidationError, TemplateValidationError) as exc:
            self._config_error = str(exc)
            self._schema = load_event_schema()
            self._templates = TemplateManager(self._schema)

        self._event_service: EventService | None = None
        self._active_project_path: Path | None = None
        self._template_dialog: TemplateEditorDialog | None = None
        self._history_dialog: HistoryDialog | None = None
        self._config_dialog: ConfigDialog | None = None
        self._shortcut_dialog: ShortcutBookDialog | None = None
        self._autosave_dialog: AutoSaveDialog | None = None
        self._status_history_dialog: StatusHistoryDialog | None = None
        self._match_queue_dialog: MatchQueueDialog | None = None
        self._mac_paths_dialog: MacPathsDialog | None = None
        self._report_dialog: ReportDialog | None = None
        self._last_integrity_report: IntegrityReport | None = None
        self._last_shot_import_result: ShotImportResult | None = None
        self._pending_table_update_event_id: int | None = None
        self.confirm_delete = True
        self.confirm_import_append = True
        self.show_integrity_dialogs = True
        self._closing = False
        self._workspace_video_path: str | None = None
        self._workspace_detection_path: str | None = None
        self._workspace_frame_index: int | None = None
        self._workspace_elapsed_ms: int | None = None
        self._pending_restore_frame: int | None = None
        self._pending_open_video_path: Path | None = None
        self._workspace_warnings: tuple[str, ...] = ()
        self._project_loading_active = False
        self._project_loading_generation = 0
        self._loading_open_task_id: int | None = None
        self._loading_events_task_id: int | None = None
        self._loading_initial_csv_path: Path | None = None
        self._loading_project_status_message: str | None = None
        self._loading_expected_video_path: Path | None = None
        self._loading_expected_detection_path: Path | None = None
        self._loading_formation_root: str | None = None
        self._project_half_videos: dict[int, Path] = {}
        self._half_states: dict[int, dict[str, object]] = {}
        self._live_processing_project_path: Path | None = None
        self._pending_live_detection_path: str | None = None
        self._latest_device_metrics: DeviceMetrics | None = None
        self._latest_processing_fps: float | None = None
        self._last_splitter_sizes: list[int] = [
            int(round(1400 * (1.0 - DEFAULT_RIGHT_PANEL_RATIO))),
            int(round(1400 * DEFAULT_RIGHT_PANEL_RATIO)),
        ]
        self._splitter_ratio = DEFAULT_RIGHT_PANEL_RATIO
        self._editor_min_width = 0
        self._event_table_custom_height: int | None = None
        self._event_table_drag_start_height: int | None = None
        self._event_table_drag_max_height = 0
        self._responsive_timer = QTimer(self)
        self._responsive_timer.setSingleShot(True)
        self._responsive_timer.setInterval(0)
        self._responsive_timer.timeout.connect(self._apply_responsive_layout)
        self._workspace_save_timer = QTimer(self)
        self._workspace_save_timer.setSingleShot(True)
        self._workspace_save_timer.setInterval(800)
        self._workspace_save_timer.timeout.connect(self._flush_workspace_state)
        self._status_history_save_timer = QTimer(self)
        self._status_history_save_timer.setSingleShot(True)
        self._status_history_save_timer.setInterval(800)
        self._status_history_save_timer.timeout.connect(self._flush_status_history)
        self.status_message_log.messageRecorded.connect(self._on_status_history_changed)
        self.status_message_log.historyCleared.connect(self._on_status_history_changed)
        self._autosave_enabled = True
        self._autosave_interval_minutes = DEFAULT_AUTOSAVE_INTERVAL_MINUTES
        self._autosave_in_flight = False
        self._autosave_last_status = "Last auto-save: not run yet."
        self._formation_project_root: str | None = None
        self._formation_base_display: FormationDisplay | None = None
        self._formation_swaps_key: tuple | None = None
        self._formation_lineup_key: tuple | None = None
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(DEFAULT_AUTOSAVE_INTERVAL_MINUTES * 60 * 1000)
        self._autosave_timer.timeout.connect(self._on_autosave_timeout)

        self.controller = PlaybackController(parent=self)
        self.detection_controller = DetectionLoadController(parent=self)
        self.event_runner = EventTaskRunner(parent=self)
        self.live_processing_controller = LiveProcessingController(parent=self)
        self.device_metrics_monitor = DeviceMetricsMonitor(parent=self)
        self._timeline = HalfTimeline.default_for_half(1)
        self.controller.set_timeline(self._timeline)

        self._metadata: VideoMetadata | None = None
        self._current_presentation: FramePresentation | None = None
        self._playing = False
        self._syncing_speed = False
        self._navigation_request_id: int | None = None
        self._pending_navigation: tuple[str, int] | None = None
        self._jump_target_ms: int | None = None
        self._jump_last_dispatched_ms: int | None = None
        self._step_target_index: int | None = None
        self._step_worker_index: int | None = None

        self._detection_dataset: DetectionDataset | None = None
        self._detection_index: DetectionIndex | None = None
        self._detection_warnings: tuple[str, ...] = ()
        self._last_no_detection_frame: int | None = None
        self._ambiguity_menu: QMenu | None = None
        self._ambiguity_handled = False

        self._build_ui()
        self._refresh_editor_min_width()
        self.match_queue_manager: MatchQueueManager | None = None
        if not self.mac_mode:
            self.match_queue_manager = MatchQueueManager(
                self.live_processing_controller,
                config_factory=self._processing_config,
                playback_active=self._live_processing_playback_active,
                match_root=self.match_library_root,
                parent=self,
            )
        self._apply_shortcut_bindings(self._shortcut_bindings)
        self._connect_signals()
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        self._sync_timeline_controls()
        self._update_play_button()
        self._update_project_actions()

        if self._config_error:
            self.statusBar().showMessage(f"Configuration error: {self._config_error}", 0)
        else:
            self.statusBar().showMessage("Not connected to a project.")

    def _build_ui(self) -> None:
        toolbar = QToolBar("Main", self)
        toolbar.setMovable(False)
        self.addToolBar(toolbar)
        self.main_toolbar = toolbar

        self.new_project_action = QAction("New Project...", self)
        self.new_project_action.setShortcut(QKeySequence("Ctrl+Shift+N"))
        self.new_project_action.setToolTip(
            "Choose a project root folder; create/open its SQLite database and load "
            "raw_coordinates.json and a root video automatically"
        )

        self.open_project_action = QAction("Open Project...", self)
        self.open_project_action.setShortcut(QKeySequence("Ctrl+Shift+O"))
        self.open_project_action.setToolTip(
            "Choose a project root folder; open its SQLite database and load "
            "raw_coordinates.json and a root video automatically"
        )

        self.process_match_action = QAction("Process Match", self)
        self.process_match_action.setToolTip(
            "Split input/videos into keyframe-aligned clips, run the reference pipeline in the "
            "background, and load annotated detections progressively (resumable checkpoint)"
        )

        self.open_action = QAction("Open Video...", self)
        self.open_action.setShortcut(QKeySequence.StandardKey.Open)
        self.open_action.setToolTip(
            "Open a match video half manually (projects usually restore their video "
            "or load a video from the project root automatically)"
        )

        self.load_detections_action = QAction("Load Detections...", self)
        self.load_detections_action.setShortcut(QKeySequence("Ctrl+Shift+D"))
        self.load_detections_action.setToolTip(
            "Load detection JSON manually (Ctrl+Shift+D; root raw_coordinates.json loads "
            "automatically when a project is opened; metadata.json sidecar is detected "
            "automatically)"
        )

        self.show_detections_action = QAction("Detections", self)
        self.show_detections_action.setCheckable(True)
        self.show_detections_action.setChecked(True)
        self.show_detections_action.setToolTip("Show/hide the detection overlay")

        self.show_ids_action = QAction("IDs", self)
        self.show_ids_action.setCheckable(True)
        self.show_ids_action.setChecked(True)
        self.show_ids_action.setToolTip("Show detection class/id labels on boxes")

        self.show_coords_action = QAction("Coords", self)
        self.show_coords_action.setCheckable(True)
        self.show_coords_action.setChecked(False)
        self.show_coords_action.setToolTip("Show pitch coordinate labels on boxes")

        self.show_pitch_lines_action = QAction("Pitch Lines", self)
        self.show_pitch_lines_action.setCheckable(True)
        self.show_pitch_lines_action.setChecked(False)
        self.show_pitch_lines_action.setToolTip(
            "Overlay real-world pitch lines projected through the frame homography "
            "derived from detection keypoints"
        )

        self.show_keypoints_action = QAction("Keypoints", self)
        self.show_keypoints_action.setCheckable(True)
        self.show_keypoints_action.setChecked(False)
        self.show_keypoints_action.setToolTip(
            "Overlay detected pitch keypoints and their labels from raw detections"
        )

        self.new_event_action = QAction("New Event", self)
        self.new_event_action.setShortcut(QKeySequence("Ctrl+N"))
        self.new_event_action.setToolTip("Start an empty event draft in the editor (Ctrl+N)")

        self.save_event_action = QAction("Save Event", self)
        self.save_event_action.setShortcut(QKeySequence("Ctrl+S"))
        self.save_event_action.setToolTip("Validate and save the current event draft (Ctrl+S)")

        self.delete_event_action = QAction("Delete Event", self)
        self.delete_event_action.setShortcut(QKeySequence("Ctrl+D"))
        self.delete_event_action.setToolTip("Delete the event loaded in the editor (Ctrl+D)")

        self.undo_action = QAction("Undo", self)
        self.undo_action.setShortcut(QKeySequence("Ctrl+Z"))
        self.undo_action.setToolTip("Undo the latest event operation (Ctrl+Z, persistent)")

        self.redo_action = QAction("Redo", self)
        self.redo_action.setShortcuts([QKeySequence("Ctrl+Y"), QKeySequence("Ctrl+Shift+Z")])
        self.redo_action.setToolTip("Redo the next undone operation (Ctrl+Y)")

        self.history_action = QAction("History...", self)
        self.history_action.setShortcut(QKeySequence("Ctrl+H"))
        self.history_action.setToolTip(
            "View persistent operation history; restore deleted or edited events (Ctrl+H)"
        )

        self.import_events_action = QAction("Import Events CSV...", self)
        self.import_events_action.setShortcut(QKeySequence("Ctrl+I"))
        self.import_events_action.setToolTip(
            "Import legacy event CSV rows into the open project (all-or-nothing)"
        )

        self.export_events_action = QAction("Export Events CSV...", self)
        self.export_events_action.setShortcut(QKeySequence("Ctrl+E"))
        self.export_events_action.setToolTip("Export project events using the schema CSV profile")

        self.save_events_action = QAction("Save", self)
        self.save_events_action.setToolTip(
            "Save recorded events to the same CSV path and format as auto-save"
        )

        self.export_json_action = QAction("Export Events JSON...", self)
        self.export_json_action.setShortcut(QKeySequence("Ctrl+Shift+E"))
        self.export_json_action.setToolTip(
            "Export project events as deterministic schema-preserving JSON"
        )

        self.import_shot_json_action = QAction("Import Shot JSON...", self)
        self.import_shot_json_action.setToolTip(
            "Import annotated shot.json values into matching shot events by MM:SS time and team"
        )

        self.export_shot_json_action = QAction("Export Shot JSON...", self)
        self.export_shot_json_action.setToolTip(
            "Export open-play shots in reference-compatible shot.json format for xG scoring"
        )

        self.backup_action = QAction("Backup Project...", self)
        self.backup_action.setShortcut(QKeySequence("Ctrl+B"))
        self.backup_action.setToolTip(
            "Save a consistent standalone copy of the project database (SQLite backup API)"
        )

        self.check_project_action = QAction("Check Project...", self)
        self.check_project_action.setToolTip(
            "Run read-only database, event, and history integrity checks"
        )

        self.templates_action = QAction("Templates...", self)
        self.templates_action.setShortcut(QKeySequence("Ctrl+T"))
        self.templates_action.setToolTip(
            "Edit event templates where the schema permits presentation/requiredness changes "
            "(Ctrl+T)"
        )

        self.shortcuts_action = QAction("Shortcuts...", self)
        self.shortcuts_action.setShortcut(QKeySequence("F1"))
        self.shortcuts_action.setToolTip("Show the keyboard shortcut reference (F1)")

        self.config_action = QAction("Config...", self)
        self.config_action.setToolTip(
            "Edit the project config.json: team names, language, report match time, "
            "shot clip offsets, and formation lineups"
        )

        self.status_history_action = QAction("Status Log...", self)
        self.status_history_action.setToolTip(
            "Open the status message history window recording bottom-left notifications"
        )

        self.match_queue_action = QAction("Match Panel...", self)
        self.match_queue_action.setToolTip(
            "Scan all match folders, show match processing and annotation progress, and queue "
            "Process Match runs one match at a time"
        )

        self.mac_paths_action = QAction("Project Folder...", self)
        self.mac_paths_action.setToolTip(
            "Enter or browse the project folder path; fixed match-folder files are discovered "
            "automatically and missing files are reported as errors"
        )

        self.report_action = QAction("Match Report...", self)
        self.report_action.setToolTip(
            "Open the match report window: choose any project folder, check required files, "
            "and generate the xG, passing network, figures, LaTeX, and PDF report"
        )
        if self.mac_mode:
            self.process_match_action.setEnabled(False)
            self.process_match_action.setVisible(False)
            self.match_queue_action.setEnabled(False)
            self.match_queue_action.setVisible(False)
            self.mac_paths_action.setVisible(True)

        self.autosave_action = QAction("Auto-save...", self)
        self.autosave_action.setToolTip("Configure periodic background CSV auto-save")

        self.editor_toggle_action = QAction("Editor", self)
        self.editor_toggle_action.setCheckable(True)
        self.editor_toggle_action.setChecked(True)
        self.editor_toggle_action.setToolTip("Show/hide the event editor panel")

        self.projects_menu = QMenu("Projects", self)
        self.projects_menu.addAction(self.new_project_action)
        self.projects_menu.addAction(self.open_project_action)
        self.projects_button = QToolButton(toolbar)
        self.projects_button.setText("Projects")
        self.projects_button.setToolTip("Create a new project or open an existing project folder")
        self.projects_button.setMenu(self.projects_menu)
        self.projects_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.projects_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.projects_button.setAutoRaise(True)

        self.events_csv_menu = QMenu("Events CSV", self)
        self.events_csv_menu.addAction(self.import_events_action)
        self.events_csv_menu.addAction(self.export_events_action)
        self.events_csv_menu.addSeparator()
        self.events_csv_menu.addAction(self.save_events_action)
        self.events_csv_menu.addAction(self.autosave_action)
        self.events_csv_button = QToolButton(toolbar)
        self.events_csv_button.setText("Events CSV")
        self.events_csv_button.setToolTip(
            "Import or export the project events CSV, save to the auto-save target, or "
            "configure periodic CSV auto-save"
        )
        self.events_csv_button.setMenu(self.events_csv_menu)
        self.events_csv_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.events_csv_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.events_csv_button.setAutoRaise(True)

        self.metrics_menu = QMenu("Metrics", self)
        self.metric_actions: dict[str, QAction] = {}
        for key, label in METRIC_OPTIONS:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setChecked(True)
            if key == "fps":
                action.setToolTip(
                    "Show the reference pipeline processing rate (frames/s) in the metrics row"
                )
            else:
                action.setToolTip(f"Show {label} in the Process Match metrics row")
            action.toggled.connect(self._on_metric_visibility_changed)
            self.metrics_menu.addAction(action)
            self.metric_actions[key] = action
        self.metrics_menu.addSeparator()
        self.fps_limit_row = QWidget(self.metrics_menu)
        fps_limit_layout = QHBoxLayout(self.fps_limit_row)
        fps_limit_layout.setContentsMargins(8, 4, 8, 4)
        fps_limit_layout.setSpacing(6)
        self.fps_limit_label = QLabel("FPS limit", self.fps_limit_row)
        self.fps_limit_spin = QSpinBox(self.fps_limit_row)
        default_sampling_fps = (
            30 if self.mac_mode else PipelineConfig.from_environment().sampling_fps
        )
        self.fps_limit_spin.setRange(1, 240)
        self.fps_limit_spin.setValue(max(1, min(240, default_sampling_fps)))
        self.fps_limit_spin.setSuffix(" fps")
        self.fps_limit_spin.setKeyboardTracking(False)
        self.fps_limit_spin.setMinimumWidth(max(80, scaled_px(80, self)))
        self.fps_limit_spin.setToolTip(
            "Integer sampling FPS limit passed to the reference pipeline (--fps) on the next "
            "Process Match run"
        )
        fps_limit_layout.addWidget(self.fps_limit_label)
        fps_limit_layout.addWidget(self.fps_limit_spin, 1)
        self.fps_limit_spin.valueChanged.connect(self._on_fps_limit_changed)
        self.fps_limit_action = QWidgetAction(self.metrics_menu)
        self.fps_limit_action.setDefaultWidget(self.fps_limit_row)
        self.metrics_menu.addAction(self.fps_limit_action)

        self.tools_menu = QMenu("Tools", self)
        if not self.mac_mode:
            self.tools_menu.addMenu(self.metrics_menu)
            self.tools_menu.addSeparator()
        self.tools_menu.addAction(self.shortcuts_action)
        self.tools_menu.addAction(self.status_history_action)
        self.tools_button = QToolButton(toolbar)
        self.tools_button.setText("Tools")
        self.tools_button.setToolTip(
            "Open metrics display settings, the keyboard shortcut reference, and the status log"
        )
        self.tools_button.setMenu(self.tools_menu)
        self.tools_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.tools_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.tools_button.setAutoRaise(True)
        if self.mac_mode:
            self.fps_limit_spin.setEnabled(False)

        for action in (
            self.new_project_action,
            self.open_project_action,
            self.open_action,
            self.load_detections_action,
            self.new_event_action,
            self.save_event_action,
            self.delete_event_action,
            self.undo_action,
            self.redo_action,
            self.history_action,
            self.import_events_action,
            self.export_events_action,
            self.export_json_action,
            self.backup_action,
            self.templates_action,
            self.shortcuts_action,
            self.autosave_action,
        ):
            self.addAction(action)

        self._shortcut_actions = {
            "save_event": self.save_event_action,
            "delete_event": self.delete_event_action,
            "new_event": self.new_event_action,
            "undo": self.undo_action,
            "redo": self.redo_action,
            "history": self.history_action,
            "templates": self.templates_action,
            "new_project": self.new_project_action,
            "open_project": self.open_project_action,
            "open_video": self.open_action,
            "load_detections": self.load_detections_action,
            "import_events": self.import_events_action,
            "export_events": self.export_events_action,
            "export_json": self.export_json_action,
            "backup": self.backup_action,
            "shortcuts": self.shortcuts_action,
        }

        toolbar.addWidget(self.projects_button)
        toolbar.addWidget(self.events_csv_button)
        toolbar.addWidget(self.tools_button)
        toolbar.addAction(self.config_action)
        if self.mac_mode:
            toolbar.addAction(self.mac_paths_action)
        else:
            toolbar.addAction(self.match_queue_action)
        toolbar.addAction(self.report_action)
        spacer = QWidget(toolbar)
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        toolbar.addWidget(spacer)
        toolbar.addAction(self.templates_action)
        toolbar.addAction(self.show_detections_action)
        toolbar.addAction(self.show_ids_action)
        toolbar.addAction(self.show_coords_action)
        toolbar.addAction(self.show_pitch_lines_action)
        toolbar.addAction(self.show_keypoints_action)
        toolbar.addSeparator()
        toolbar.addAction(self.editor_toggle_action)

        menu_bar = self.menuBar()
        menu_bar.setVisible(False)
        project_menu = menu_bar.addMenu("&Project")
        project_menu.addAction(self.new_project_action)
        project_menu.addAction(self.open_project_action)
        if self.mac_mode:
            project_menu.addAction(self.mac_paths_action)
        else:
            project_menu.addAction(self.process_match_action)
            project_menu.addAction(self.match_queue_action)
        project_menu.addSeparator()
        project_menu.addAction(self.open_action)
        project_menu.addAction(self.load_detections_action)
        project_menu.addSeparator()
        project_menu.addAction(self.import_events_action)
        project_menu.addAction(self.export_events_action)
        project_menu.addAction(self.save_events_action)
        project_menu.addSeparator()
        project_menu.addAction(self.templates_action)
        project_menu.addAction(self.autosave_action)
        project_menu.addAction(self.config_action)
        project_menu.addAction(self.report_action)

        edit_menu = menu_bar.addMenu("&Edit")
        edit_menu.addAction(self.new_event_action)
        edit_menu.addAction(self.save_event_action)
        edit_menu.addAction(self.delete_event_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.undo_action)
        edit_menu.addAction(self.redo_action)
        edit_menu.addSeparator()
        edit_menu.addAction(self.history_action)

        view_menu = menu_bar.addMenu("&View")
        view_menu.addAction(self.show_detections_action)
        view_menu.addAction(self.show_ids_action)
        view_menu.addAction(self.show_coords_action)
        view_menu.addAction(self.show_pitch_lines_action)
        view_menu.addAction(self.show_keypoints_action)
        view_menu.addSeparator()
        view_menu.addAction(self.editor_toggle_action)
        view_menu.addSeparator()
        view_menu.addAction(self.shortcuts_action)

        central = QWidget(self)
        root = QVBoxLayout(central)
        root_margins = scaled_margins(4, 4, 4, 4, self)
        root.setContentsMargins(
            root_margins.left(), root_margins.top(), root_margins.right(), root_margins.bottom()
        )
        root.setSpacing(scaled_px(4, self, minimum=2))

        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, central)
        self.main_splitter.setChildrenCollapsible(False)

        self.video_column = QWidget(self.main_splitter)
        video_column = self.video_column
        video_layout = QVBoxLayout(video_column)
        video_layout.setContentsMargins(0, 0, 0, 0)
        video_layout.setSpacing(scaled_px(4, self, minimum=2))

        self.video_canvas = VideoCanvas(video_column)
        self.video_canvas.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.detection_overlay = DetectionOverlayWidget(self.video_canvas)
        video_layout.addWidget(self.video_canvas, 1)

        self.event_table_resize_handle = VerticalResizeHandle(video_column)
        self.event_table_resize_handle.dragStarted.connect(self._on_event_table_drag_started)
        self.event_table_resize_handle.dragMoved.connect(self._on_event_table_drag_moved)
        self.event_table_resize_handle.dragFinished.connect(self._on_event_table_drag_finished)
        video_layout.addWidget(self.event_table_resize_handle)

        table_controls = QHBoxLayout()
        table_controls.setContentsMargins(0, 0, 0, 0)
        table_controls.setSpacing(scaled_px(4, self, minimum=2))
        self._hide_events_menu: QMenu | None = None
        self.hide_events_button = QPushButton("Hide Events", video_column)
        self.hide_events_button.setToolTip(
            "Choose event types to hide from the collected event table (display only)"
        )
        self.hide_events_button.clicked.connect(self._on_hide_events_clicked)
        table_controls.addWidget(self.hide_events_button)
        table_controls.addStretch(1)
        self.sort_by_frame_button = QPushButton("Sort by Frame", video_column)
        self.sort_by_frame_button.setToolTip(
            "Sort the collected event table chronologically by half and frame (display only)"
        )
        self.sort_by_frame_button.clicked.connect(self._on_sort_events_by_frame)
        table_controls.addWidget(self.sort_by_frame_button)
        self.reset_event_table_button = QPushButton("Reset Size", video_column)
        self.reset_event_table_button.setToolTip(
            "Reset the collected event list to its default height"
        )
        self.reset_event_table_button.clicked.connect(self._on_reset_event_table_size)
        table_controls.addWidget(self.reset_event_table_button)
        video_layout.addLayout(table_controls)

        self.event_table = EventTableWidget(self._schema, video_column)
        video_layout.addWidget(self.event_table, 0)

        self.right_panel = QWidget(self.main_splitter)
        right_layout = QVBoxLayout(self.right_panel)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(scaled_px(4, self, minimum=2))

        self.formation_panel = FormationPanel(self.right_panel)
        right_layout.addWidget(self.formation_panel, 1)
        self.event_editor = EventEditorWidget(self._schema, self._templates, self.right_panel)
        self.event_editor.setMaximumHeight(EVENT_EDITOR_MAX_HEIGHT)
        right_layout.addWidget(self.event_editor, 1)
        self.navigation_panel = self._build_navigation_panel(self.right_panel)
        right_layout.addWidget(self.navigation_panel, 0)

        self.main_splitter.addWidget(video_column)
        self.main_splitter.addWidget(self.right_panel)
        self.main_splitter.setStretchFactor(0, 1)
        self.main_splitter.setStretchFactor(1, 0)
        right_initial = max(
            int(round(1400 * DEFAULT_RIGHT_PANEL_RATIO)),
            scaled_px(MIN_RIGHT_PANEL_WIDTH, self),
        )
        self.main_splitter.setSizes([max(1, 1400 - right_initial), right_initial])
        root.addWidget(self.main_splitter, 1)

        panel = QWidget(central)
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(0, 0, 0, 0)
        panel_layout.setSpacing(scaled_px(2, self, minimum=1))

        transport = QHBoxLayout()
        transport.setContentsMargins(TRANSPORT_LEFT_MARGIN, 0, 0, 0)
        transport.setSpacing(scaled_px(4, self, minimum=2))

        self.match_time_label = QLabel("00:00", panel)
        match_font = self.match_time_label.font()
        match_font.setPointSize(max(9, match_font.pointSize() + 4))
        match_font.setBold(True)
        self.match_time_label.setFont(match_font)
        self.match_time_label.setFixedWidth(
            max(
                scaled_px(84, self),
                self.match_time_label.fontMetrics().horizontalAdvance("88:88")
                + max(8, scaled_px(8, self, minimum=4)),
            )
        )
        self.match_time_label.setAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter
        )
        self.match_time_label.setToolTip("Current match clock (MM:SS)")

        self.half_label = QLabel("Half 1", panel)
        self.half_label.setFixedWidth(
            max(
                self.half_label.fontMetrics().horizontalAdvance("Half 1"),
                self.half_label.fontMetrics().horizontalAdvance("Half 2"),
            )
            + max(4, scaled_px(4, self, minimum=2))
        )
        self.frame_label = QLabel("Frame -", panel)
        self.frame_label.setFixedWidth(
            self.frame_label.fontMetrics().horizontalAdvance("Frame 9999999")
            + max(8, scaled_px(8, self, minimum=4))
        )
        self.frame_label.setToolTip("Zero-based decoded frame index")

        self.speed_combo = QComboBox(panel)
        self.speed_combo.addItems(SPEED_OPTIONS)
        self.speed_combo.setCurrentText("1x")
        self.speed_combo.setToolTip("Playback speed")

        self.timeline_widget = TimelineWidget(panel)
        self.timeline_widget.setMinimumWidth(max(200, scaled_px(220, self)))
        self.timeline_widget.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )

        self.play_button = QPushButton("Play", panel)
        play_metrics = self.play_button.fontMetrics()
        self.play_button.setFixedWidth(
            max(
                play_metrics.horizontalAdvance("Play"),
                play_metrics.horizontalAdvance("Pause"),
            )
            + max(24, scaled_px(28, self, minimum=24))
        )
        self.play_button.setToolTip("Play or pause playback")

        self.frame_nav_edit = QLineEdit(panel)
        self.frame_nav_edit.setFixedWidth(
            self.frame_nav_edit.fontMetrics().horizontalAdvance("9999999")
            + max(18, scaled_px(20, self, minimum=16))
        )
        self.frame_nav_edit.setToolTip(
            "Enter a zero-based frame number and press Enter or Go to navigate"
        )
        self.frame_nav_go_button = QPushButton("Go", panel)
        self.frame_nav_go_button.setToolTip("Jump to the entered video frame")
        self.match_time_nav_edit = QLineEdit(panel)
        self.match_time_nav_edit.setPlaceholderText("MM:SS")
        self.match_time_nav_edit.setFixedWidth(
            max(
                scaled_px(72, self, minimum=64),
                self.match_time_nav_edit.fontMetrics().horizontalAdvance("88:88")
                + max(18, scaled_px(20, self, minimum=16)),
            )
        )
        self.match_time_nav_edit.setToolTip(
            "Enter a match time (MM:SS) in the current half and press Enter or Go to navigate"
        )
        self.match_time_nav_go_button = QPushButton("Go", panel)
        self.match_time_nav_go_button.setToolTip("Jump to the entered match time")

        transport.addWidget(self.match_time_label)
        transport.addWidget(self.half_label)
        transport.addWidget(self.frame_label)
        transport.addWidget(self.play_button)
        timeline_column = QVBoxLayout()
        timeline_column.setContentsMargins(0, 0, 0, 0)
        timeline_column.setSpacing(0)
        timeline_column.addWidget(self.timeline_widget)
        navigation_inputs_row = QHBoxLayout()
        navigation_inputs_row.setContentsMargins(0, 0, 0, 0)
        navigation_inputs_row.setSpacing(scaled_px(4, self, minimum=2))
        navigation_inputs_row.addStretch(1)
        navigation_inputs_row.addWidget(QLabel("Frame:", panel))
        navigation_inputs_row.addWidget(self.frame_nav_edit)
        navigation_inputs_row.addWidget(self.frame_nav_go_button)
        navigation_inputs_row.addSpacing(scaled_px(12, self, minimum=8))
        navigation_inputs_row.addWidget(QLabel("Match time:", panel))
        navigation_inputs_row.addWidget(self.match_time_nav_edit)
        navigation_inputs_row.addWidget(self.match_time_nav_go_button)
        navigation_inputs_row.addStretch(1)
        timeline_column.addLayout(navigation_inputs_row)
        transport.addLayout(timeline_column, 1)
        transport.addWidget(self.speed_combo)
        panel_layout.addLayout(transport)

        self.detection_info_label = QLabel("", panel)
        self.detection_info_label.hide()
        self.detection_info_label.setToolTip("Detection status and selected detection coordinates")

        root.addWidget(panel)
        self.setCentralWidget(central)

        self.device_metrics_label = QLabel("", self)
        self.device_metrics_label.setToolTip(
            "Live device telemetry shown while Process Match is running"
        )
        self.device_metrics_label.setVisible(False)
        if not self.mac_mode:
            self.statusBar().addPermanentWidget(self.device_metrics_label)

    def _build_navigation_panel(self, parent: QWidget) -> QWidget:
        panel = QWidget(parent)
        layout = QVBoxLayout(panel)
        margins = scaled_margins(4, 4, 4, 4, panel)
        layout.setContentsMargins(margins.left(), margins.top(), margins.right(), margins.bottom())
        layout.setSpacing(scaled_px(3, panel, minimum=2))

        self.navigation_separator = QFrame(panel)
        self.navigation_separator.setFrameShape(QFrame.Shape.HLine)
        self.navigation_separator.setFrameShadow(QFrame.Shadow.Sunken)
        layout.addWidget(self.navigation_separator)

        control_row = QHBoxLayout()
        control_row.setSpacing(scaled_px(4, panel, minimum=2))
        control_row.addWidget(QLabel("Half:", panel))
        self.half_combo = QComboBox(panel)
        self.half_combo.addItems(["1", "2"])
        self.half_combo.setToolTip("Match half used for match-clock mapping")
        control_row.addWidget(self.half_combo)
        control_row.addSpacing(scaled_px(6, panel, minimum=4))
        self.anchor_label = QLabel("Anchor:", panel)
        self.anchor_label.setToolTip(ANCHOR_TOOLTIP)
        control_row.addWidget(self.anchor_label)
        self.anchor_edit = QLineEdit(panel)
        anchor_min = max(56, scaled_px(64, panel))
        self.anchor_edit.setMinimumWidth(anchor_min)
        self.anchor_edit.setMaximumWidth(max(anchor_min + 16, scaled_px(80, panel)))
        self.anchor_edit.setToolTip(ANCHOR_TOOLTIP)
        control_row.addWidget(self.anchor_edit)
        control_row.addStretch(1)
        layout.addLayout(control_row)
        return panel

    def _connect_signals(self) -> None:
        self.new_project_action.triggered.connect(self._new_project_dialog)
        self.open_project_action.triggered.connect(self._open_project_dialog)
        self.process_match_action.triggered.connect(self._on_process_match_triggered)
        self.new_event_action.triggered.connect(self._on_new_event_requested)
        self.save_event_action.triggered.connect(self._on_save_event_shortcut)
        self.delete_event_action.triggered.connect(self._on_delete_event_shortcut)
        self.undo_action.triggered.connect(self._on_undo_requested)
        self.redo_action.triggered.connect(self._on_redo_requested)
        self.history_action.triggered.connect(self.open_history_dialog)
        self.import_events_action.triggered.connect(self._import_events_dialog)
        self.export_events_action.triggered.connect(self._export_events_dialog)
        self.save_events_action.triggered.connect(self._on_save_events_csv_triggered)
        self.export_json_action.triggered.connect(self._export_events_json_dialog)
        self.import_shot_json_action.triggered.connect(self._import_shot_json_dialog)
        self.export_shot_json_action.triggered.connect(self._export_shot_json_dialog)
        self.backup_action.triggered.connect(self._backup_project_dialog)
        self.check_project_action.triggered.connect(self.check_project_integrity)
        self.templates_action.triggered.connect(self.open_template_editor)
        self.shortcuts_action.triggered.connect(self.open_shortcut_dialog)
        self.config_action.triggered.connect(self.open_config_dialog)
        self.status_history_action.triggered.connect(self.open_status_history_dialog)
        self.match_queue_action.triggered.connect(self.open_match_queue_dialog)
        self.mac_paths_action.triggered.connect(self.open_mac_paths_dialog)
        self.report_action.triggered.connect(self.open_report_dialog)
        self.autosave_action.triggered.connect(self.open_autosave_dialog)
        self.editor_toggle_action.toggled.connect(self._on_editor_visibility_toggled)
        self.main_splitter.splitterMoved.connect(self._on_splitter_moved)
        self.open_action.triggered.connect(self._open_video_dialog)
        self.load_detections_action.triggered.connect(self._open_detection_dialog)
        self.show_detections_action.toggled.connect(self._on_show_detections_toggled)
        self.show_ids_action.toggled.connect(self.detection_overlay.set_show_ids)
        self.show_coords_action.toggled.connect(self.detection_overlay.set_show_coordinates)
        self.show_pitch_lines_action.toggled.connect(self._on_show_pitch_lines_toggled)
        self.show_keypoints_action.toggled.connect(self._on_show_keypoints_toggled)
        self.play_button.clicked.connect(self._toggle_playback)
        self.timeline_widget.seekRequested.connect(self._on_timeline_seek)
        self.half_combo.currentIndexChanged.connect(self._on_half_combo_changed)
        self.anchor_edit.editingFinished.connect(self._apply_anchor_entry)
        self.frame_nav_edit.returnPressed.connect(self._navigate_from_frame_input)
        self.frame_nav_go_button.clicked.connect(self._navigate_from_frame_input)
        self.match_time_nav_edit.returnPressed.connect(self._navigate_from_match_time_input)
        self.match_time_nav_go_button.clicked.connect(self._navigate_from_match_time_input)
        self.speed_combo.currentTextChanged.connect(self._on_speed_combo_changed)

        self.controller.videoOpened.connect(self._on_video_opened)
        self.controller.frameDisplayed.connect(self._on_frame_displayed)
        self.controller.navigationFinished.connect(self._on_navigation_finished)
        self.controller.playbackStateChanged.connect(self._on_playback_state_changed)
        self.controller.speedChanged.connect(self._on_speed_changed)
        self.controller.errorOccurred.connect(self._on_error)
        self.loadingStageReported.connect(
            self._on_loading_stage_reported, Qt.ConnectionType.QueuedConnection
        )

        self.detection_overlay.selectionChanged.connect(self._on_detection_selection_changed)
        self.detection_overlay.ambiguityRequested.connect(self._on_ambiguity_requested)
        self.detection_overlay.statusMessage.connect(self._on_detection_status_message)
        self.detection_controller.partialLoaded.connect(self._on_detection_partial_loaded)
        self.detection_controller.loaded.connect(self._on_detection_loaded)
        self.detection_controller.failed.connect(self._on_detection_failed)

        if not self.mac_mode:
            self.live_processing_controller.started.connect(self._on_live_processing_started)
            self.live_processing_controller.progress.connect(self._on_live_processing_progress)
            self.live_processing_controller.annotationsUpdated.connect(
                self._on_live_annotations_updated
            )
            self.live_processing_controller.rateUpdated.connect(self._on_live_processing_rate)
            self.live_processing_controller.finished.connect(self._on_live_processing_finished)
            if self.match_queue_manager is not None:
                self.match_queue_manager.jobStarted.connect(self._on_queue_job_started)
            self.device_metrics_monitor.metricsUpdated.connect(self._on_device_metrics_updated)

        self.event_table.eventSelected.connect(self._on_event_selected)
        self.event_table.eventFieldEdited.connect(self._on_event_table_field_edited)
        self.event_table.deleteRequested.connect(self._on_event_table_delete_requested)
        self.event_editor.saveRequested.connect(self._on_editor_save_requested)
        self.event_editor.deleteRequested.connect(self._on_editor_delete_requested)
        self.event_editor.draftCleared.connect(self._on_editor_draft_cleared)
        self.event_editor.statusMessage.connect(self._on_editor_status_message)
        self.event_editor.jumpRequested.connect(self._on_editor_jump_requested)
        self.event_editor.teamSelected.connect(self.formation_panel.set_selected_team)
        self.formation_panel.playerClicked.connect(self._on_formation_player_clicked)

        self.event_runner.taskSucceeded.connect(self._on_event_task_succeeded)
        self.event_runner.taskFailed.connect(self._on_event_task_failed)

    @property
    def detection_dataset(self) -> DetectionDataset | None:
        return self._detection_dataset

    @property
    def detection_index(self) -> DetectionIndex | None:
        return self._detection_index

    @property
    def detection_warnings(self) -> tuple[str, ...]:
        return self._detection_warnings

    @property
    def workspace_warnings(self) -> tuple[str, ...]:
        return self._workspace_warnings

    @property
    def history_dialog(self) -> HistoryDialog | None:
        return self._history_dialog

    @property
    def status_history_dialog(self) -> StatusHistoryDialog | None:
        return self._status_history_dialog

    @property
    def match_queue_dialog(self) -> MatchQueueDialog | None:
        return self._match_queue_dialog

    @property
    def mac_paths_dialog(self) -> MacPathsDialog | None:
        return self._mac_paths_dialog

    @property
    def last_integrity_report(self) -> IntegrityReport | None:
        return self._last_integrity_report

    @property
    def shortcut_dialog(self) -> ShortcutBookDialog | None:
        return self._shortcut_dialog

    @property
    def shortcut_bindings(self) -> dict[str, tuple[str, ...]]:
        return {spec.key: self._shortcut_bindings.get(spec.key, ()) for spec in SHORTCUT_SPECS}

    def _apply_shortcut_bindings(self, bindings: dict[str, tuple[str, ...]]) -> None:
        normalized: dict[str, tuple[str, ...]] = {}
        for spec in SHORTCUT_SPECS:
            sequences: list[str] = []
            for sequence in bindings.get(spec.key, ()):
                canonical = canonical_sequence(sequence)
                if canonical and canonical not in sequences:
                    sequences.append(canonical)
            normalized[spec.key] = tuple(sequences)
        for key in ACTION_SHORTCUT_KEYS:
            action = self._shortcut_actions.get(key)
            if action is None:
                continue
            action.setShortcuts([QKeySequence(sequence) for sequence in normalized[key]])
        self._shortcut_bindings = normalized
        self._playback_shortcuts = playback_shortcut_map(normalized)
        self._update_shortcut_tooltips()

    def _shortcut_hint(self, key: str) -> str:
        sequences = self._shortcut_bindings.get(key, ())
        if not sequences:
            return "unassigned"
        return display_sequences(sequences)

    def _update_shortcut_tooltips(self) -> None:
        self.load_detections_action.setToolTip(
            "Load detection JSON manually "
            f"({self._shortcut_hint('load_detections')}; root raw_coordinates.json loads "
            "automatically when a project is opened; metadata.json sidecar is detected "
            "automatically)"
        )
        self.new_event_action.setToolTip(
            f"Start an empty event draft in the editor ({self._shortcut_hint('new_event')})"
        )
        self.save_event_action.setToolTip(
            f"Validate and save the current event draft ({self._shortcut_hint('save_event')})"
        )
        self.delete_event_action.setToolTip(
            f"Delete the event loaded in the editor ({self._shortcut_hint('delete_event')})"
        )
        self.undo_action.setToolTip(
            f"Undo the latest event operation ({self._shortcut_hint('undo')}, persistent)"
        )
        self.redo_action.setToolTip(
            f"Redo the next undone operation ({self._shortcut_hint('redo')})"
        )
        self.history_action.setToolTip(
            "View persistent operation history; restore deleted or edited events "
            f"({self._shortcut_hint('history')})"
        )
        self.templates_action.setToolTip(
            "Edit event templates where the schema permits presentation/requiredness changes "
            f"({self._shortcut_hint('templates')})"
        )
        self.shortcuts_action.setToolTip(
            f"Show and customize keyboard shortcuts ({self._shortcut_hint('shortcuts')})"
        )

    @Slot(object)
    def _on_shortcuts_saved(self, bindings: object) -> None:
        if not isinstance(bindings, dict):
            return
        normalized: dict[str, tuple[str, ...]] = {}
        for spec in SHORTCUT_SPECS:
            value = bindings.get(spec.key, ())
            sequences: list[str] = []
            if isinstance(value, (list, tuple)):
                for item in value:
                    if not isinstance(item, str):
                        continue
                    canonical = canonical_sequence(item)
                    if canonical and canonical not in sequences:
                        sequences.append(canonical)
            normalized[spec.key] = tuple(sequences)
        error = validate_shortcut_bindings(normalized)
        if error:
            self.statusBar().showMessage(error, 5000)
            return
        persisted = True
        try:
            save_shortcut_bindings(self._shortcut_path, normalized)
        except OSError as exc:
            persisted = False
            self.statusBar().showMessage(
                f"Keyboard shortcuts applied, but could not be saved: {exc}", 6000
            )
        self._apply_shortcut_bindings(normalized)
        if persisted:
            self.statusBar().showMessage("Keyboard shortcuts saved.", 4000)

    @property
    def last_shot_import_result(self) -> ShotImportResult | None:
        return self._last_shot_import_result

    def open_video_path(
        self,
        path: str,
        half: int | None = None,
        *,
        restore_frame: int | None = None,
    ) -> None:
        self._reset_navigation_state()
        if half is not None:
            self._set_half_timeline(half)
        resolved = Path(path).resolve()
        already_opening = (
            self._pending_open_video_path is not None and self._pending_open_video_path == resolved
        )
        already_open = (
            self._metadata is not None and Path(self._metadata.path).resolve() == resolved
        )
        if self._project_loading_active:
            if already_open:
                self._loading_expected_video_path = resolved
                self._set_loading_stage("video", LOADING_STAGE_DONE, "Loaded")
                self._maybe_finish_project_loading()
            elif not already_opening:
                self._loading_expected_video_path = resolved
                self._set_loading_stage(
                    "video", LOADING_STAGE_ACTIVE, f"Opening {Path(path).name}..."
                )
        if already_opening or already_open:
            if restore_frame is not None and restore_frame >= 0:
                if already_open:
                    self.controller.seek_to_frame(restore_frame)
                else:
                    self._pending_restore_frame = int(restore_frame)
            return
        self._pending_open_video_path = resolved
        self._workspace_video_path = str(path)
        if restore_frame is not None and restore_frame >= 0:
            self._pending_restore_frame = int(restore_frame)
        else:
            self._pending_restore_frame = None
            self._workspace_frame_index = None
            self._workspace_elapsed_ms = None
        self.statusBar().showMessage(f"Opening {Path(path).name}...")
        self.controller.open_video(str(path))

    def load_detection_path(self, path: str, metadata_path: str | None = None) -> None:
        self._pending_live_detection_path = None
        name = Path(path).name
        self._workspace_detection_path = str(path)
        existing = self._detection_dataset
        same_source_stable = (
            existing is not None
            and existing.pitch_stabilized
            and Path(existing.source_path).resolve() == Path(path).resolve()
            and (
                metadata_path is None
                or (
                    existing.metadata_path is not None
                    and Path(existing.metadata_path).resolve() == Path(metadata_path).resolve()
                )
            )
        )
        if same_source_stable:
            self._refresh_detection_info()
            self.statusBar().showMessage(f"Updating detections from {name}...")
        else:
            self.detection_info_label.setText(f"Detections: loading {name}...")
            self.statusBar().showMessage(f"Loading detections from {name}...")
        if self._project_loading_active:
            self._loading_expected_detection_path = Path(path).resolve()
            self._set_loading_stage(
                "annotation",
                LOADING_STAGE_ACTIVE,
                "Updating detections..." if same_source_stable else f"Loading {name}...",
            )
        self.detection_controller.load_file(str(path), metadata_path=metadata_path)
        self._schedule_workspace_save()

    @property
    def event_service(self) -> EventService | None:
        return self._event_service

    @property
    def active_project_path(self) -> Path | None:
        return self._active_project_path

    @property
    def template_dialog(self) -> TemplateEditorDialog | None:
        return self._template_dialog

    @property
    def config_dialog(self) -> ConfigDialog | None:
        return self._config_dialog

    @property
    def report_dialog(self) -> ReportDialog | None:
        return self._report_dialog

    def _update_window_title(self) -> None:
        parts = [APP_TITLE]
        if self._event_service is not None:
            parts.append(self._event_service.project.name)
        if self._metadata is not None:
            parts.append(Path(self._metadata.path).name)
        self.setWindowTitle(" — ".join(parts))

    def _update_project_actions(self) -> None:
        config_ok = self._config_error is None
        has_project = config_ok and self._event_service is not None
        self.new_project_action.setEnabled(config_ok)
        self.open_project_action.setEnabled(config_ok)
        self.projects_button.setEnabled(config_ok)
        self.templates_action.setEnabled(config_ok)
        self.config_action.setEnabled(has_project)
        self.report_action.setEnabled(True)
        self.autosave_action.setEnabled(has_project)
        self.save_events_action.setEnabled(has_project)
        self.events_csv_button.setEnabled(has_project)
        self.new_event_action.setEnabled(has_project)
        self.import_events_action.setEnabled(has_project)
        self.export_events_action.setEnabled(has_project)
        self.export_json_action.setEnabled(has_project)
        self.import_shot_json_action.setEnabled(has_project)
        self.export_shot_json_action.setEnabled(has_project)
        self.event_table.setEnabled(has_project)
        self.sort_by_frame_button.setEnabled(has_project)
        self.event_editor.set_project_enabled(has_project)
        self._update_process_match_action()
        self._update_history_actions()

    def _structured_project_root(self) -> Path | None:
        project_path = self._active_project_path
        if project_path is None:
            return None
        root = project_root_for(project_path)
        return root if is_structured_project_root(root) else None

    def _update_process_match_action(self) -> None:
        action = getattr(self, "process_match_action", None)
        if action is None:
            return
        if self.mac_mode:
            action.setText("Process Match")
            action.setToolTip("Match processing is disabled by --no-infer")
            action.setEnabled(False)
            return
        controller = self.live_processing_controller
        if controller.is_running:
            action.setText("Cancel Processing")
            action.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaStop))
            action.setToolTip(
                "Stop the reference pipeline; completed clips remain checkpointed for resume"
            )
            action.setEnabled(True)
        else:
            action.setText("Process Match")
            action.setIcon(self.style().standardIcon(QStyle.StandardPixmap.SP_MediaPlay))
            root = self._structured_project_root()
            processed = False
            if root is not None and self._config_error is None and self._event_service is not None:
                config = PipelineConfig.from_environment()
                processed = is_match_fully_processed(
                    root,
                    sampling_fps=int(self.fps_limit_spin.value()),
                    clip_seconds=config.clip_seconds,
                )
            if processed:
                action.setToolTip("All discovered match videos are fully processed")
            else:
                action.setToolTip(
                    "Split input/videos into keyframe-aligned clips, run the reference pipeline "
                    "in the background, and load annotated detections progressively (resumable "
                    "checkpoint)"
                )
            structured = root is not None
            enabled = bool(
                self._config_error is None
                and self._event_service is not None
                and structured
                and not processed
                and self.event_runner.pending_count() == 0
            )
            action.setEnabled(enabled)

    @Slot(int)
    def _on_fps_limit_changed(self, _value: int) -> None:
        if self.mac_mode:
            return
        self._update_process_match_action()

    @Slot()
    def _on_process_match_triggered(self) -> None:
        if self.mac_mode:
            self.statusBar().showMessage("Match processing is disabled by --no-infer.", 5000)
            return
        if self.live_processing_controller.is_running:
            self.cancel_live_processing()
        else:
            self.start_live_processing()

    @Slot(float)
    def _on_editor_jump_requested(self, seconds: float) -> None:
        self._jump_seconds(seconds)

    def _live_processing_playback_active(self) -> bool:
        return (
            self._playing
            or self._navigation_request_id is not None
            or self._pending_navigation is not None
        )

    def _processing_config(self) -> PipelineConfig:
        return replace(
            PipelineConfig.from_environment(),
            sampling_fps=int(self.fps_limit_spin.value()),
        )

    def start_live_processing(self) -> bool:
        if self.mac_mode:
            self.statusBar().showMessage("Match processing is disabled by --no-infer.", 5000)
            return False
        root = self._structured_project_root()
        if root is None:
            self.statusBar().showMessage(
                "Process Match requires a structured match folder with input/ and output/.",
                8000,
            )
            return False
        if self.live_processing_controller.is_running:
            self.statusBar().showMessage("Live processing is already running.", 5000)
            return False
        config = self._processing_config()
        if is_match_fully_processed(
            root,
            sampling_fps=config.sampling_fps,
            clip_seconds=config.clip_seconds,
        ):
            self.statusBar().showMessage(
                "Process Match is already complete for all discovered match videos.", 6000
            )
            self._update_process_match_action()
            return False
        self._live_processing_project_path = self._active_project_path
        self._pending_live_detection_path = None
        if not self.live_processing_controller.start(
            str(root),
            self._timeline.half,
            config=config,
            playback_active=self._live_processing_playback_active,
        ):
            self._live_processing_project_path = None
            return False
        if self.match_queue_manager is not None:
            self.match_queue_manager.note_external_start(root)
        self.statusBar().showMessage("Starting live processing...", 0)
        self._start_device_metrics_display()
        self._update_process_match_action()
        return True

    def cancel_live_processing(self) -> None:
        if self.mac_mode:
            return
        if not self.live_processing_controller.is_running:
            return
        self.statusBar().showMessage("Stopping live processing...", 0)
        if self.match_queue_manager is not None:
            self.match_queue_manager.cancel_active()

    @Slot()
    def _on_live_processing_started(self) -> None:
        self._update_process_match_action()

    @Slot(object)
    def _on_queue_job_started(self, match: object) -> None:
        if self.mac_mode:
            return
        project_root = Path(match.path)
        folder_name = match.folder_name
        self._live_processing_project_path = default_project_database_path(project_root)
        self._pending_live_detection_path = None
        self._start_device_metrics_display()
        self._update_process_match_action()
        self.statusBar().showMessage(f"Processing {folder_name}...", 0)

    @Slot(str)
    def _on_live_processing_progress(self, message: str) -> None:
        if self.mac_mode:
            return
        self.statusBar().showMessage(message, 12000)
        if " complete (" in message:
            self._refresh_timeline_processed_ranges()

    @Slot(float)
    def _on_live_processing_rate(self, fps: float) -> None:
        if self.mac_mode:
            return
        if not self.live_processing_controller.is_running:
            return
        self._latest_processing_fps = fps
        if self._latest_device_metrics is None:
            self._latest_device_metrics = DeviceMetrics(fps=fps)
        self._render_device_metrics()

    @Slot(bool)
    def _on_metric_visibility_changed(self, _checked: bool) -> None:
        if self.mac_mode:
            return
        if not self.live_processing_controller.is_running:
            return
        if self._latest_device_metrics is None:
            return
        self._render_device_metrics()

    def _enabled_metric_keys(self) -> tuple[str, ...]:
        return tuple(key for key in METRIC_KEYS if self.metric_actions[key].isChecked())

    def _render_device_metrics(self) -> None:
        metrics = self._latest_device_metrics
        if metrics is None:
            return
        metrics = replace(metrics, fps=self._latest_processing_fps)
        enabled = self._enabled_metric_keys()
        self.device_metrics_label.setText(format_device_metrics(metrics, enabled))
        self.device_metrics_label.setToolTip(format_device_metrics_tooltip(metrics, enabled))

    def _start_device_metrics_display(self) -> None:
        if self.mac_mode:
            return
        self._latest_device_metrics = None
        self._latest_processing_fps = None
        self.device_metrics_monitor.start()
        self.device_metrics_label.setText("Device metrics: sampling...")
        self.device_metrics_label.setToolTip(
            "Collecting selected device and pipeline metrics for Process Match..."
        )
        self.device_metrics_label.setVisible(True)

    def _stop_device_metrics_display(self) -> None:
        self.device_metrics_monitor.stop()
        self._latest_device_metrics = None
        self._latest_processing_fps = None
        self.device_metrics_label.clear()
        self.device_metrics_label.setVisible(False)

    @Slot(object)
    def _on_device_metrics_updated(self, metrics: DeviceMetrics) -> None:
        if self.mac_mode:
            return
        if not self.live_processing_controller.is_running:
            return
        self._latest_device_metrics = metrics
        self._render_device_metrics()

    @Slot(int, str)
    def _on_live_annotations_updated(self, half: int, raw_path: str) -> None:
        if self.mac_mode:
            return
        if (
            self._active_project_path is None
            or self._live_processing_project_path != self._active_project_path
        ):
            return
        if half != self._timeline.half:
            return
        self._refresh_timeline_processed_ranges()
        path = Path(raw_path)
        if not path.is_file():
            return
        if self._playing or self.detection_controller.is_loading:
            self._pending_live_detection_path = str(path)
            return
        self.load_detection_path(str(path))

    def _apply_pending_live_detection(self) -> None:
        pending = self._pending_live_detection_path
        if pending is None or self._playing or self.detection_controller.is_loading:
            return
        self._pending_live_detection_path = None
        if Path(pending).is_file():
            self.load_detection_path(pending)

    @Slot(bool, str)
    def _on_live_processing_finished(self, ok: bool, message: str) -> None:
        del ok
        self._live_processing_project_path = None
        self._stop_device_metrics_display()
        self._refresh_timeline_processed_ranges()
        self._apply_pending_live_detection()
        self._update_process_match_action()
        self.statusBar().showMessage(message, 15000)

    def _update_history_actions(self) -> None:
        service = self._event_service
        config_ok = self._config_error is None and service is not None
        idle = self.event_runner.pending_count() == 0
        self.undo_action.setEnabled(bool(config_ok and idle and service.can_undo))
        self.redo_action.setEnabled(bool(config_ok and idle and service.can_redo))
        self.history_action.setEnabled(bool(config_ok and idle))
        self.backup_action.setEnabled(bool(config_ok and idle))
        self.check_project_action.setEnabled(bool(config_ok and idle))
        self._update_process_match_action()

    def _default_new_event_type(self) -> str:
        event_types = self._schema.event_types
        if "pass" in event_types:
            return "pass"
        return event_types[0] if event_types else ""

    def _require_project(self) -> EventService | None:
        if self._config_error is not None:
            self.statusBar().showMessage(f"Configuration error: {self._config_error}", 8000)
            return None
        if self._event_service is None:
            self.statusBar().showMessage(
                "Open or create a project first (Open Project... / New Project...).", 5000
            )
            return None
        return self._event_service

    def _submit_event_task(self, kind: str, func) -> int | None:
        task_id = self.event_runner.submit(kind, func)
        if task_id is None:
            self.statusBar().showMessage("Background event worker is not available.", 6000)
        self._update_history_actions()
        return task_id

    def _mutation_task(self, _service: EventService, mutation):
        return mutation

    def _workspace_state_dict(self) -> dict[str, object]:
        editor_visible = bool(self.editor_toggle_action.isChecked())
        if editor_visible:
            sizes = list(self.main_splitter.sizes())
        elif self._last_splitter_sizes:
            sizes = list(self._last_splitter_sizes)
        else:
            sizes = list(self.main_splitter.sizes())
        current_half = self._timeline.half
        half_states: dict[str, dict[str, object]] = {}
        for half, state in self._half_states.items():
            if half in (1, 2) and half != current_half and state:
                half_states[str(half)] = dict(state)
        half_states[str(current_half)] = self._current_half_state_snapshot()
        return {
            "version": 1,
            "video_path": self._workspace_video_path,
            "video_half": current_half,
            "anchor_ms": self._timeline.anchor_ms,
            "frame_index": self._workspace_frame_index,
            "elapsed_ms": self._workspace_elapsed_ms,
            "detection_path": self._workspace_detection_path,
            "half_states": half_states,
            "editor_visible": editor_visible,
            "splitter_sizes": sizes,
            "autosave_enabled": self._autosave_enabled,
            "autosave_interval_minutes": self._autosave_interval_minutes,
        }

    def _current_half_state_snapshot(self) -> dict[str, object]:
        video_path = self._workspace_video_path
        if video_path is None and self._metadata is not None:
            video_path = str(self._metadata.path)
        return {
            "anchor_ms": int(self._timeline.anchor_ms),
            "frame_index": self._workspace_frame_index,
            "elapsed_ms": self._workspace_elapsed_ms,
            "video_path": video_path,
            "detection_path": self._workspace_detection_path,
        }

    def _record_current_half_state(self) -> None:
        self._half_states[self._timeline.half] = self._current_half_state_snapshot()

    @staticmethod
    def _normalize_half_state(value: object) -> dict[str, object] | None:
        if not isinstance(value, dict):
            return None
        state: dict[str, object] = {}
        anchor = MainWindow._signed_int(value.get("anchor_ms"))
        if anchor is not None:
            state["anchor_ms"] = anchor
        for key in ("frame_index", "elapsed_ms"):
            item = value.get(key)
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0:
                state[key] = item
        for key in ("video_path", "detection_path"):
            item = value.get(key)
            if isinstance(item, str) and item:
                state[key] = item
        return state or None

    @staticmethod
    def _nonnegative_int(value: object) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    @staticmethod
    def _signed_int(value: object) -> int | None:
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        return None

    def flush_workspace_state(self) -> None:
        service = self._event_service
        if service is None:
            return
        try:
            service.save_project_state(self._workspace_state_dict())
        except Exception as exc:
            self.statusBar().showMessage(f"Workspace state save failed: {exc}", 8000)

    def _on_status_history_changed(self, *_args) -> None:
        if self._closing or self._event_service is None:
            return
        if self.status_message_log.entries:
            last_message = self.status_message_log.entries[-1].message
            if last_message.startswith("Status history save failed"):
                return
        self._status_history_save_timer.start()

    def _flush_status_history(self, service: EventService | None = None) -> None:
        self._status_history_save_timer.stop()
        target = service if service is not None else self._event_service
        if target is None:
            return
        records = serialize_status_entries(self.status_message_log.entries)
        self.event_runner.submit(
            "save_status_history",
            partial(target.save_status_history, records),
        )

    def _schedule_workspace_save(self) -> None:
        if self._closing or self._event_service is None:
            return
        self._workspace_save_timer.start()

    def _flush_workspace_state(self) -> None:
        service = self._event_service
        if self._closing or service is None:
            return
        if self.event_runner.pending_count() > 0:
            self._workspace_save_timer.start(250)
            return
        state = self._workspace_state_dict()
        self._submit_event_task("save_state", partial(service.save_project_state, state))

    def _restore_workspace_state(self, service: EventService) -> None:
        state = service.workspace_state()
        self._autosave_enabled = True
        self._autosave_interval_minutes = DEFAULT_AUTOSAVE_INTERVAL_MINUTES
        self._autosave_in_flight = False
        self._autosave_last_status = "Last auto-save: not run yet."
        self._workspace_warnings = ()
        self._half_states = {}
        self._detection_dataset = None
        self._detection_index = None
        self._detection_warnings = ()
        self._last_no_detection_frame = None
        self.detection_overlay.clear()
        self._refresh_detection_info()
        if not isinstance(state, dict):
            warnings: list[str] = []
            if self._metadata is not None:
                self._workspace_video_path = str(self._metadata.path)
            else:
                self._workspace_video_path = None
                if self.mac_mode and self._project_root_video_path() is None:
                    warnings.append(
                        f"Video file not found for half {self._timeline.half} in project folder"
                    )
                self._load_project_root_video()
            self._workspace_detection_path = None
            if self._current_presentation is not None:
                self._workspace_frame_index = self._current_presentation.frame.index
                self._workspace_elapsed_ms = self._current_presentation.elapsed_ms
            else:
                self._workspace_frame_index = None
                self._workspace_elapsed_ms = None
            if self.mac_mode and self._project_root_detection_path() is None:
                warnings.append(
                    f"Detection file not found for half {self._timeline.half} in project folder"
                )
            self._load_project_root_detection()
            self._workspace_warnings = tuple(warnings)
            return

        warnings: list[str] = []
        half_states_value = state.get("half_states")
        restored_half_states: dict[int, dict[str, object]] = {}
        if isinstance(half_states_value, dict):
            for key, value in half_states_value.items():
                try:
                    key_half = int(key)
                except (TypeError, ValueError):
                    continue
                if key_half not in (1, 2):
                    continue
                normalized = self._normalize_half_state(value)
                if normalized is not None:
                    restored_half_states[key_half] = normalized
        self._half_states = restored_half_states
        autosave_enabled_value = state.get("autosave_enabled")
        if isinstance(autosave_enabled_value, bool):
            self._autosave_enabled = autosave_enabled_value
        autosave_interval_value = state.get("autosave_interval_minutes")
        if (
            isinstance(autosave_interval_value, int)
            and not isinstance(autosave_interval_value, bool)
            and AUTOSAVE_INTERVAL_MIN <= autosave_interval_value <= AUTOSAVE_INTERVAL_MAX
        ):
            self._autosave_interval_minutes = autosave_interval_value
        editor_visible = state.get("editor_visible")
        splitter_sizes = state.get("splitter_sizes")
        if (
            isinstance(splitter_sizes, (list, tuple))
            and len(splitter_sizes) == 2
            and all(
                isinstance(size, int) and not isinstance(size, bool) and size > 0
                for size in splitter_sizes
            )
        ):
            if not self.editor_toggle_action.isChecked():
                self.editor_toggle_action.setChecked(True)
            restored_sizes = [int(splitter_sizes[0]), int(splitter_sizes[1])]
            self.main_splitter.setSizes(restored_sizes)
            self._last_splitter_sizes = restored_sizes
            restored_total = sum(restored_sizes)
            if restored_total > 0:
                self._splitter_ratio = restored_sizes[1] / restored_total
            QTimer.singleShot(0, self._fit_video_column_to_canvas)
        if isinstance(editor_visible, bool):
            self.editor_toggle_action.setChecked(editor_visible)

        half_value = state.get("video_half")
        half = (
            half_value
            if isinstance(half_value, int)
            and not isinstance(half_value, bool)
            and half_value in (1, 2)
            else 1
        )
        timeline = HalfTimeline.default_for_half(half)
        active_half_saved = self._half_states.get(half, {})
        anchor_value = self._signed_int(state.get("anchor_ms"))
        if anchor_value is None:
            anchor_value = self._signed_int(active_half_saved.get("anchor_ms"))
        if anchor_value is not None:
            timeline = timeline.with_anchor_ms(anchor_value)
        self._timeline = timeline
        self.controller.set_timeline(self._timeline)
        self._sync_timeline_controls()
        self._refresh_time_labels()

        video_value = state.get("video_path")
        if not (isinstance(video_value, str) and video_value):
            video_value = active_half_saved.get("video_path")
        self._workspace_video_path = (
            video_value if isinstance(video_value, str) and video_value else None
        )
        frame_value = self._nonnegative_int(state.get("frame_index"))
        if frame_value is None:
            frame_value = self._nonnegative_int(active_half_saved.get("frame_index"))
        self._workspace_frame_index = frame_value
        elapsed_value = self._nonnegative_int(state.get("elapsed_ms"))
        if elapsed_value is None:
            elapsed_value = self._nonnegative_int(active_half_saved.get("elapsed_ms"))
        self._workspace_elapsed_ms = elapsed_value
        if self._workspace_video_path:
            video_path = Path(self._workspace_video_path)
            if video_path.is_file():
                self.open_video_path(str(video_path), restore_frame=self._workspace_frame_index)
            else:
                root_video = self._project_root_video_path()
                if root_video is not None:
                    self._workspace_video_path = str(root_video)
                    self.open_video_path(str(root_video))
                else:
                    warnings.append(f"Last video not found: {video_path}")
        else:
            if self.mac_mode and self._project_root_video_path() is None:
                warnings.append(f"Video file not found for half {half} in project folder")
            self._load_project_root_video()

        detection_value = state.get("detection_path")
        if not (isinstance(detection_value, str) and detection_value):
            detection_value = active_half_saved.get("detection_path")
        self._workspace_detection_path = (
            detection_value if isinstance(detection_value, str) and detection_value else None
        )
        if self._workspace_detection_path:
            detection_path = Path(self._workspace_detection_path)
            if detection_path.is_file():
                self.load_detection_path(str(detection_path))
            else:
                fallback = self._project_root_detection_path()
                if fallback is not None:
                    self._workspace_detection_path = str(fallback)
                    self.load_detection_path(str(fallback))
                else:
                    warnings.append(f"Last detection file not found: {detection_path}")
        else:
            if self.mac_mode and self._project_root_detection_path() is None:
                warnings.append(f"Detection file not found for half {half} in project folder")
            self._load_project_root_detection()

        self._workspace_warnings = tuple(warnings)
        self._half_states[half] = self._current_half_state_snapshot()

    def _project_root_detection_path(self, half: int | None = None) -> Path | None:
        project_path = self._active_project_path
        if project_path is None:
            return None
        root = project_root_for(project_path)
        if self._structured_project_root() is not None:
            target_half = half if half in (1, 2) else self._timeline.half
            return find_project_detection(root, half=target_half)
        return find_project_detection(root)

    def _project_root_video_path(self, half: int | None = None) -> Path | None:
        project_path = self._active_project_path
        if project_path is None:
            return None
        root = project_root_for(project_path)
        if self._structured_project_root() is not None:
            videos = discover_project_videos(root)
            target_half = half if half in (1, 2) else self._timeline.half
            if target_half in videos:
                return videos[target_half]
            if len(videos) == 1:
                return next(iter(videos.values()))
            return None
        return find_project_video(root)

    def _load_project_root_video(self) -> None:
        video_path = self._project_root_video_path()
        if video_path is None:
            return
        self.open_video_path(str(video_path))

    def _load_project_root_detection(self) -> None:
        detection_path = self._project_root_detection_path()
        if detection_path is None:
            return
        self._workspace_detection_path = str(detection_path)
        self.load_detection_path(str(detection_path))

    def _choose_project_root(self, title: str) -> Path | None:
        directory = QFileDialog.getExistingDirectory(self, title, "")
        if not directory:
            return None
        return Path(directory)

    def _new_project_dialog(self) -> None:
        root = self._choose_project_root(
            "Choose a project root folder "
            "(SQLite and raw_coordinates.json in it are loaded automatically; "
            "match folders with input/ and output/ are also supported)"
        )
        if root is None:
            return
        try:
            existing = find_project_database(root)
            project_path = default_project_database_path(root)
        except ProjectAssetError as exc:
            self.statusBar().showMessage(f"Project open failed: {exc}", 15000)
            return
        initial_csv = find_project_events_csv(root) if existing is None else None
        project_name = root.name if is_structured_project_root(root) else None
        self.new_project_path(
            project_path,
            project_name=project_name,
            initial_csv_path=initial_csv,
        )

    def _open_project_root(self, root: Path) -> str | None:
        try:
            existing = find_project_database(root)
            if existing is None:
                if not is_structured_project_root(root):
                    message = f"Project open failed: No project database found in {root}"
                    self.statusBar().showMessage(message, 15000)
                    return message
                project_path = default_project_database_path(root)
                initial_csv = find_project_events_csv(root)
            else:
                project_path = existing
                initial_csv = None
        except ProjectAssetError as exc:
            message = f"Project open failed: {exc}"
            self.statusBar().showMessage(message, 15000)
            return message
        project_name = root.name if is_structured_project_root(root) else None
        self.open_project_path(
            project_path,
            project_name=project_name,
            initial_csv_path=initial_csv,
        )
        return None

    def _open_project_dialog(self) -> None:
        root = self._choose_project_root(
            "Open annotation project folder "
            "(SQLite and raw_coordinates.json in it are loaded automatically; "
            "match folders with input/ and output/ are also supported)"
        )
        if root is None:
            return
        self._open_project_root(root)

    def _open_project_task(
        self,
        project_path: Path,
        name: str,
        raw_coordinates_path: str | Path | None,
        generation: int = 0,
    ) -> tuple[EventService, tuple[str, ...], int]:
        def report_progress(stage: str) -> None:
            self.loadingStageReported.emit(generation, stage)

        warnings: list[str] = []
        if raw_coordinates_path:
            copy_detection_assets(raw_coordinates_path, project_root_for(project_path))
        service = EventService.open(
            project_path,
            schema=self._schema,
            templates=self._templates,
            project_name=name,
            progress=report_progress,
            load_events=False,
        )
        return service, tuple(warnings), generation

    def _load_project_events_task(
        self,
        service: EventService,
        generation: int,
        initial_csv_path: Path | None,
    ) -> tuple[EventService, int, tuple[str, ...]]:
        warnings: list[str] = []
        if initial_csv_path is not None:
            try:
                service.import_csv(initial_csv_path, profile_name="legacy", replace_existing=False)
            except Exception as exc:
                warnings.append(f"Could not import {initial_csv_path.name}: {exc}")
        service.reload_events()
        return service, generation, tuple(warnings)

    def _begin_project_loading(self, name: str) -> int:
        self._project_loading_generation += 1
        generation = self._project_loading_generation
        self._project_loading_active = True
        self._loading_open_task_id = None
        self._loading_events_task_id = None
        self._loading_initial_csv_path = None
        self._loading_project_status_message = None
        self._loading_expected_video_path = None
        self._loading_expected_detection_path = None
        self._loading_formation_root = None
        overlay = self.video_canvas.loading_overlay
        overlay.setGeometry(self.video_canvas.rect())
        overlay.start("Opening project", name)
        overlay.set_stage("database", LOADING_STAGE_ACTIVE, "Opening database...")
        overlay.raise_()
        return generation

    def _finish_project_loading(self) -> None:
        self._project_loading_active = False
        self._loading_open_task_id = None
        self._loading_events_task_id = None
        self._loading_initial_csv_path = None
        self._loading_expected_video_path = None
        self._loading_expected_detection_path = None
        self._loading_formation_root = None
        self.video_canvas.loading_overlay.finish()

    def _set_loading_stage(self, key: str, status: str, detail: str = "") -> None:
        if not self._project_loading_active:
            return
        overlay = self.video_canvas.loading_overlay
        if overlay.stage_status(key) is None:
            return
        overlay.set_stage(key, status, detail)
        if key != "events" and status in {
            LOADING_STAGE_DONE,
            LOADING_STAGE_SKIPPED,
            LOADING_STAGE_FAILED,
        }:
            self._maybe_start_project_events_load()

    def _maybe_start_project_events_load(self) -> None:
        if not self._project_loading_active:
            return
        overlay = self.video_canvas.loading_overlay
        if overlay.stage_status("events") != LOADING_STAGE_PENDING:
            return
        if any(
            stage.key != "events" and stage.status in {LOADING_STAGE_PENDING, LOADING_STAGE_ACTIVE}
            for stage in overlay.stages
        ):
            return
        service = self._event_service
        if service is None:
            self._set_loading_stage("events", LOADING_STAGE_FAILED, "No project")
            self._maybe_finish_project_loading()
            return
        generation = self._project_loading_generation
        initial_csv_path = self._loading_initial_csv_path
        self._set_loading_stage("events", LOADING_STAGE_ACTIVE, "Loading events...")
        task_id = self._submit_event_task(
            "load_project_events",
            partial(
                self._load_project_events_task,
                service,
                generation,
                initial_csv_path,
            ),
        )
        if task_id is None:
            self._set_loading_stage(
                "events", LOADING_STAGE_FAILED, "Background event worker is not available."
            )
            self._maybe_finish_project_loading()
            return
        self._loading_events_task_id = task_id

    def _maybe_finish_project_loading(self) -> None:
        if not self._project_loading_active:
            return
        overlay = self.video_canvas.loading_overlay
        if any(
            stage.status in {LOADING_STAGE_PENDING, LOADING_STAGE_ACTIVE}
            for stage in overlay.stages
        ):
            return
        self._finish_project_loading()

    @Slot(int, str)
    def _on_loading_stage_reported(self, generation: int, stage: str) -> None:
        if not self._project_loading_active or generation != self._project_loading_generation:
            return
        overlay = self.video_canvas.loading_overlay
        if stage == "history" and overlay.stage_status("history") == LOADING_STAGE_PENDING:
            self._set_loading_stage("database", LOADING_STAGE_DONE, "Ready")
            self._set_loading_stage("history", LOADING_STAGE_ACTIVE, "Loading history...")

    def _finalize_project_loading_activation(self) -> None:
        if not self._project_loading_active:
            return
        overlay = self.video_canvas.loading_overlay
        if overlay.stage_status("video") == LOADING_STAGE_PENDING:
            self._set_loading_stage("video", LOADING_STAGE_SKIPPED, "No video")
        if overlay.stage_status("annotation") == LOADING_STAGE_PENDING:
            self._set_loading_stage("annotation", LOADING_STAGE_SKIPPED, "No annotation file")
        if overlay.stage_status("formation") == LOADING_STAGE_PENDING:
            self._set_loading_stage("formation", LOADING_STAGE_SKIPPED, "No formation")
        self._maybe_start_project_events_load()
        self._maybe_finish_project_loading()

    def _default_project_name(self, project_path: Path, project_name: str | None) -> str:
        if project_name:
            return project_name
        root = project_root_for(project_path)
        if is_structured_project_root(root):
            return root.name or project_path.stem or "Untitled project"
        return project_path.stem or "Untitled project"

    def new_project_path(
        self,
        path: str | Path,
        project_name: str | None = None,
        *,
        raw_coordinates_path: str | Path | None = None,
        initial_csv_path: str | Path | None = None,
    ) -> None:
        if self._config_error is not None:
            self._require_project()
            return
        self._flush_status_history()
        project_path = Path(path)
        name = self._default_project_name(project_path, project_name)
        generation = self._begin_project_loading(name)
        self._loading_initial_csv_path = Path(initial_csv_path) if initial_csv_path else None
        self.statusBar().showMessage(f"Opening project {name}...")
        task_id = self._submit_event_task(
            "open_project",
            partial(
                self._open_project_task,
                project_path,
                name,
                raw_coordinates_path,
                generation,
            ),
        )
        if task_id is None:
            self._finish_project_loading()
        else:
            self._loading_open_task_id = task_id

    def open_project_path(
        self,
        path: str | Path,
        project_name: str | None = None,
        *,
        raw_coordinates_path: str | Path | None = None,
        initial_csv_path: str | Path | None = None,
    ) -> None:
        if self._config_error is not None:
            self._require_project()
            return
        self._flush_status_history()
        project_path = Path(path)
        name = self._default_project_name(project_path, project_name)
        generation = self._begin_project_loading(name)
        self._loading_initial_csv_path = Path(initial_csv_path) if initial_csv_path else None
        self.statusBar().showMessage(f"Opening project {project_path.name}...")
        task_id = self._submit_event_task(
            "open_project",
            partial(
                self._open_project_task,
                project_path,
                name,
                raw_coordinates_path,
                generation,
            ),
        )
        if task_id is None:
            self._finish_project_loading()
        else:
            self._loading_open_task_id = task_id

    def _activate_project(
        self,
        service: EventService,
        *,
        extra_warnings: tuple[str, ...] = (),
        loading_generation: int | None = None,
    ) -> None:
        if self._event_service is not None and self._event_service is not service:
            self._workspace_save_timer.stop()
            self._status_history_save_timer.stop()
            self._flush_status_history(self._event_service)
            self.flush_workspace_state()
        loading_current = self._project_loading_active and (
            loading_generation is None or loading_generation == self._project_loading_generation
        )
        self._autosave_timer.stop()
        self._event_service = service
        self._active_project_path = service.database.path
        self.status_message_log.set_entries(deserialize_status_entries(service.status_history()))
        root = project_root_for(self._active_project_path)
        self._project_half_videos = (
            discover_project_videos(root) if is_structured_project_root(root) else {}
        )
        self._half_states = {}
        self._pending_live_detection_path = None
        self._last_integrity_report = None
        self._last_shot_import_result = None
        self._pending_table_update_event_id = None
        if loading_current:
            self._loading_expected_video_path = None
            self._loading_expected_detection_path = None
            self._loading_formation_root = None
            self._set_loading_stage("database", LOADING_STAGE_DONE, "Ready")
            self._set_loading_stage("history", LOADING_STAGE_DONE, "Loaded")
        self.event_editor.set_busy(False)
        self.event_table.set_display_order("collection")
        self.event_table.set_events(service.events)
        self._restore_workspace_state(service)
        if extra_warnings:
            self._workspace_warnings = (*self._workspace_warnings, *extra_warnings)
        self._refresh_timeline_processed_ranges()
        self._restart_autosave_timer()
        self._refresh_autosave_action()
        self._load_project_formation()
        if loading_current:
            self._finalize_project_loading_activation()
        context = self._current_video_context()
        self.event_editor.set_video_context(context)
        self.event_editor.start_new_event(
            context=context, event_type=self._default_new_event_type()
        )
        self.event_table.clear_selection()
        self._update_project_actions()
        self._update_window_title()
        message = (
            f"Project: {service.project.name} | {service.event_count()} event(s) | "
            f"{self._active_project_path.name}"
        )
        if self._workspace_warnings:
            message += " | Recovery notice: " + "; ".join(self._workspace_warnings)
            self.statusBar().showMessage(message, 15000)
        else:
            self.statusBar().showMessage(message, 8000)
        self._loading_project_status_message = message
        if self._history_dialog is not None:
            self._refresh_history_dialog()

    def _apply_loaded_project_events(
        self,
        service: EventService,
        generation: int | None,
        warnings: tuple[str, ...],
        task_id: int,
    ) -> None:
        if warnings:
            self._workspace_warnings = (*self._workspace_warnings, *warnings)
        self.event_table.set_events(service.events)
        self._refresh_formation_substitutions()
        self._update_window_title()
        loading_current = (
            self._project_loading_active
            and generation is not None
            and generation == self._project_loading_generation
            and task_id == self._loading_events_task_id
        )
        if loading_current:
            self._loading_events_task_id = None
            self._set_loading_stage(
                "events", LOADING_STAGE_DONE, f"{service.event_count()} event(s)"
            )
            self._maybe_finish_project_loading()
        if self._active_project_path is not None:
            message = (
                f"Project: {service.project.name} | {service.event_count()} event(s) | "
                f"{self._active_project_path.name}"
            )
            if self._workspace_warnings:
                message += " | Recovery notice: " + "; ".join(self._workspace_warnings)
            if (
                warnings
                or self.statusBar().currentMessage() == self._loading_project_status_message
            ):
                self.statusBar().showMessage(message, 15000 if self._workspace_warnings else 8000)
            self._loading_project_status_message = message

    def _apply_history_result(
        self,
        service: EventService,
        result: object,
    ) -> None:
        if not isinstance(result, HistoryActionResult):
            return
        self.event_editor.set_busy(False)
        self.event_table.set_events(service.events)
        self._refresh_formation_substitutions()
        event = result.event
        if event is not None and event.id is not None:
            self.event_table.select_event_id(event.id)
            try:
                template = service.template_for_event(event)
            except Exception as exc:
                self.statusBar().showMessage(
                    f"{result.description}. Template display failed: {exc}", 10000
                )
                return
            self.event_editor.load_event(event, template)
        else:
            current = self.event_editor.current_record()
            still_exists = current.id is not None and any(
                item.id == current.id for item in service.events
            )
            if self.event_editor.mode == "edit" and not still_exists:
                self.event_editor.start_new_event(
                    context=self._current_video_context(),
                    event_type=self._default_new_event_type(),
                )
                self.event_table.clear_selection()
        message = result.description
        self.statusBar().showMessage(message, 8000)

    @Slot()
    def _on_undo_requested(self) -> None:
        self.undo_history()

    @Slot()
    def _on_redo_requested(self) -> None:
        self.redo_history()

    def undo_history(self) -> None:
        service = self._require_project()
        if service is None:
            return
        if not service.can_undo:
            self.statusBar().showMessage("Nothing to undo.", 4000)
            return
        self.statusBar().showMessage("Undoing...")
        self.event_editor.set_busy(True)
        if self._submit_event_task("undo", self._mutation_task(service, service.undo)) is None:
            self.event_editor.set_busy(False)

    def redo_history(self) -> None:
        service = self._require_project()
        if service is None:
            return
        if not service.can_redo:
            self.statusBar().showMessage("Nothing to redo.", 4000)
            return
        self.statusBar().showMessage("Redoing...")
        self.event_editor.set_busy(True)
        if self._submit_event_task("redo", self._mutation_task(service, service.redo)) is None:
            self.event_editor.set_busy(False)

    def open_history_dialog(self) -> None:
        service = self._require_project()
        if service is None:
            return
        if self._history_dialog is None:
            dialog = HistoryDialog(self)
            dialog.undoRequested.connect(self._on_undo_requested)
            dialog.redoRequested.connect(self._on_redo_requested)
            dialog.recoverRequested.connect(self._on_recover_requested)
            dialog.finished.connect(self._on_history_dialog_finished)
            self._history_dialog = dialog
        self._history_dialog.show()
        self._history_dialog.raise_()
        self._history_dialog.activateWindow()
        self._refresh_history_dialog()

    @Slot()
    def _on_history_dialog_finished(self) -> None:
        dialog = self._history_dialog
        self._history_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    def open_match_queue_dialog(self) -> None:
        if self.mac_mode:
            self.statusBar().showMessage("Match processing is disabled by --no-infer.", 5000)
            return
        if self._match_queue_dialog is None:
            dialog = MatchQueueDialog(
                self.match_queue_manager,
                self.match_library_root,
                self,
                auto_rescan=False,
            )
            dialog.finished.connect(self._on_match_queue_dialog_finished)
            dialog.libraryRootChanged.connect(self._on_match_queue_library_changed)
            self._match_queue_dialog = dialog
        self._match_queue_dialog.rescan()
        self._match_queue_dialog.show()
        self._match_queue_dialog.raise_()
        self._match_queue_dialog.activateWindow()

    @Slot(str)
    def _on_match_queue_library_changed(self, root: str) -> None:
        path = Path(root)
        self.match_library_root = path
        if self.match_queue_manager is not None:
            self.match_queue_manager.set_match_root(path)
        settings_path = self._match_library_settings_path

        def persist() -> str:
            save_match_library_root(settings_path, path)
            return str(path)

        task_id = self.event_runner.submit("save_match_library", persist)
        if task_id is None:
            self.statusBar().showMessage("Background event worker is not available.", 6000)

    def _current_project_root_text(self) -> str:
        if self._active_project_path is None:
            return ""
        return str(project_root_for(self._active_project_path))

    def open_report_dialog(self) -> ReportDialog | None:
        root_text = self._current_project_root_text()
        dialog = self._report_dialog
        if dialog is None:
            dialog = ReportDialog(root_text or None, self)
            dialog.finished.connect(self._on_report_dialog_finished)
            dialog.reportFinished.connect(self._on_report_finished)
            self._report_dialog = dialog
        elif root_text and dialog.project_root in (None, DEFAULT_REPORT_PROJECT_ROOT):
            dialog.set_project_root(root_text)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    @Slot()
    def _on_report_dialog_finished(self) -> None:
        dialog = self._report_dialog
        self._report_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    @Slot(bool, str)
    def _on_report_finished(self, ok: bool, message: str) -> None:
        self.statusBar().showMessage(message, 10000 if ok else 15000)

    def open_mac_paths_dialog(self) -> MacPathsDialog | None:
        if not self.mac_mode:
            return None
        dialog = self._mac_paths_dialog
        if dialog is None:
            dialog = MacPathsDialog(self)
            dialog.loadProjectRoot.connect(self._on_mac_project_root_loaded)
            dialog.finished.connect(self._on_mac_paths_dialog_finished)
            self._mac_paths_dialog = dialog
        dialog.clear_error()
        dialog.set_project_root(self._current_project_root_text())
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.focus_path("project_root")
        return dialog

    @Slot()
    def _on_mac_paths_dialog_finished(self) -> None:
        dialog = self._mac_paths_dialog
        self._mac_paths_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    @Slot(str)
    def _on_mac_project_root_loaded(self, raw_path: str) -> None:
        dialog = self._mac_paths_dialog
        if dialog is None:
            return
        root = Path(raw_path).expanduser()
        if not root.is_dir():
            message = f"Project folder not found: {raw_path}"
            dialog.set_error(message)
            self.statusBar().showMessage(message, 15000)
            return
        error = self._open_project_root(root)
        if error:
            dialog.set_error(error)
        else:
            dialog.clear_error()

    @Slot()
    def _on_match_queue_dialog_finished(self) -> None:
        dialog = self._match_queue_dialog
        self._match_queue_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    def open_status_history_dialog(self) -> None:
        if self._status_history_dialog is None:
            dialog = StatusHistoryDialog(self.status_message_log, self)
            dialog.finished.connect(self._on_status_history_dialog_finished)
            self._status_history_dialog = dialog
        self._status_history_dialog.show()
        self._status_history_dialog.raise_()
        self._status_history_dialog.activateWindow()

    @Slot()
    def _on_status_history_dialog_finished(self) -> None:
        dialog = self._status_history_dialog
        self._status_history_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    def open_shortcut_dialog(self) -> None:
        if self._shortcut_dialog is None:
            dialog = ShortcutBookDialog(self, bindings=self.shortcut_bindings)
            dialog.shortcutsSaved.connect(self._on_shortcuts_saved)
            dialog.finished.connect(self._on_shortcut_dialog_finished)
            self._shortcut_dialog = dialog
        self._shortcut_dialog.show()
        self._shortcut_dialog.raise_()
        self._shortcut_dialog.activateWindow()

    @Slot()
    def _on_shortcut_dialog_finished(self) -> None:
        dialog = self._shortcut_dialog
        self._shortcut_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    def open_config_dialog(self) -> None:
        service = self._require_project()
        project_path = self._active_project_path
        if service is None or project_path is None:
            return
        root = project_root_for(project_path)
        path = editable_config_path(root)
        if self._config_dialog is None:
            dialog = ConfigDialog(self)
            dialog.saveRequested.connect(self._on_config_save_requested)
            dialog.finished.connect(self._on_config_dialog_finished)
            self._config_dialog = dialog
        self._config_dialog.set_loading(path)
        self._config_dialog.show()
        self._config_dialog.raise_()
        self._config_dialog.activateWindow()
        if self._submit_event_task("load_config", partial(load_editable_config, root)) is None:
            self._config_dialog.on_save_failed("Background event worker is not available.")

    @Slot()
    def _on_config_dialog_finished(self) -> None:
        dialog = self._config_dialog
        self._config_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    @Slot(object)
    def _on_config_save_requested(self, config: object) -> None:
        dialog = self._config_dialog
        if dialog is None or not isinstance(config, dict):
            return
        path = dialog.config_path
        if path is None:
            return
        dialog.set_busy(True)
        if (
            self._submit_event_task("save_config", partial(save_project_config, path, config))
            is None
        ):
            dialog.on_save_failed("Background event worker is not available.")

    def _refresh_history_dialog(self) -> None:
        dialog = self._history_dialog
        service = self._event_service
        if dialog is None or service is None:
            return
        if self.event_runner.pending_count() > 0:
            return

        def load() -> tuple[list[object], bool, bool]:
            entries = list(service.history())
            availability = service.history_availability
            return entries, availability.can_undo, availability.can_redo

        self._submit_event_task("load_history", load)

    @Slot(int)
    def _on_recover_requested(self, history_id: int) -> None:
        service = self._require_project()
        if service is None:
            return
        self.statusBar().showMessage(f"Restoring from history #{history_id}...")
        self.event_editor.set_busy(True)
        if (
            self._submit_event_task(
                "recover_event",
                self._mutation_task(service, partial(service.recover_event, history_id)),
            )
            is None
        ):
            self.event_editor.set_busy(False)

    def _backup_project_dialog(self) -> None:
        service = self._require_project()
        if service is None:
            return
        directory = str(self._active_project_path.parent) if self._active_project_path else ""
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        default_name = f"{self._active_project_path.stem}-backup-{stamp}.sqlite"
        default_path = str(Path(directory) / default_name) if directory else default_name
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Backup project database",
            default_path,
            "SQLite backup (*.sqlite);;SQLite database (*.db);;All files (*)",
        )
        if path:
            self.backup_project_path(path)

    def backup_project_path(self, path: str | Path) -> None:
        service = self._require_project()
        if service is None:
            return
        destination = Path(path)
        self.statusBar().showMessage(f"Saving backup {destination.name}...")
        self._submit_event_task(
            "backup_database",
            partial(service.backup_database, destination),
        )

    @Slot()
    def _on_new_event_requested(self) -> None:
        service = self._require_project()
        if service is None:
            return
        self.event_editor.set_busy(False)
        self.event_editor.start_new_event(
            context=self._current_video_context(),
            event_type=self._default_new_event_type(),
        )
        self.event_table.clear_selection()
        self.statusBar().showMessage(
            "New event draft — choose event type, fill required fields, then Save.", 5000
        )

    @Slot()
    def _on_editor_draft_cleared(self) -> None:
        self.event_table.clear_selection()

    def _restore_event_table(self, service: EventService, event_id: int | None) -> None:
        self.event_table.set_events(service.events)
        if event_id is not None:
            self.event_table.select_event_id(event_id)

    @Slot(int, str, str)
    def _on_event_table_field_edited(self, event_id: int, field_name: str, text: str) -> None:
        service = self._require_project()
        if service is None:
            return
        record = next((item for item in service.events if item.id == event_id), None)
        if record is None:
            self._restore_event_table(service, None)
            self.statusBar().showMessage(f"Event #{event_id} is not in this project.", 5000)
            return
        field = self._schema.fields_by_name.get(field_name)
        if field is None:
            self._restore_event_table(service, event_id)
            return
        try:
            value = parse_field_text(field, text)
        except ValueError as exc:
            self.statusBar().showMessage(f"Invalid {field.label}: {exc}", 8000)
            self._restore_event_table(service, event_id)
            return
        candidate = record.set_values({field_name: value})
        if candidate == record:
            self._restore_event_table(service, event_id)
            return
        self._pending_table_update_event_id = event_id
        self.statusBar().showMessage(f"Updating event #{event_id}...")
        task_id = self._submit_event_task(
            "update_event_table",
            self._mutation_task(
                service,
                partial(
                    service.update_event,
                    candidate,
                    expected_record_version=record.record_version,
                ),
            ),
        )
        if task_id is None:
            self._pending_table_update_event_id = None
            self._restore_event_table(service, event_id)

    @Slot()
    def _on_hide_events_clicked(self) -> None:
        menu = self._build_hide_events_menu()
        self._hide_events_menu = menu
        button = self.hide_events_button
        menu.popup(button.mapToGlobal(QPoint(0, button.height())))

    def _build_hide_events_menu(self) -> QMenu:
        menu = StayOpenCheckableMenu(self)
        hidden = self.event_table.hidden_event_types()
        for event_type in self._schema.event_types:
            action = menu.addAction(event_type)
            action.setCheckable(True)
            action.setChecked(event_type in hidden)
            action.toggled.connect(partial(self._on_event_type_visibility_toggled, event_type))
        menu.addSeparator()
        show_all_action = menu.addAction("Show All Events")
        show_all_action.setObjectName("show_all_events_action")
        show_all_action.setEnabled(bool(hidden))
        show_all_action.triggered.connect(self._on_show_all_events)
        return menu

    def _on_event_type_visibility_toggled(self, event_type: str, hidden: bool) -> None:
        hidden_types = set(self.event_table.hidden_event_types())
        if hidden:
            hidden_types.add(event_type)
        else:
            hidden_types.discard(event_type)
        self.event_table.set_hidden_event_types(hidden_types)
        self.statusBar().showMessage(
            f"{event_type} events hidden." if hidden else f"{event_type} events shown.",
            4000,
        )
        if self._hide_events_menu is not None:
            show_all_action = self._show_all_events_action(self._hide_events_menu)
            if show_all_action is not None:
                show_all_action.setEnabled(bool(hidden_types))

    @staticmethod
    def _show_all_events_action(menu: QMenu) -> QAction | None:
        for action in menu.actions():
            if action.objectName() == "show_all_events_action":
                return action
        return None

    @Slot()
    def _on_show_all_events(self) -> None:
        self.event_table.set_hidden_event_types(())
        self.statusBar().showMessage("All event types shown.", 4000)
        if self._hide_events_menu is not None:
            for action in self._hide_events_menu.actions():
                if action.isCheckable():
                    action.blockSignals(True)
                    action.setChecked(False)
                    action.blockSignals(False)
            show_all_action = self._show_all_events_action(self._hide_events_menu)
            if show_all_action is not None:
                show_all_action.setEnabled(False)

    @Slot(int)
    @Slot()
    def _on_sort_events_by_frame(self) -> None:
        service = self._require_project()
        if service is None:
            return
        self.event_table.sort_by_frame()
        count = self.event_table.event_count()
        if count == 0:
            self.statusBar().showMessage("No events to sort.", 4000)
            return
        self.statusBar().showMessage(f"Events sorted by frame ({count}).", 5000)

    def _on_event_table_delete_requested(self, event_id: int) -> None:
        service = self._require_project()
        if service is None:
            return
        record = next((item for item in service.events if item.id == event_id), None)
        if record is None:
            self.statusBar().showMessage(f"Event #{event_id} is not in this project.", 5000)
            return
        self._on_editor_delete_requested(event_id, record.record_version)

    @Slot(int)
    def _on_event_selected(self, event_id: int) -> None:
        service = self._require_project()
        if service is None:
            return
        record = next((item for item in service.events if item.id == event_id), None)
        if record is None:
            self.statusBar().showMessage(f"Event #{event_id} is not in this project.", 5000)
            return
        try:
            template = service.template_for_event(record)
        except Exception as exc:
            self.statusBar().showMessage(f"Cannot edit event #{event_id}: {exc}", 10000)
            return
        self.event_editor.set_busy(False)
        self.event_editor.load_event(record, template)
        self.statusBar().showMessage(
            f"Editing event #{event_id} with {template.label} v{template.version}.", 5000
        )

    @Slot(object)
    def _on_editor_save_requested(self, record: object) -> None:
        if not isinstance(record, EventRecord):
            return
        service = self._require_project()
        if service is None:
            self.event_editor.set_busy(False)
            return
        if record.id is None:
            duplicate = service.find_duplicate_event(record)
            if duplicate is not None:
                message = f"Cannot save: {duplicate_event_message(duplicate)}"
                self._on_editor_status_message(message)
                return
        self.statusBar().showMessage("Saving event...")
        if record.id is None:
            kind = "create_event"
            func = partial(service.create_event, record)
        else:
            kind = "update_event"
            func = partial(
                service.update_event,
                record,
                expected_record_version=record.record_version,
            )
        self.event_editor.set_busy(True)
        if self._submit_event_task(kind, self._mutation_task(service, func)) is None:
            self.event_editor.set_busy(False)

    @Slot(int, int)
    def _on_editor_delete_requested(self, event_id: int, record_version: int) -> None:
        service = self._require_project()
        if service is None:
            return
        if self.confirm_delete:
            answer = QMessageBox.question(
                self,
                "Delete event",
                f"Delete event #{event_id} from this project?\n\n"
                "This removes the event from the project database.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.statusBar().showMessage(f"Deleting event #{event_id}...")
        self.event_editor.set_busy(True)
        task_id = self._submit_event_task(
            "delete_event",
            self._mutation_task(
                service,
                partial(
                    service.delete_event,
                    event_id,
                    expected_record_version=record_version,
                ),
            ),
        )
        if task_id is None:
            self.event_editor.set_busy(False)

    @Slot(str)
    def _on_editor_status_message(self, message: str) -> None:
        timeout = 15000 if message.startswith("Cannot save:") else 6000
        self.statusBar().showMessage(message, timeout)

    @Slot()
    def _on_save_event_shortcut(self) -> None:
        service = self._require_project()
        if service is None:
            return
        self.event_editor.request_save()

    @Slot()
    def _on_delete_event_shortcut(self) -> None:
        service = self._require_project()
        if service is None:
            return
        editor = self.event_editor
        if editor.mode != "edit" or editor.current_record().id is None:
            self.statusBar().showMessage("Select an event to delete first.", 4000)
            return
        editor.request_delete()

    def _import_events_dialog(self) -> None:
        service = self._require_project()
        if service is None:
            return
        start_dir = str(self._active_project_path.parent) if self._active_project_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import events CSV",
            start_dir,
            "CSV files (*.csv);;All files (*)",
        )
        if path:
            self.import_events_csv_path(path)

    def import_events_csv_path(
        self,
        path: str | Path,
        *,
        replace_existing: bool = False,
        confirm_append: bool = True,
    ) -> None:
        service = self._require_project()
        if service is None:
            return
        csv_path = Path(path)
        if (
            confirm_append
            and self.confirm_import_append
            and not replace_existing
            and service.event_count() > 0
        ):
            answer = QMessageBox.question(
                self,
                "Append imported events",
                f"The project already contains {service.event_count()} event(s).\n"
                f"Importing {csv_path.name} will append its rows. Continue?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.statusBar().showMessage(f"Importing {csv_path.name}...")
        self._submit_event_task(
            "import_csv",
            self._mutation_task(
                service,
                partial(
                    service.import_csv,
                    csv_path,
                    profile_name="legacy",
                    replace_existing=replace_existing,
                ),
            ),
        )

    def _safe_project_filename(self, name: str) -> str:
        return sanitize_project_filename(name)

    def autosave_output_path(self) -> Path | None:
        project_path = self._active_project_path
        service = self._event_service
        if project_path is None or service is None:
            return None
        root = project_root_for(project_path)
        return project_events_csv_path(root, service.project.name)

    def _restart_autosave_timer(self) -> None:
        self._autosave_timer.stop()
        self._autosave_timer.setInterval(self._autosave_interval_minutes * 60 * 1000)
        if self._autosave_enabled and self._event_service is not None and not self._closing:
            self._autosave_timer.start()

    def _refresh_autosave_action(self) -> None:
        path = self.autosave_output_path()
        if self._autosave_enabled:
            state = f"on, every {self._autosave_interval_minutes} min"
        else:
            state = "off"
        target = f" -> {path.name}" if path is not None else ""
        self.autosave_action.setToolTip(f"Configure periodic CSV auto-save ({state}{target})")
        if self._autosave_dialog is not None:
            self._autosave_dialog.set_output_path(str(path) if path is not None else "")

    def open_autosave_dialog(self) -> None:
        dialog = self._autosave_dialog
        if dialog is not None:
            dialog.show()
            dialog.raise_()
            dialog.activateWindow()
            return
        path = self.autosave_output_path()
        dialog = AutoSaveDialog(
            self,
            enabled=self._autosave_enabled,
            interval_minutes=self._autosave_interval_minutes,
            output_path=str(path) if path is not None else "",
            last_status=self._autosave_last_status,
        )
        dialog.settingsAccepted.connect(self.apply_autosave_settings)
        dialog.finished.connect(self._on_autosave_dialog_finished)
        self._autosave_dialog = dialog
        dialog.show()

    def _on_autosave_dialog_finished(self, _result: int) -> None:
        dialog = self._autosave_dialog
        self._autosave_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    def autosave_settings(self) -> tuple[bool, int]:
        return self._autosave_enabled, self._autosave_interval_minutes

    def apply_autosave_settings(self, enabled: bool, interval_minutes: int) -> None:
        try:
            interval = int(interval_minutes)
        except (TypeError, ValueError):
            interval = DEFAULT_AUTOSAVE_INTERVAL_MINUTES
        interval = max(AUTOSAVE_INTERVAL_MIN, min(AUTOSAVE_INTERVAL_MAX, interval))
        self._autosave_enabled = bool(enabled)
        self._autosave_interval_minutes = interval
        self._restart_autosave_timer()
        self._refresh_autosave_action()
        self._schedule_workspace_save()
        if self._autosave_enabled:
            path = self.autosave_output_path()
            target = f" to {path.name}" if path is not None else ""
            self.statusBar().showMessage(f"Auto-save enabled: every {interval} min{target}.", 8000)
        else:
            self.statusBar().showMessage("Auto-save disabled.", 5000)

    def _on_autosave_timeout(self) -> None:
        self.run_autosave_now()

    @Slot()
    def _on_save_events_csv_triggered(self) -> None:
        self.save_events_csv_now()

    def save_events_csv_now(self) -> bool:
        service = self._event_service
        if self._closing or service is None:
            return False
        if self._autosave_in_flight:
            self.statusBar().showMessage("Event CSV save is already in progress.", 5000)
            return False
        if service.event_count() == 0:
            self.statusBar().showMessage("No events to save.", 5000)
            return False
        csv_path = self.autosave_output_path()
        if csv_path is None:
            return False

        def run_export() -> tuple[int, str]:
            count = service.export_csv(csv_path, profile_name="legacy")
            return count, str(csv_path)

        self._autosave_in_flight = True
        self.statusBar().showMessage(f"Saving events to {csv_path.name}...")
        task_id = self._submit_event_task("save_events_csv", run_export)
        if task_id is None:
            self._autosave_in_flight = False
            return False
        return True

    def run_autosave_now(self) -> bool:
        service = self._event_service
        if self._closing or service is None or not self._autosave_enabled:
            return False
        if self._autosave_in_flight:
            return False
        if service.event_count() == 0:
            return False
        csv_path = self.autosave_output_path()
        if csv_path is None:
            return False

        def run_export() -> tuple[int, str]:
            count = service.export_csv(csv_path, profile_name="legacy")
            return count, str(csv_path)

        self._autosave_in_flight = True
        task_id = self._submit_event_task("autosave_csv", run_export)
        if task_id is None:
            self._autosave_in_flight = False
            return False
        return True

    def _load_project_formation(self) -> None:
        project_path = self._active_project_path
        self.event_editor.set_team_labels(None)
        self.event_editor.set_team_lineups(None)
        self.event_table.set_team_labels(None)
        self._formation_base_display = None
        self._formation_swaps_key = None
        self._formation_lineup_key = None
        if project_path is None:
            self._formation_project_root = None
            self.formation_panel.set_placeholder("No project open")
            if self._project_loading_active:
                self._set_loading_stage("formation", LOADING_STAGE_SKIPPED, "No project")
                self._maybe_finish_project_loading()
            return
        root = project_root_for(project_path)
        self._formation_project_root = str(root)
        if self._project_loading_active:
            self._loading_formation_root = str(root)
            self._set_loading_stage("formation", LOADING_STAGE_ACTIVE, "Loading formation...")
        self.formation_panel.set_loading()
        self._submit_event_task("load_formation", partial(load_formation_display, root))

    def _export_events_dialog(self) -> None:
        service = self._require_project()
        if service is None:
            return
        project_path = self._active_project_path
        root = project_root_for(project_path) if project_path is not None else None
        if root is not None and is_structured_project_root(root):
            default_path = str(project_events_csv_path(root, service.project.name))
        else:
            default_dir = str(project_path.parent) if project_path is not None else ""
            default_name = f"{service.project.name}-events.csv"
            default_path = str(Path(default_dir) / default_name) if default_dir else default_name
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export events CSV",
            default_path,
            "CSV files (*.csv);;All files (*)",
        )
        if path:
            self.export_events_csv_path(path)

    def export_events_csv_path(self, path: str | Path) -> None:
        service = self._require_project()
        if service is None:
            return
        if service.event_count() == 0:
            self.statusBar().showMessage("No events to export.", 5000)
            return
        csv_path = Path(path)

        def run_export() -> tuple[int, str]:
            count = service.export_csv(csv_path, profile_name="legacy")
            return count, str(csv_path)

        self.statusBar().showMessage(f"Exporting events to {csv_path.name}...")
        self._submit_event_task("export_csv", run_export)

    def _export_events_json_dialog(self) -> None:
        service = self._require_project()
        if service is None:
            return
        default_dir = str(self._active_project_path.parent) if self._active_project_path else ""
        default_name = f"{service.project.name}-events.json"
        default_path = str(Path(default_dir) / default_name) if default_dir else default_name
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export events JSON",
            default_path,
            "JSON files (*.json);;All files (*)",
        )
        if path:
            self.export_events_json_path(path)

    def export_events_json_path(self, path: str | Path) -> None:
        service = self._require_project()
        if service is None:
            return
        if service.event_count() == 0:
            self.statusBar().showMessage("No events to export.", 5000)
            return
        json_path = Path(path)

        def run_export() -> tuple[int, str]:
            count = service.export_json(json_path)
            return count, str(json_path)

        self.statusBar().showMessage(f"Exporting events to {json_path.name}...")
        self._submit_event_task("export_json", run_export)

    def _import_shot_json_dialog(self) -> None:
        service = self._require_project()
        if service is None:
            return
        start_dir = str(self._active_project_path.parent) if self._active_project_path else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Import shot.json",
            start_dir,
            "shot.json / JSON files (*.json);;All files (*)",
        )
        if path:
            self.import_shot_json_path(path)

    def import_shot_json_path(self, path: str | Path) -> None:
        service = self._require_project()
        if service is None:
            return
        shot_path = Path(path)
        self.statusBar().showMessage(f"Importing {shot_path.name}...")
        self._submit_event_task("import_shot_json", partial(service.import_shot_json, shot_path))

    def _export_shot_json_dialog(self) -> None:
        service = self._require_project()
        if service is None:
            return
        default_dir = str(self._active_project_path.parent) if self._active_project_path else ""
        default_name = f"{service.project.name}-shot.json"
        default_path = str(Path(default_dir) / default_name) if default_dir else default_name
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export shot JSON",
            default_path,
            "shot.json / JSON files (*.json);;All files (*)",
        )
        if path:
            self.export_shot_json_path(path)

    def export_shot_json_path(self, path: str | Path) -> None:
        service = self._require_project()
        if service is None:
            return
        if service.event_count() == 0:
            self.statusBar().showMessage("No events to export.", 5000)
            return
        if not any(
            event.event_type is not None and str(event.event_type).strip().lower() == "shot"
            for event in service.events
        ):
            self.statusBar().showMessage("No shot events to export.", 5000)
            return
        json_path = Path(path)

        def run_export() -> tuple[int, str]:
            count = service.export_shot_json(json_path)
            return count, str(json_path)

        self.statusBar().showMessage(f"Exporting shots to {json_path.name}...")
        self._submit_event_task("export_shot_json", run_export)

    def check_project_integrity(self) -> None:
        service = self._require_project()
        if service is None:
            return
        self.statusBar().showMessage("Checking project integrity...")
        self._submit_event_task("check_integrity", service.integrity_report)

    def open_template_editor(self) -> None:
        if self._config_error is not None:
            self.statusBar().showMessage(f"Configuration error: {self._config_error}", 8000)
            return
        if self._template_dialog is None:
            dialog = TemplateEditorDialog(self._schema, self._templates, self)
            dialog.saveRequested.connect(self._on_template_save_requested)
            dialog.reloadRequested.connect(self._on_template_reload_requested)
            dialog.finished.connect(self._on_template_dialog_finished)
            self._template_dialog = dialog
        self._template_dialog.show()
        self._template_dialog.raise_()
        self._template_dialog.activateWindow()

    @Slot()
    def _on_template_dialog_finished(self) -> None:
        dialog = self._template_dialog
        self._template_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    @Slot(str, str, object)
    def _on_template_save_requested(self, event_type: str, label: str, fields: object) -> None:
        templates = self._templates
        service = self._event_service
        field_tuple = tuple(fields) if isinstance(fields, (list, tuple)) else fields

        def run_save() -> EventTemplate:
            if service is not None:
                return service.save_template(event_type, label, field_tuple)
            return templates.save_template(event_type, label, field_tuple)

        if self._submit_event_task("template_save", run_save) is None:
            if self._template_dialog is not None:
                self._template_dialog.on_save_failed("Background event worker is not available.")

    @Slot()
    def _on_template_reload_requested(self) -> None:
        templates = self._templates
        service = self._event_service

        def run_reload() -> None:
            if service is not None:
                service.reload_templates()
            else:
                templates.reload()

        if self._submit_event_task("template_reload", run_reload) is None:
            if self._template_dialog is not None:
                self._template_dialog.on_reload_failed("Background event worker is not available.")

    @Slot(int, str, object)
    def _on_event_task_succeeded(self, _task_id: int, kind: str, result: object) -> None:
        self._handle_event_task_succeeded(_task_id, kind, result)
        if self._history_dialog is not None and kind != "load_history":
            self._refresh_history_dialog()
        self._update_history_actions()

    def _handle_event_task_succeeded(self, _task_id: int, kind: str, result: object) -> None:
        if kind == "open_project":
            if isinstance(result, EventService):
                self._activate_project(result)
                return
            if (
                isinstance(result, tuple)
                and len(result) in {2, 3}
                and isinstance(result[0], EventService)
            ):
                extra = result[1]
                generation = (
                    result[2]
                    if len(result) == 3
                    and isinstance(result[2], int)
                    and not isinstance(result[2], bool)
                    else None
                )
                self._activate_project(
                    result[0],
                    extra_warnings=extra if isinstance(extra, tuple) else (),
                    loading_generation=generation,
                )
                return
        if kind == "load_project_events" and isinstance(result, tuple) and len(result) == 3:
            service, generation, warnings = result
            if not isinstance(service, EventService) or self._event_service is not service:
                return
            self._apply_loaded_project_events(
                service,
                generation
                if isinstance(generation, int) and not isinstance(generation, bool)
                else None,
                warnings if isinstance(warnings, tuple) else (),
                _task_id,
            )
            return
        if kind in {"undo", "redo", "recover_event"}:
            if isinstance(result, HistoryActionResult):
                service = self._event_service
                if service is None:
                    self.event_editor.set_busy(False)
                    return
                self._apply_history_result(service, result)
                return
        if kind == "load_history" and isinstance(result, tuple) and len(result) == 3:
            dialog = self._history_dialog
            if dialog is not None:
                entries, can_undo, can_redo = result
                dialog.set_entries(
                    entries,
                    can_undo=bool(can_undo),
                    can_redo=bool(can_redo),
                )
            return
        if kind == "load_config" and isinstance(result, tuple) and len(result) == 2:
            dialog = self._config_dialog
            project_path = self._active_project_path
            if dialog is None or project_path is None:
                return
            expected = editable_config_path(project_root_for(project_path))
            path, data = result
            if Path(path) != expected or not isinstance(data, dict):
                return
            dialog.set_config(path, data)
            return
        if kind == "save_config":
            dialog = self._config_dialog
            path_text = str(result) if result else ""
            if dialog is not None:
                dialog.on_save_succeeded(path_text or dialog.config_path or "")
                dialog.close()
            name = Path(path_text).name if path_text else "config.json"
            self.statusBar().showMessage(f"Saved project config to {name}.", 8000)
            self._load_project_formation()
            return
        if kind == "save_match_library":
            saved = str(result) if result else ""
            self.statusBar().showMessage(f"Match folder library saved: {saved}", 5000)
            return
        if kind == "backup_database":
            name = Path(str(result)).name if result else "backup"
            self.statusBar().showMessage(f"Backup saved to {name}.", 10000)
            return
        if kind in {"create_event", "update_event"}:
            event = result
            if isinstance(event, EventRecord):
                service = self._event_service
                if service is None:
                    self.event_editor.set_busy(False)
                    return
                self.event_editor.set_busy(False)
                self.event_table.set_events(service.events)
                self._refresh_formation_substitutions()
                self.event_table.clear_selection()
                self.event_table.scroll_to_top()
                self.event_editor.prepare_next_event_after_save(
                    event, context=self._current_video_context()
                )
                self.video_canvas.setFocus(Qt.FocusReason.OtherFocusReason)
                time_text = format_clock(event.match_time_ms or 0)
                message = f"Saved event #{event.id} ({event.event_type}, {time_text})."
                self.statusBar().showMessage(message, 6000)
                return
        if kind == "update_event_table":
            event = result
            if isinstance(event, EventRecord):
                service = self._event_service
                self._pending_table_update_event_id = None
                if service is None:
                    return
                self.event_table.set_events(service.events)
                self._refresh_formation_substitutions()
                if event.id is not None:
                    self.event_table.select_event_id(event.id)
                editor = self.event_editor
                if (
                    event.id is not None
                    and editor.mode == "edit"
                    and editor.current_record().id == event.id
                ):
                    try:
                        template = service.template_for_event(event)
                    except Exception as exc:
                        self.statusBar().showMessage(
                            f"Updated event #{event.id}; editor refresh failed: {exc}", 10000
                        )
                        return
                    editor.load_event(event, template)
                message = f"Updated event #{event.id}."
                self.statusBar().showMessage(message, 5000)
                return
        if kind == "delete_event":
            service = self._event_service
            if service is None:
                self.event_editor.set_busy(False)
                return
            self.event_editor.set_busy(False)
            self.event_table.set_events(service.events)
            self._refresh_formation_substitutions()
            self.event_editor.start_new_event(
                context=self._current_video_context(),
                event_type=self._default_new_event_type(),
            )
            self.event_table.clear_selection()
            self.statusBar().showMessage("Event deleted.", 5000)
            return
        if kind == "import_csv":
            imported = result
            if isinstance(imported, ImportResult):
                service = self._event_service
                if service is None:
                    return
                self.event_table.set_events(service.events)
                self._refresh_formation_substitutions()
                self.event_editor.start_new_event(
                    context=self._current_video_context(),
                    event_type=self._default_new_event_type(),
                )
                self.event_table.clear_selection()
                self.statusBar().showMessage(
                    f"Imported {imported.imported_count} event(s). Project now has "
                    f"{service.event_count()} event(s).",
                    10000,
                )
                return
        if kind == "import_shot_json" and isinstance(result, ShotImportResult):
            service = self._event_service
            if service is None:
                return
            self._last_shot_import_result = result
            self.event_table.set_events(service.events)
            self._refresh_formation_substitutions()
            self.event_editor.start_new_event(
                context=self._current_video_context(),
                event_type=self._default_new_event_type(),
            )
            self.event_table.clear_selection()
            message = (
                f"Shot JSON import: {result.updated_count} updated, "
                f"{result.unchanged_count} unchanged, {len(result.unmatched)} unmatched, "
                f"{len(result.ambiguous)} ambiguous (of {result.entry_count} entries)."
            )
            if result.unmatched or result.ambiguous:
                details = "; ".join(result.unmatched + result.ambiguous)
                message += f" {details}"
            self.statusBar().showMessage(message, 15000)
            return
        if kind == "save_events_csv":
            self._autosave_in_flight = False
            if isinstance(result, tuple) and len(result) == 2:
                count, path_text = result
                name = Path(str(path_text)).name
            else:
                count, name = result, "events.csv"
            self.statusBar().showMessage(f"Saved {count} event(s) to {name}.", 6000)
            return
        if kind == "autosave_csv":
            self._autosave_in_flight = False
            if isinstance(result, tuple) and len(result) == 2:
                count, path_text = result
                name = Path(str(path_text)).name
            else:
                count, name = result, "autosave.csv"
            stamp = datetime.now().strftime("%H:%M:%S")
            status_text = f"Last auto-save: {stamp} — {count} event(s) -> {name}"
            self._autosave_last_status = status_text
            if self._autosave_dialog is not None:
                self._autosave_dialog.set_last_status_text(status_text)
            self.statusBar().showMessage(f"Auto-saved {count} event(s) to {name}.", 6000)
            return
        if kind == "load_formation" and isinstance(result, FormationDisplay):
            if result.project_root != self._formation_project_root:
                return
            if (
                self._project_loading_active
                and self.video_canvas.loading_overlay.stage_status("formation")
                == LOADING_STAGE_ACTIVE
            ):
                self._loading_formation_root = None
                self._set_loading_stage("formation", LOADING_STAGE_DONE, "Loaded")
                self._maybe_finish_project_loading()
            self._formation_base_display = result
            self._formation_swaps_key = None
            self._formation_lineup_key = None
            self._refresh_formation_substitutions()
            labels = {
                team.team_id: team.title
                for team in result.teams
                if team.title and team.title != f"Team {team.team_id}"
            }
            self.event_editor.set_team_labels(labels or None)
            self.event_table.set_team_labels(labels or None)
            return
        if kind in {"export_csv", "export_json"}:
            if isinstance(result, tuple) and len(result) == 2:
                count, path_text = result
                name = Path(str(path_text)).name
            else:
                count, name = result, "export"
            self.statusBar().showMessage(f"Exported {count} event(s) to {name}.", 10000)
            return
        if kind == "export_shot_json":
            if isinstance(result, tuple) and len(result) == 2:
                count, path_text = result
                name = Path(str(path_text)).name
            else:
                count, name = result, "shot.json"
            self.statusBar().showMessage(f"Exported {count} shot(s) to {name}.", 10000)
            return
        if kind == "check_integrity" and isinstance(result, IntegrityReport):
            self._last_integrity_report = result
            self.statusBar().showMessage(f"Project check: {result.summary()}", 15000)
            if self.show_integrity_dialogs:
                if result.ok:
                    QMessageBox.information(self, "Project check", result.summary())
                else:
                    details = "\n".join(f"• {issue}" for issue in result.issues[:20])
                    if len(result.issues) > 20:
                        details += f"\n... and {len(result.issues) - 20} more"
                    QMessageBox.warning(
                        self,
                        "Project check",
                        f"{result.summary()}\n\n{details}",
                    )
            return
        if kind == "template_save" and isinstance(result, EventTemplate):
            dialog = self._template_dialog
            if dialog is not None:
                dialog.on_save_succeeded(result)
            self.event_editor.refresh_active_template()
            self.statusBar().showMessage(
                f"Saved template {result.label} ({result.event_type}) v{result.version}.",
                8000,
            )
            return
        if kind == "template_reload":
            dialog = self._template_dialog
            if dialog is not None:
                dialog.on_reload_succeeded()
            self.event_editor.refresh_active_template()
            self.statusBar().showMessage("Reloaded event templates from disk.", 6000)

    @Slot(int, str, str)
    def _on_event_task_failed(self, _task_id: int, kind: str, message: str) -> None:
        self._handle_event_task_failed(_task_id, kind, message)
        self._update_history_actions()

    def _handle_event_task_failed(self, _task_id: int, kind: str, message: str) -> None:
        if (
            kind == "open_project"
            and self._project_loading_active
            and _task_id == self._loading_open_task_id
        ):
            overlay = self.video_canvas.loading_overlay
            active_key = overlay.active_stage_key() or "database"
            self._set_loading_stage(active_key, LOADING_STAGE_FAILED, message)
            for stage in overlay.stages:
                if stage.status == LOADING_STAGE_PENDING:
                    self._set_loading_stage(stage.key, LOADING_STAGE_SKIPPED, "Cancelled")
            self._finish_project_loading()
        elif (
            kind == "load_project_events"
            and self._project_loading_active
            and _task_id == self._loading_events_task_id
        ):
            self._loading_events_task_id = None
            self._set_loading_stage("events", LOADING_STAGE_FAILED, message)
            self._maybe_finish_project_loading()
        if kind in {
            "create_event",
            "update_event",
            "delete_event",
            "undo",
            "redo",
            "recover_event",
        }:
            self.event_editor.set_busy(False)
        elif kind == "template_save":
            dialog = self._template_dialog
            if dialog is not None:
                dialog.on_save_failed(message)
        elif kind == "template_reload":
            dialog = self._template_dialog
            if dialog is not None:
                dialog.on_reload_failed(message)
        elif kind == "load_history":
            dialog = self._history_dialog
            if dialog is not None:
                dialog.show_error(message)
        elif kind in {"load_config", "save_config"}:
            dialog = self._config_dialog
            if dialog is not None:
                dialog.on_save_failed(message)
        elif kind == "update_event_table":
            event_id = self._pending_table_update_event_id
            self._pending_table_update_event_id = None
            service = self._event_service
            if service is not None:
                self._restore_event_table(service, event_id)
        elif kind == "save_events_csv":
            self._autosave_in_flight = False
        elif kind == "autosave_csv":
            self._autosave_in_flight = False
            status_text = f"Last auto-save failed: {message}"
            self._autosave_last_status = status_text
            if self._autosave_dialog is not None:
                self._autosave_dialog.set_last_status_text(status_text)
        elif kind == "load_formation":
            if self._formation_project_root is not None:
                self.formation_panel.set_error(message)
            if (
                self._project_loading_active
                and self.video_canvas.loading_overlay.stage_status("formation")
                == LOADING_STAGE_ACTIVE
            ):
                self._loading_formation_root = None
                self._set_loading_stage("formation", LOADING_STAGE_FAILED, message)
                self._maybe_finish_project_loading()
        prefixes = {
            "open_project": "Project open failed",
            "load_project_events": "Loading events failed",
            "create_event": "Save failed",
            "update_event": "Save failed",
            "update_event_table": "Update failed",
            "delete_event": "Delete failed",
            "import_csv": "Import failed",
            "export_csv": "Export failed",
            "export_json": "Export failed",
            "import_shot_json": "Import failed",
            "export_shot_json": "Export failed",
            "check_integrity": "Project check failed",
            "template_save": "Template save failed",
            "template_reload": "Template reload failed",
            "undo": "Undo failed",
            "redo": "Redo failed",
            "recover_event": "Restore failed",
            "backup_database": "Backup failed",
            "save_state": "Workspace state save failed",
            "save_status_history": "Status history save failed",
            "load_history": "History load failed",
            "save_events_csv": "Save failed",
            "autosave_csv": "Auto-save failed",
            "load_config": "Config load failed",
            "save_config": "Config save failed",
            "save_match_library": "Match folder library save failed",
            "load_formation": "Formation load failed",
        }
        prefix = prefixes.get(kind, "Operation failed")
        self.statusBar().showMessage(f"{prefix}: {message}", 15000)

    def set_half(self, half: int) -> None:
        if half not in (1, 2):
            return
        self._reset_navigation_state()
        current_half = self._timeline.half
        if half == current_half:
            self.controller.set_timeline(self._timeline)
            self._sync_timeline_controls()
            self._refresh_time_labels()
            self._refresh_timeline_processed_ranges()
            self._schedule_workspace_save()
            return
        self._pending_live_detection_path = None
        self._record_current_half_state()
        target_state = self._half_states.get(half, {})
        timeline = HalfTimeline.default_for_half(half)
        target_anchor = self._signed_int(target_state.get("anchor_ms"))
        if target_anchor is not None:
            timeline = timeline.with_anchor_ms(target_anchor)
        self._timeline = timeline
        self.controller.set_timeline(self._timeline)
        self._sync_timeline_controls()
        structured = self._structured_project_root() is not None
        target_video = self._project_half_videos.get(half) if structured else None
        if structured and target_video is None and self.mac_mode:
            saved_video = target_state.get("video_path")
            if isinstance(saved_video, str) and saved_video:
                candidate = Path(saved_video)
                if candidate.is_file():
                    target_video = candidate
                else:
                    self.statusBar().showMessage(
                        f"Half {half}: Video file not found: {saved_video}", 15000
                    )
            else:
                self.statusBar().showMessage(
                    f"Half {half}: Video file not found in project folder", 15000
                )
        current_video = Path(self._metadata.path).resolve() if self._metadata is not None else None
        switch_video = target_video is not None and target_video.resolve() != current_video
        target_frame = self._nonnegative_int(target_state.get("frame_index"))
        target_elapsed = self._nonnegative_int(target_state.get("elapsed_ms"))
        if switch_video:
            self._workspace_video_path = str(target_video)
            self._workspace_frame_index = target_frame
            self._workspace_elapsed_ms = target_elapsed
            self._refresh_time_labels()
            self.open_video_path(str(target_video), restore_frame=target_frame)
            self._load_target_half_detection(half, target_state)
        else:
            if target_frame is not None:
                self._workspace_frame_index = target_frame
                self._workspace_elapsed_ms = target_elapsed
                if self._metadata is not None:
                    current_index = (
                        self._current_presentation.frame.index
                        if self._current_presentation is not None
                        else None
                    )
                    if current_index != target_frame:
                        self.controller.seek_to_frame(target_frame)
            if structured:
                self._load_target_half_detection(half, target_state)
            self._refresh_time_labels()
        self._refresh_timeline_processed_ranges()
        self._schedule_workspace_save()

    def _set_half_timeline(self, half: int, anchor_ms: int | None = None) -> None:
        if half not in (1, 2):
            return
        timeline = HalfTimeline.default_for_half(half)
        parsed_anchor = self._signed_int(anchor_ms)
        if parsed_anchor is not None:
            timeline = timeline.with_anchor_ms(parsed_anchor)
        self._timeline = timeline
        self.controller.set_timeline(self._timeline)
        self._sync_timeline_controls()
        self._refresh_time_labels()

    def _target_half_detection_path(self, half: int, target_state: dict[str, object]) -> str | None:
        saved = target_state.get("detection_path")
        if isinstance(saved, str) and saved:
            if Path(saved).is_file():
                return saved
            discovered = self._project_root_detection_path(half)
            if discovered is not None:
                return str(discovered)
            if self.mac_mode:
                self.statusBar().showMessage(
                    f"Half {half}: Detection file not found: {saved}", 15000
                )
            return None
        discovered = self._project_root_detection_path(half)
        if discovered is None and self.mac_mode:
            self.statusBar().showMessage(
                f"Half {half}: Detection file not found in project folder", 15000
            )
        return str(discovered) if discovered is not None else None

    def _clear_detection_state(self) -> None:
        self._pending_live_detection_path = None
        self.detection_controller.cancel_pending()
        self._detection_dataset = None
        self._detection_index = None
        self._detection_warnings = ()
        self._last_no_detection_frame = None
        self.detection_overlay.clear()
        self._refresh_detection_info()

    def _load_target_half_detection(self, half: int, target_state: dict[str, object]) -> None:
        target_path = self._target_half_detection_path(half, target_state)
        if target_path is None:
            self._workspace_detection_path = None
            self._clear_detection_state()
            return
        current_source = (
            str(self._detection_dataset.source_path)
            if self._detection_dataset is not None
            else None
        )
        same = (
            current_source is not None
            and Path(current_source).resolve() == Path(target_path).resolve()
            and self._workspace_detection_path == target_path
        )
        self._workspace_detection_path = target_path
        if not same:
            self.load_detection_path(target_path)

    def set_anchor_ms(self, anchor_ms: int) -> None:
        self._timeline = self._timeline.with_anchor_ms(anchor_ms)
        self.controller.set_timeline(self._timeline)
        self._sync_timeline_controls()
        self._refresh_time_labels()
        self._schedule_workspace_save()

    @Slot(object)
    def _on_video_opened(self, metadata: object) -> None:
        if not isinstance(metadata, VideoMetadata):
            return
        self._metadata = metadata
        self._reset_navigation_state()
        if self._pending_open_video_path == Path(metadata.path).resolve():
            self._pending_open_video_path = None
        self._current_presentation = None
        self._playing = False
        self._last_no_detection_frame = None
        self._workspace_video_path = str(metadata.path)
        if self._pending_restore_frame is not None:
            QTimer.singleShot(0, self._apply_pending_restore_seek)
        self.event_editor.set_video_context(None)
        QTimer.singleShot(0, self._fit_video_column_to_canvas)
        self._update_play_button()
        self.video_canvas.clear()
        self.video_canvas.set_placeholder("Loading first frame...")
        if (
            self._project_loading_active
            and self._loading_expected_video_path is not None
            and Path(metadata.path).resolve() == self._loading_expected_video_path
            and self.video_canvas.loading_overlay.stage_status("video") == LOADING_STAGE_ACTIVE
        ):
            self._set_loading_stage("video", LOADING_STAGE_ACTIVE, "Loading first frame...")
        self.detection_overlay.clear()
        if self._detection_dataset is not None:
            self._bind_detection_index()
        self._refresh_detection_info()

        duration_ms = int(round(metadata.duration * 1000))
        self.timeline_widget.set_duration_ms(duration_ms)
        self.timeline_widget.set_value_ms(0)
        self._refresh_timeline_processed_ranges()
        self.frame_label.setText("Frame -")
        self.match_time_label.setText(format_clock(self._timeline.anchor_ms))
        self.half_label.setText(f"Half {self._timeline.half}")

        name = Path(metadata.path).name
        self._update_window_title()
        fps_text = f"{float(metadata.frame_rate):.3f}" if metadata.frame_rate else "?"
        count_text = str(metadata.frame_count) if metadata.frame_count is not None else "?"
        message = (
            f"{name} | {metadata.width}x{metadata.height} | {fps_text} fps | "
            f"{count_text} frames | {format_clock(duration_ms)}"
        )
        if self._workspace_warnings:
            message += " | Recovery notice: " + "; ".join(self._workspace_warnings)
        self.statusBar().showMessage(message, 0)
        self._schedule_workspace_save()

    def _apply_pending_restore_seek(self) -> None:
        target = self._pending_restore_frame
        self._pending_restore_frame = None
        if target is None or self._metadata is None:
            return
        self.controller.seek_to_frame(target)

    @Slot(object)
    def _on_frame_displayed(self, presentation: object) -> None:
        if not isinstance(presentation, FramePresentation):
            return
        self._current_presentation = presentation
        self._workspace_frame_index = presentation.frame.index
        self._workspace_elapsed_ms = presentation.elapsed_ms
        self.video_canvas.set_frame(presentation.frame)
        if (
            self._project_loading_active
            and self._metadata is not None
            and self._loading_expected_video_path is not None
            and Path(self._metadata.path).resolve() == self._loading_expected_video_path
            and self.video_canvas.loading_overlay.stage_status("video") == LOADING_STAGE_ACTIVE
        ):
            self._loading_expected_video_path = None
            self._set_loading_stage("video", LOADING_STAGE_DONE, "Loaded")
            self._maybe_finish_project_loading()
        self.timeline_widget.set_value_ms(presentation.elapsed_ms)
        self.frame_label.setText(f"Frame {presentation.frame.index}")
        self._refresh_time_labels()
        self._update_detection_for_frame(presentation)
        if not self._playing:
            self._schedule_workspace_save()

    @Slot(bool)
    def _on_playback_state_changed(self, playing: bool) -> None:
        self._playing = bool(playing)
        self._update_play_button()
        if self._playing:
            self._reset_navigation_state()
        if not self._playing:
            self._schedule_workspace_save()
            self._apply_pending_live_detection()

    @Slot(float)
    def _on_speed_changed(self, speed: float) -> None:
        if self._syncing_speed:
            return
        target = f"{speed:g}x"
        if self.speed_combo.findText(target) >= 0 and self.speed_combo.currentText() != target:
            self._syncing_speed = True
            try:
                self.speed_combo.setCurrentText(target)
            finally:
                self._syncing_speed = False

    @Slot(str)
    def _on_error(self, message: str) -> None:
        self._reset_navigation_state()
        self._playing = False
        self._pending_open_video_path = None
        if (
            self._project_loading_active
            and self.video_canvas.loading_overlay.stage_status("video") == LOADING_STAGE_ACTIVE
        ):
            self._loading_expected_video_path = None
            self._set_loading_stage("video", LOADING_STAGE_FAILED, message)
            self._maybe_finish_project_loading()
        self._update_play_button()
        self.statusBar().showMessage(f"Error: {message}", 8000)

    def _open_video_dialog(self) -> None:
        start_dir = str(Path(self._metadata.path).parent) if self._metadata else ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open match video",
            start_dir,
            "Video files (*.mp4 *.mov *.mkv *.avi *.m4v);;All files (*)",
        )
        if path:
            self.open_video_path(path)

    def _open_detection_dialog(self) -> None:
        if self._detection_dataset is not None:
            start_dir = str(Path(self._detection_dataset.source_path).parent)
        elif self._metadata is not None:
            start_dir = str(Path(self._metadata.path).parent)
        else:
            start_dir = ""
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Load detections JSON",
            start_dir,
            "Detection JSON (*raw_coordinates.json *.json);;All files (*)",
        )
        if path:
            self.load_detection_path(path)

    def _reset_navigation_state(self) -> None:
        self._navigation_request_id = None
        self._pending_navigation = None
        self._jump_target_ms = None
        self._jump_last_dispatched_ms = None
        self._step_target_index = None
        self._step_worker_index = None

    def _current_frame_index(self) -> int:
        if self._current_presentation is not None:
            return self._current_presentation.frame.index
        return 0

    def _max_jump_elapsed_ms(self) -> int:
        duration_ms = self.timeline_widget.duration_ms
        metadata = self._metadata
        if metadata is None:
            return max(0, duration_ms)
        fps = metadata.frame_rate
        last_ms: int | None = None
        if fps is not None and fps > 0:
            if metadata.frame_count is not None and metadata.frame_count > 0:
                last_ms = int((metadata.frame_count - 1) * 1000.0 / float(fps))
            elif metadata.duration > 0:
                last_ms = int(metadata.duration * 1000.0 - 1000.0 / float(fps))
        if last_ms is None:
            return max(0, duration_ms)
        last_ms = max(0, last_ms)
        if duration_ms > 0:
            return min(duration_ms, last_ms)
        return last_ms

    def _toggle_playback(self) -> None:
        if self._metadata is None:
            return
        self._reset_navigation_state()
        if self._playing:
            self.controller.pause()
        else:
            self.controller.play()

    def _sync_editor_to_video_context(self) -> bool:
        if self._metadata is None or self._current_presentation is None:
            return False
        self.event_editor.set_video_context(self._current_video_context())
        return self.event_editor.sync_to_video_context(highlight=True)

    def _step_frames(self, delta: int) -> None:
        if self._metadata is None:
            return
        current_index = self._current_frame_index()
        active = self._navigation_request_id is not None or self._pending_navigation is not None
        base = (
            self._step_target_index
            if active and self._step_target_index is not None
            else current_index
        )
        target = max(0, base + int(delta))
        frame_count = self._metadata.frame_count
        if frame_count is not None:
            target = min(target, frame_count - 1)
        if not active:
            self._step_worker_index = current_index
        self._step_target_index = target
        self._jump_target_ms = None
        self._jump_last_dispatched_ms = None
        if self._navigation_request_id is not None:
            self._pending_navigation = ("step", target)
            return
        self._pending_navigation = None
        if target == current_index:
            return
        self._dispatch_step(target)

    def _dispatch_step(self, target_index: int) -> None:
        self._pending_navigation = None
        base = self._step_worker_index
        if base is None:
            base = self._current_frame_index()
        delta = target_index - base
        if delta == 0:
            return
        request_id = self.controller.step_frames(delta)
        if request_id is None:
            self._navigation_request_id = None
            return
        self._step_worker_index = target_index
        self._navigation_request_id = request_id

    def _jump_seconds(self, seconds: float) -> None:
        if self._metadata is None:
            return
        current_ms = (
            self._current_presentation.elapsed_ms if self._current_presentation is not None else 0
        )
        active = self._navigation_request_id is not None or self._pending_navigation is not None
        base_ms = (
            self._jump_target_ms if active and self._jump_target_ms is not None else current_ms
        )
        max_ms = self._max_jump_elapsed_ms()
        requested_ms = base_ms + int(round(seconds * 1000))
        target_ms = max(0, min(max_ms, requested_ms))
        self._jump_target_ms = target_ms
        self._jump_last_dispatched_ms = self._jump_last_dispatched_ms if active else None
        self._step_target_index = None
        self._step_worker_index = None
        if self._navigation_request_id is not None:
            self._pending_navigation = ("jump", target_ms)
            return
        self._pending_navigation = None
        if target_ms == current_ms:
            return
        if seconds > 0 and target_ms <= current_ms:
            return
        if seconds < 0 and target_ms >= current_ms:
            return
        self._dispatch_jump(target_ms)

    def _dispatch_jump(self, target_ms: int) -> None:
        self._pending_navigation = None
        if target_ms == self._jump_last_dispatched_ms:
            return
        request_id = self.controller.seek_to_timestamp(target_ms / 1000.0)
        if request_id is None:
            self._navigation_request_id = None
            return
        self._jump_last_dispatched_ms = target_ms
        self._navigation_request_id = request_id

    @Slot(int)
    def _on_navigation_finished(self, request_id: int) -> None:
        if request_id != self._navigation_request_id:
            return
        self._navigation_request_id = None
        pending = self._pending_navigation
        self._pending_navigation = None
        if pending is None or self._metadata is None:
            return
        kind, value = pending
        if kind == "jump":
            self._dispatch_jump(value)
        elif kind == "step":
            self._dispatch_step(value)

    def _on_timeline_seek(self, elapsed_ms: int) -> None:
        if self._metadata is None:
            return
        self._reset_navigation_state()
        request_id = self.controller.seek_to_timestamp(elapsed_ms / 1000.0)
        if request_id is not None:
            self._navigation_request_id = request_id

    def _navigate_from_frame_input(self) -> None:
        if self._metadata is None:
            self.statusBar().showMessage("Open a video before navigating.", 4000)
            return
        text = self.frame_nav_edit.text().strip()
        try:
            frame_index = int(text)
        except ValueError:
            self.statusBar().showMessage(
                f"Invalid frame number: {text!r}; expected a non-negative integer", 5000
            )
            self.frame_nav_edit.selectAll()
            return
        if frame_index < 0:
            self.statusBar().showMessage(
                f"Invalid frame number: {text!r}; expected a non-negative integer", 5000
            )
            self.frame_nav_edit.selectAll()
            return
        target = frame_index
        frame_count = self._metadata.frame_count
        if frame_count is not None and frame_count > 0:
            target = min(target, frame_count - 1)
        self.frame_nav_edit.setText(str(target))
        self.frame_nav_edit.deselect()
        self.video_canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        self._reset_navigation_state()
        if target == self._current_frame_index():
            return
        request_id = self.controller.seek_to_frame(target)
        if request_id is not None:
            self._navigation_request_id = request_id

    def _navigate_from_match_time_input(self) -> None:
        if self._metadata is None:
            self.statusBar().showMessage("Open a video before navigating.", 4000)
            return
        text = self.match_time_nav_edit.text().strip()
        try:
            match_ms = parse_clock(text)
        except ValueError as exc:
            self.statusBar().showMessage(str(exc), 5000)
            self.match_time_nav_edit.selectAll()
            return
        elapsed_ms = self._timeline.elapsed_ms_from_match_ms(match_ms)
        target_ms = max(0, min(self._max_jump_elapsed_ms(), elapsed_ms))
        self.match_time_nav_edit.setText(
            format_clock(self._timeline.match_ms_from_elapsed_ms(target_ms))
        )
        self.match_time_nav_edit.deselect()
        self.video_canvas.setFocus(Qt.FocusReason.OtherFocusReason)
        self._reset_navigation_state()
        current_ms = (
            self._current_presentation.elapsed_ms if self._current_presentation is not None else 0
        )
        if target_ms == current_ms:
            return
        request_id = self.controller.seek_to_timestamp(target_ms / 1000.0)
        if request_id is not None:
            self._navigation_request_id = request_id

    def _on_half_combo_changed(self, index: int) -> None:
        half = index + 1
        if half == self._timeline.half:
            return
        self.set_half(half)
        self.statusBar().showMessage(
            f"Half {half}: match clock anchor reset to {format_clock(self._timeline.anchor_ms)}.",
            4000,
        )

    def _apply_anchor_entry(self) -> None:
        text = self.anchor_edit.text()
        try:
            anchor_ms = parse_clock(text)
        except ValueError as exc:
            self.statusBar().showMessage(str(exc), 5000)
            self.anchor_edit.setText(format_clock(self._timeline.anchor_ms))
            return
        self.set_anchor_ms(anchor_ms)
        self.statusBar().showMessage(
            f"Match clock at video 00:00 set to {format_clock(anchor_ms)}.", 4000
        )

    def _on_speed_combo_changed(self, text: str) -> None:
        if self._syncing_speed:
            return
        try:
            factor = float(text.rstrip("x"))
        except ValueError:
            return
        self.controller.set_speed(factor)

    def _sync_timeline_controls(self) -> None:
        self.half_combo.blockSignals(True)
        try:
            self.half_combo.setCurrentIndex(self._timeline.half - 1)
        finally:
            self.half_combo.blockSignals(False)
        self.anchor_edit.setText(format_clock(self._timeline.anchor_ms))
        self.timeline_widget.set_anchor_ms(self._timeline.anchor_ms)
        self.half_label.setText(f"Half {self._timeline.half}")

    def _refresh_timeline_processed_ranges(self) -> None:
        if self.mac_mode:
            self.timeline_widget.set_processed_ranges(())
            return
        root = self._structured_project_root()
        if root is None:
            self.timeline_widget.set_processed_ranges(())
            return
        metadata = self._metadata
        duration_ms = int(round(metadata.duration * 1000)) if metadata is not None else 0
        video_path = metadata.path if metadata is not None else None
        ranges = processed_ranges_ms(
            root,
            self._timeline.half,
            duration_ms=duration_ms,
            video_path=video_path,
        )
        self.timeline_widget.set_processed_ranges(ranges)

    def _refresh_time_labels(self) -> None:
        self.half_label.setText(f"Half {self._timeline.half}")
        if self._current_presentation is not None:
            match_ms = self._timeline.match_ms_from_elapsed_ms(
                self._current_presentation.elapsed_ms
            )
            self.match_time_label.setText(format_clock(match_ms))
            if hasattr(self, "detection_overlay"):
                self.detection_overlay.set_time_context(self._timeline.half, match_ms)
        else:
            self.match_time_label.setText(format_clock(self._timeline.anchor_ms))
        if hasattr(self, "event_editor"):
            self.event_editor.set_video_context(self._current_video_context())
        if hasattr(self, "formation_panel"):
            self.formation_panel.set_half(self._timeline.half)
            self._refresh_formation_substitutions()

    def _on_formation_player_clicked(self, team_id: str, player_id: str) -> None:
        if hasattr(self, "event_editor"):
            self.event_editor.fill_player_number(player_id, team_id=team_id)

    def _refresh_formation_substitutions(self) -> None:
        display = self._formation_base_display
        if display is None or self._formation_project_root != display.project_root:
            return
        service = self._event_service
        events = service.events if service is not None else ()
        lineups = formation_lineups_with_substitutions(display, events)
        lineup_key = tuple(
            (team_id, tuple(sorted(players))) for team_id, players in sorted(lineups.items())
        )
        if lineup_key != self._formation_lineup_key:
            self._formation_lineup_key = lineup_key
            self.event_editor.set_team_lineups(lineups or None)
        if self._current_presentation is not None:
            match_ms = self._timeline.match_ms_from_elapsed_ms(
                self._current_presentation.elapsed_ms
            )
        else:
            match_ms = self._timeline.anchor_ms
        swaps = substitution_swaps(events, self._timeline.half, match_ms)
        key = tuple((team_id, tuple(swaps[team_id])) for team_id in sorted(swaps))
        if key == self._formation_swaps_key:
            return
        self._formation_swaps_key = key
        self.formation_panel.set_display(
            display_with_substitutions(display, events, self._timeline.half, match_ms)
        )

    def _current_video_context(self) -> VideoFrameContext | None:
        if self._current_presentation is None or self._metadata is None:
            return None
        presentation = self._current_presentation
        match_ms = self._timeline.match_ms_from_elapsed_ms(presentation.elapsed_ms)
        return VideoFrameContext(
            half=self._timeline.half,
            match_time_ms=match_ms,
            elapsed_ms=presentation.elapsed_ms,
            frame_index=presentation.frame.index,
            pts=presentation.frame.pts,
            time_base=str(self._metadata.time_base),
        )

    def _update_play_button(self) -> None:
        self.play_button.setText("Pause" if self._playing else "Play")

    def _bind_detection_index(self) -> None:
        if self._detection_dataset is None:
            self._detection_index = None
            self._detection_warnings = ()
            return
        native_fps: float | None = None
        frame_count: int | None = None
        if self._metadata is not None:
            if self._metadata.frame_rate is not None:
                native_fps = float(self._metadata.frame_rate)
            frame_count = self._metadata.frame_count
        self._detection_index = DetectionIndex(
            self._detection_dataset,
            native_fps=native_fps,
            frame_count=frame_count,
        )
        self._detection_warnings = tuple(self._detection_dataset.warnings) + tuple(
            self._detection_index.warnings
        )

    def _update_detection_for_frame(self, presentation: FramePresentation) -> None:
        match_ms = self._timeline.match_ms_from_elapsed_ms(presentation.elapsed_ms)
        self.detection_overlay.set_time_context(presentation.half, match_ms)
        frame_index = presentation.frame.index
        if self._detection_index is None:
            self.detection_overlay.set_frame(frame_index, None)
        else:
            frame_detections = self._detection_index.frame(frame_index)
            self.detection_overlay.set_frame(frame_index, frame_detections)
            if frame_detections is None or not frame_detections.detections:
                if not self._playing and self._last_no_detection_frame != frame_index:
                    self._last_no_detection_frame = frame_index
                    self.statusBar().showMessage(
                        f"No detections on frame {frame_index}; manual annotation remains "
                        "available.",
                        2500,
                    )
            else:
                self._last_no_detection_frame = None
        self._refresh_detection_info()

    def _refresh_detection_info(self) -> None:
        if self._detection_dataset is None or self._detection_index is None:
            self.detection_info_label.setText(
                "Detections: not loaded — manual annotation available."
            )
            self.detection_info_label.setToolTip("")
            return
        dataset = self._detection_dataset
        index = self._detection_index
        name = Path(dataset.source_path).name
        stats = dataset.stats
        current_index = (
            self._current_presentation.frame.index
            if self._current_presentation is not None
            else None
        )
        if current_index is None:
            text = (
                f"Detections: {name} | {index.mapped_frame_count} mapped frames | "
                f"{stats.detection_count} detections"
            )
        else:
            selected = self.detection_overlay.selected_detection
            if selected is not None and self.detection_overlay.frame_index == current_index:
                confidence = (
                    f"{selected.confidence:.2f}" if selected.confidence is not None else "n/a"
                )
                text = (
                    f"Selected {format_detection_name(selected)} (id {selected.detection_id}) | "
                    f"bbox {format_bbox(selected.bbox)} | "
                    f"pitch {format_pitch_coordinates(selected.pitch_coordinates)} | "
                    f"conf {confidence}"
                )
            else:
                frame_detections = index.frame(current_index)
                if frame_detections is None or not frame_detections.detections:
                    text = (
                        f"Frame {current_index}: no detections — manual annotation remains "
                        "available."
                    )
                else:
                    text = (
                        f"Frame {current_index}: {len(frame_detections.detections)} detections | "
                        "click a box to select, drag it to a coordinate field"
                    )
        if not dataset.pitch_stabilized:
            text += " | stabilizing pitch coordinates..."
        if self._detection_warnings:
            text += f" | {len(self._detection_warnings)} warning(s)"
        self.detection_info_label.setText(text)
        self.detection_info_label.setToolTip("\n".join(self._detection_warnings))

    def _apply_detection_dataset(self, dataset: DetectionDataset) -> None:
        self._detection_dataset = dataset
        self._bind_detection_index()
        if self._current_presentation is not None:
            self._update_detection_for_frame(self._current_presentation)
        else:
            self._refresh_detection_info()

    @Slot(object)
    def _on_detection_partial_loaded(self, dataset: object) -> None:
        if not isinstance(dataset, DetectionDataset) or dataset.pitch_stabilized:
            return
        if (
            self._project_loading_active
            and self._loading_expected_detection_path is not None
            and Path(dataset.source_path).resolve() == self._loading_expected_detection_path
            and self.video_canvas.loading_overlay.stage_status("annotation") == LOADING_STAGE_ACTIVE
        ):
            self._loading_expected_detection_path = None
            self._set_loading_stage("annotation", LOADING_STAGE_DONE, "Loaded — stabilizing pitch")
            self._maybe_finish_project_loading()
        existing = self._detection_dataset
        name = Path(dataset.source_path).name
        if (
            existing is not None
            and existing.pitch_stabilized
            and Path(existing.source_path).resolve() == Path(dataset.source_path).resolve()
        ):
            self.statusBar().showMessage(
                f"Updating detections: {name} — keeping stabilized pitch coordinates...",
                12000,
            )
            return
        self._apply_detection_dataset(dataset)
        stats = dataset.stats
        parts = [
            f"Showing detections: {name}",
            f"{stats.frame_count} frames",
            f"{stats.detection_count} detections",
        ]
        if self._detection_warnings:
            parts.append(f"{len(self._detection_warnings)} warning(s)")
        message = " | ".join(parts) + " — stabilizing pitch coordinates..."
        self.statusBar().showMessage(message, 12000)

    @Slot(object)
    def _on_detection_loaded(self, dataset: object) -> None:
        if not isinstance(dataset, DetectionDataset):
            return
        if (
            self._project_loading_active
            and self._loading_expected_detection_path is not None
            and Path(dataset.source_path).resolve() == self._loading_expected_detection_path
            and self.video_canvas.loading_overlay.stage_status("annotation") == LOADING_STAGE_ACTIVE
        ):
            self._loading_expected_detection_path = None
            self._set_loading_stage("annotation", LOADING_STAGE_DONE, "Loaded")
            self._maybe_finish_project_loading()
        self._apply_detection_dataset(dataset)
        name = Path(dataset.source_path).name
        stats = dataset.stats
        parts = [
            f"Loaded detections: {name}",
            f"{stats.frame_count} frames",
            f"{stats.detection_count} detections",
        ]
        if self._detection_warnings:
            parts.append(f"{len(self._detection_warnings)} warning(s)")
        message = " | ".join(parts)
        if self._detection_warnings:
            message += f" — {self._detection_warnings[0]}"
        self.statusBar().showMessage(message, 12000)
        self._schedule_workspace_save()
        self._apply_pending_live_detection()

    @Slot(str)
    def _on_detection_failed(self, message: str) -> None:
        if (
            self._project_loading_active
            and self.video_canvas.loading_overlay.stage_status("annotation") == LOADING_STAGE_ACTIVE
        ):
            self._loading_expected_detection_path = None
            self._set_loading_stage("annotation", LOADING_STAGE_FAILED, message)
            self._maybe_finish_project_loading()
        self._refresh_detection_info()
        self.statusBar().showMessage(f"Detection load failed: {message}", 12000)
        self._apply_pending_live_detection()

    @Slot(object)
    def _on_detection_selection_changed(self, record: object) -> None:
        self._refresh_detection_info()
        if not isinstance(record, DetectionRecord):
            return
        if (
            self._event_service is None
            or self._config_error is not None
            or not self.event_editor.is_project_enabled()
            or self.event_editor.is_busy()
        ):
            return
        _filled, message = self.event_editor.fill_coordinates_from_detection(
            record.pitch_coordinates,
            format_detection_name(record),
        )
        if message:
            self.statusBar().showMessage(message, 7000)

    @Slot(str)
    def _on_detection_status_message(self, message: str) -> None:
        self.statusBar().showMessage(message, 5000)

    def _on_show_detections_toggled(self, checked: bool) -> None:
        self.detection_overlay.set_overlay_visible(checked)

    @Slot(bool)
    def _on_show_pitch_lines_toggled(self, checked: bool) -> None:
        self.detection_overlay.set_show_pitch_lines(checked)
        if checked and self._detection_dataset is None:
            self.statusBar().showMessage(
                "Pitch lines require loaded detections with valid keypoints "
                "(raw_coordinates.json).",
                5000,
            )

    @Slot(bool)
    def _on_show_keypoints_toggled(self, checked: bool) -> None:
        self.detection_overlay.set_show_keypoints(checked)
        if checked and self._detection_dataset is None:
            self.statusBar().showMessage(
                "Keypoints require loaded detections (raw_coordinates.json).",
                5000,
            )

    @Slot(bool)
    def _on_editor_visibility_toggled(self, visible: bool) -> None:
        if not visible and self.right_panel.isVisible():
            sizes = self.main_splitter.sizes()
            if len(sizes) == 2 and all(size > 0 for size in sizes):
                self._last_splitter_sizes = list(sizes)
                total = sizes[0] + sizes[1]
                if total > 0:
                    self._splitter_ratio = sizes[1] / total
        self.right_panel.setVisible(visible)
        if visible and self._last_splitter_sizes:
            self.main_splitter.setSizes(list(self._last_splitter_sizes))
            total = sum(self._last_splitter_sizes)
            if total > 0:
                self._splitter_ratio = self._last_splitter_sizes[1] / total
            self._schedule_responsive_layout()
        self._schedule_workspace_save()

    @Slot(int, int)
    def _on_splitter_moved(self, _pos: int, _index: int) -> None:
        if self.event_editor.isVisible():
            sizes = self.main_splitter.sizes()
            if len(sizes) == 2 and all(size > 0 for size in sizes):
                self._last_splitter_sizes = list(sizes)
                total = sizes[0] + sizes[1]
                if total > 0:
                    self._splitter_ratio = sizes[1] / total
        self._schedule_workspace_save()

    def _refresh_editor_min_width(self) -> int:
        content_width = max(
            scaled_px(MIN_RIGHT_PANEL_WIDTH, self),
            self.event_editor.minimum_content_width(),
        )
        self._editor_min_width = content_width
        self.event_editor.setMinimumWidth(content_width)
        return content_width

    def _minimum_right_panel_width(self) -> int:
        if self._editor_min_width <= 0:
            self._refresh_editor_min_width()
        return max(
            scaled_px(MIN_RIGHT_PANEL_WIDTH, self),
            self._editor_min_width,
            self.formation_panel.minimumSizeHint().width(),
            self.formation_panel.preferred_aspect_width(),
        )

    def _event_table_max_height(self) -> int:
        minimum = self.event_table.minimum_panel_height()
        layout = self.video_column.layout()
        if layout is None:
            return minimum
        spacing = max(0, layout.spacing())
        controls_height = max(
            self.hide_events_button.height(),
            self.sort_by_frame_button.height(),
            self.reset_event_table_button.height(),
        )
        if controls_height <= 0:
            controls_height = max(
                self.hide_events_button.sizeHint().height(),
                self.sort_by_frame_button.sizeHint().height(),
                self.reset_event_table_button.sizeHint().height(),
            )
        reserved = (
            self.video_canvas.minimumHeight()
            + self.event_table_resize_handle.height()
            + controls_height
            + spacing * 3
        )
        return max(minimum, self.video_column.height() - reserved)

    @Slot()
    def _on_event_table_drag_started(self) -> None:
        self._event_table_drag_start_height = self.event_table.height()
        self._event_table_drag_max_height = self._event_table_max_height()

    @Slot(int)
    def _on_event_table_drag_moved(self, delta_y: int) -> None:
        if self._event_table_drag_start_height is None:
            return
        minimum = self.event_table.minimum_panel_height()
        maximum = max(minimum, self._event_table_drag_max_height)
        target = self._event_table_drag_start_height - delta_y
        target = max(minimum, min(maximum, target))
        self._event_table_custom_height = target
        self.event_table.set_panel_height(target)

    @Slot()
    def _on_event_table_drag_finished(self) -> None:
        self._event_table_drag_start_height = None
        if self._event_table_custom_height is None:
            return
        maximum = self._event_table_max_height()
        minimum = self.event_table.minimum_panel_height()
        target = max(minimum, min(maximum, self._event_table_custom_height))
        self._event_table_custom_height = target
        self.event_table.set_panel_height(target)

    @Slot()
    def _on_reset_event_table_size(self) -> None:
        self._event_table_custom_height = None
        self._event_table_drag_start_height = None
        reference = self.main_splitter.height() or self.height()
        self.event_table.set_relative_height(reference, ratio=EVENT_TABLE_HEIGHT_RATIO)
        self.statusBar().showMessage("Event list size reset.", 3000)

    def _update_adaptive_sizes(self) -> None:
        window_height = max(self.height(), 1)
        editor_max = min(
            EVENT_EDITOR_MAX_HEIGHT,
            max(
                scaled_px(EVENT_EDITOR_MIN_MAX_HEIGHT, self, minimum=240),
                int(round(window_height * EVENT_EDITOR_HEIGHT_RATIO)),
            ),
        )
        if self.event_editor.maximumHeight() != editor_max:
            self.event_editor.setMaximumHeight(editor_max)
        splitter_height = self.main_splitter.height()
        if splitter_height > 0:
            if self._event_table_custom_height is None:
                self.event_table.set_relative_height(
                    splitter_height, ratio=EVENT_TABLE_HEIGHT_RATIO
                )
            else:
                minimum = self.event_table.minimum_panel_height()
                maximum = max(minimum, self._event_table_max_height())
                target = max(minimum, min(maximum, self._event_table_custom_height))
                self.event_table.set_panel_height(target)

    def _apply_splitter_ratio(self) -> None:
        if not self.editor_toggle_action.isChecked() or not self.right_panel.isVisible():
            return
        total = self.main_splitter.width()
        if total <= 0:
            return
        minimum_right = self._minimum_right_panel_width()
        minimum_video = min(
            max(scaled_px(MIN_VIDEO_WIDTH, self), 1),
            max(total - minimum_right, 0),
        )
        right_width = int(round(total * self._splitter_ratio))
        right_width = max(right_width, minimum_right)
        right_width = min(right_width, max(total - minimum_video, minimum_right))
        video_width = total - right_width
        if video_width <= 0 or right_width <= 0:
            return
        current = self.main_splitter.sizes()
        if (
            len(current) == 2
            and abs(current[0] - video_width) <= 1
            and abs(current[1] - right_width) <= 1
        ):
            return
        self.main_splitter.setSizes([video_width, right_width])
        self._last_splitter_sizes = [video_width, right_width]

    def _schedule_responsive_layout(self) -> None:
        if self._closing:
            return
        if not self._responsive_timer.isActive():
            self._responsive_timer.start()

    @Slot()
    def _apply_responsive_layout(self) -> None:
        if self._closing or not self.isVisible():
            return
        self._update_adaptive_sizes()
        self._apply_splitter_ratio()
        QTimer.singleShot(0, self._fit_video_column_to_canvas)

    def _fit_video_column_to_canvas(self) -> None:
        if self._closing:
            return
        if not self.editor_toggle_action.isChecked() or not self.right_panel.isVisible():
            return
        self._update_adaptive_sizes()
        sizes = self.main_splitter.sizes()
        if len(sizes) != 2 or sizes[0] <= 0 or sizes[1] <= 0:
            return
        total = sizes[0] + sizes[1]
        minimum_right = max(
            self._minimum_right_panel_width(),
            self.right_panel.minimumSizeHint().width(),
        )
        maximum_right = max(
            minimum_right,
            total - max(scaled_px(MIN_VIDEO_WIDTH, self), 1),
        )
        right_width = min(
            max(self.formation_panel.preferred_aspect_width(), minimum_right),
            maximum_right,
        )
        video_width = total - right_width
        if video_width <= 0 or right_width <= 0:
            return
        if video_width == sizes[0] and right_width == sizes[1]:
            self._last_splitter_sizes = [video_width, right_width]
            self._splitter_ratio = right_width / total
            return
        self.main_splitter.setSizes([video_width, right_width])
        self._last_splitter_sizes = [video_width, right_width]
        self._splitter_ratio = right_width / total

    @Slot(object, object)
    def _on_ambiguity_requested(self, candidates: object, local_pos: object) -> None:
        if not isinstance(candidates, (tuple, list)) or not candidates:
            return
        if isinstance(local_pos, QPointF):
            position = local_pos.toPoint()
        elif isinstance(local_pos, QPoint):
            position = local_pos
        else:
            position = QPoint(0, 0)
        records = tuple(item for item in candidates if isinstance(item, DetectionRecord))
        if len(records) >= 2:
            self._show_ambiguity_menu(records, position)

    def _build_ambiguity_menu(self, candidates: tuple[DetectionRecord, ...]) -> QMenu:
        menu = QMenu(self)
        self._ambiguity_handled = False
        for record in candidates:
            confidence = f"{record.confidence:.2f}" if record.confidence is not None else "n/a"
            text = (
                f"{format_detection_name(record)}  |  {record.area:.0f} px²  |  "
                f"conf {confidence}  |  pitch {format_pitch_coordinates(record.pitch_coordinates)}"
            )
            action = menu.addAction(text)
            action.setData(record.detection_id)
            action.triggered.connect(
                partial(self._on_ambiguity_action_triggered, record.detection_id)
            )
        menu.aboutToHide.connect(self._on_ambiguity_menu_hidden)
        return menu

    def _show_ambiguity_menu(
        self, candidates: tuple[DetectionRecord, ...], local_pos: QPoint
    ) -> None:
        self._close_ambiguity_menu()
        menu = self._build_ambiguity_menu(candidates)
        self._ambiguity_menu = menu
        menu.popup(self.detection_overlay.mapToGlobal(local_pos))

    def _on_ambiguity_action_triggered(self, detection_id: str, checked: bool = False) -> None:
        del checked
        self._ambiguity_handled = True
        if self.detection_overlay.select_detection(detection_id):
            record = self.detection_overlay.selected_detection
            if record is not None:
                self.statusBar().showMessage(
                    f"Selected overlapping detection {format_detection_name(record)} "
                    f"({detection_id}).",
                    4000,
                )

    def _on_ambiguity_menu_hidden(self) -> None:
        if self._ambiguity_menu is not None:
            menu = self._ambiguity_menu
            self._ambiguity_menu = None
            menu.deleteLater()
        if not self._ambiguity_handled:
            self.detection_overlay.cancel_ambiguity()
            self.statusBar().showMessage("Overlapping detection selection cancelled.", 3000)

    def _close_ambiguity_menu(self) -> None:
        menu = self._ambiguity_menu
        if menu is None:
            return
        self._ambiguity_handled = True
        menu.hide()
        self._ambiguity_menu = None
        menu.deleteLater()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._schedule_responsive_layout()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self.isVisible():
            self._schedule_responsive_layout()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() == QEvent.Type.WindowStateChange and self.isVisible():
            self._schedule_responsive_layout()

    def closeEvent(self, event) -> None:
        self._closing = True
        self._workspace_save_timer.stop()
        self._autosave_timer.stop()
        self.flush_workspace_state()
        self._flush_status_history()
        self._close_ambiguity_menu()
        if self._autosave_dialog is not None:
            dialog = self._autosave_dialog
            self._autosave_dialog = None
            dialog.close()
            dialog.deleteLater()
        if self._template_dialog is not None:
            dialog = self._template_dialog
            self._template_dialog = None
            dialog.close()
            dialog.deleteLater()
        if self._history_dialog is not None:
            dialog = self._history_dialog
            self._history_dialog = None
            dialog.close()
            dialog.deleteLater()
        if self._config_dialog is not None:
            dialog = self._config_dialog
            self._config_dialog = None
            dialog.close()
            dialog.deleteLater()
        if self._status_history_dialog is not None:
            dialog = self._status_history_dialog
            self._status_history_dialog = None
            dialog.close()
            dialog.deleteLater()
        if self._match_queue_dialog is not None:
            dialog = self._match_queue_dialog
            self._match_queue_dialog = None
            dialog.close()
            dialog.deleteLater()
        if self._shortcut_dialog is not None:
            dialog = self._shortcut_dialog
            self._shortcut_dialog = None
            dialog.close()
            dialog.deleteLater()
        if self._mac_paths_dialog is not None:
            dialog = self._mac_paths_dialog
            self._mac_paths_dialog = None
            dialog.close()
            dialog.deleteLater()
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        if self.match_queue_manager is not None:
            self.match_queue_manager.shutdown()
        self.live_processing_controller.shutdown()
        self.device_metrics_monitor.shutdown()
        self.event_runner.shutdown()
        self.detection_controller.shutdown()
        self.controller.shutdown()
        super().closeEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            if event.key() == Qt.Key.Key_Escape and self._handle_escape_key(event, watched):
                return True
            if self._handle_editor_cycle_key(event, watched):
                return True
        if event.type() != QEvent.Type.KeyPress or self._metadata is None:
            return super().eventFilter(watched, event)
        if not isinstance(event, QKeyEvent):
            return super().eventFilter(watched, event)
        if not self._playback_shortcut_allowed(watched):
            return super().eventFilter(watched, event)
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        sequence = QKeySequence(QKeyCombination(modifiers, Qt.Key(event.key()))).toString(
            QKeySequence.SequenceFormat.PortableText
        )
        action_key = self._playback_shortcuts.get(sequence)
        if action_key is None:
            return super().eventFilter(watched, event)
        if action_key == "play_pause":
            if not event.isAutoRepeat():
                self._toggle_playback()
            return True
        if action_key == "jump_forward":
            self._jump_seconds(1.0)
            return True
        if action_key == "jump_backward":
            self._jump_seconds(-1.0)
            return True
        if action_key == "previous_frame":
            self._step_frames(-1)
            return True
        if action_key == "next_frame":
            self._step_frames(1)
            return True
        if action_key == "sync_editor_time":
            if not event.isAutoRepeat():
                self._sync_editor_to_video_context()
            return True
        return super().eventFilter(watched, event)

    def _handle_editor_cycle_key(self, event: QKeyEvent, watched: QObject) -> bool:
        target = EDITOR_CYCLE_KEYS.get(Qt.Key(event.key()))
        if target is None:
            return False
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if modifiers != Qt.KeyboardModifier.NoModifier:
            return False
        if not self._editor_cycle_shortcut_allowed(watched):
            return False
        if target == "event_type":
            self.event_editor.cycle_event_type()
        else:
            self.event_editor.cycle_field_value(target)
        return True

    def _editor_cycle_shortcut_allowed(self, watched: QObject) -> bool:
        if self._closing or not self.isVisible():
            return False
        if QApplication.activePopupWidget() is not None:
            return False
        active = QApplication.activeWindow()
        if active is not None and active is not self:
            return False
        editor = self.event_editor
        if not editor.isVisible() or not editor.is_project_enabled() or editor.is_busy():
            return False
        focus = QApplication.focusWidget()
        widget: QWidget | None = None
        if isinstance(focus, QWidget):
            if focus.window() is not self:
                return False
            widget = focus
        elif isinstance(watched, QWidget) and watched.window() is self:
            widget = watched
        if widget is None:
            return False
        if self.event_table.state() == QAbstractItemView.State.EditingState:
            return False
        return True

    def _handle_escape_key(self, event: QKeyEvent, watched: QObject) -> bool:
        modifiers = event.modifiers() & ~Qt.KeyboardModifier.KeypadModifier
        if modifiers != Qt.KeyboardModifier.NoModifier:
            return False
        if self._closing or not self.isVisible():
            return False
        if QApplication.activePopupWidget() is not None:
            return False
        active = QApplication.activeWindow()
        if active is not None and active is not self:
            return False
        focus = QApplication.focusWidget()
        if isinstance(focus, QWidget):
            if focus.window() is not self:
                return False
        elif not (isinstance(watched, QWidget) and watched.window() is self):
            return False
        if self.event_table.state() == QAbstractItemView.State.EditingState:
            return False
        if self.event_editor.is_busy():
            return False
        if self.event_table.selected_event_id() is None and self.event_editor.mode != "edit":
            return False
        return self.event_editor.clear_draft("Selection cleared — new event form.")

    def _playback_shortcut_allowed(self, watched: QObject) -> bool:
        if self._closing or not self.isVisible():
            return False
        if QApplication.activePopupWidget() is not None:
            return False
        active = QApplication.activeWindow()
        if active is not None and active is not self:
            return False
        focus = QApplication.focusWidget()
        widget: QWidget | None = None
        if isinstance(focus, QWidget):
            if focus.window() is not self:
                return False
            widget = focus
        elif isinstance(watched, QWidget) and watched.window() is self:
            widget = watched
        if widget is None:
            return False
        current: QWidget | None = widget
        while current is not None and current.window() is self:
            if isinstance(
                current,
                (
                    QLineEdit,
                    QAbstractSpinBox,
                    QTextEdit,
                    QPlainTextEdit,
                    QComboBox,
                    QAbstractItemView,
                ),
            ):
                return False
            current = current.parentWidget()
        return True
