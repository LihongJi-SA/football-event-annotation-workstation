from __future__ import annotations

import json
import os
import re
import sqlite3
import tempfile
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, is_dataclass, replace
from pathlib import Path

import av
from PySide6.QtCore import QObject, QTimer, Signal

from app.detection.project_assets import (
    discover_project_videos,
    find_project_database,
    is_structured_project_root,
)
from app.processing.live_pipeline import (
    CLIP_DONE_STATUSES,
    LIVE_MANIFEST_VERSION,
    MAX_PIPELINE_WORKERS,
    PipelineConfig,
    annotation_paths,
    is_match_fully_processed,
    load_manifest,
)
from app.processing.processing_controller import LiveProcessingController

DEFAULT_MATCH_LIBRARY_ROOT = Path(r"E:\cc_data\C组")
DEFAULT_MATCH_WORKERS = 3
MATCH_QUEUE_STATE_FILENAME = ".match_queue.json"
MATCH_QUEUE_STATE_VERSION = 1
MATCH_FOLDER_PATTERN = re.compile(
    r"^第(?P<round>\d+)轮-(?P<team1>[^-=]+)-(?P<team2>[^-=]+?)(?:=(?P<suffix>[01]))?$"
)


@dataclass(frozen=True, slots=True)
class MatchFolder:
    path: Path
    round_number: int
    team1: str
    team2: str
    suffix: str | None = None

    @property
    def folder_name(self) -> str:
        return self.path.name

    @property
    def round_label(self) -> str:
        return f"第{self.round_number}轮"

    @property
    def video_available(self) -> bool:
        videos = discover_project_videos(self.path)
        return 1 in videos and 2 in videos


def parse_match_folder_name(name: str) -> tuple[int, str, str, str | None] | None:
    match = MATCH_FOLDER_PATTERN.fullmatch(name)
    if match is None:
        return None
    round_number = int(match.group("round"))
    team1 = match.group("team1")
    team2 = match.group("team2")
    suffix = match.group("suffix")
    if not team1 or not team2:
        return None
    return round_number, team1, team2, suffix


def scan_match_folders(base_dir: str | Path) -> list[MatchFolder]:
    root = Path(base_dir)
    if not root.is_dir():
        return []
    matches: list[MatchFolder] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return []
    for entry in entries:
        if not entry.is_dir():
            continue
        parsed = parse_match_folder_name(entry.name)
        if parsed is None:
            continue
        round_number, team1, team2, suffix = parsed
        matches.append(
            MatchFolder(
                path=entry,
                round_number=round_number,
                team1=team1,
                team2=team2,
                suffix=suffix,
            )
        )
    matches.sort(key=lambda item: (item.round_number, item.team1, item.team2, item.folder_name))
    return matches


def manifest_progress_counts(project_root: str | Path) -> tuple[int, int] | None:
    root = Path(project_root)
    manifest = load_manifest(root)
    if manifest.get("version") != LIVE_MANIFEST_VERSION:
        return None
    halves = manifest.get("halves")
    if not isinstance(halves, dict):
        return None
    done = 0
    total = 0
    for entry in halves.values():
        if not isinstance(entry, dict):
            continue
        clips = entry.get("clips")
        if not isinstance(clips, list):
            continue
        for clip in clips:
            if not isinstance(clip, dict):
                continue
            total += 1
            if clip.get("status") in CLIP_DONE_STATUSES:
                done += 1
    if total <= 0:
        return None
    return done, total


def _canonical_annotations_complete(project_root: Path) -> bool:
    if not is_structured_project_root(project_root):
        return False
    videos = discover_project_videos(project_root)
    if not videos:
        return False
    for half in videos:
        if half not in (1, 2):
            return False
        raw_target, metadata_target = annotation_paths(project_root, half)
        if not (raw_target.is_file() and metadata_target.is_file()):
            return False
    return bool(videos)


def match_progress_percent(match: MatchFolder, *, report_ready: bool | None = None) -> float:
    if report_ready is None:
        report_ready = match_report_ready(match)
    if report_ready:
        return 100.0
    counts = manifest_progress_counts(match.path)
    if counts is not None:
        done, total = counts
        return max(0.0, min(100.0, done * 100.0 / total))
    if _canonical_annotations_complete(match.path):
        return 100.0
    return 0.0


def format_match_progress(percent: float) -> str:
    clamped = max(0.0, min(100.0, float(percent)))
    return f"{clamped:.2f}%"


def _report_pdf_exists(root: Path) -> bool:
    report_dir = root / "output" / "report"
    if not report_dir.is_dir():
        return False
    stack = [str(report_dir)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as entries:
                for entry in entries:
                    if entry.is_file() and os.path.splitext(entry.name)[1].lower() == ".pdf":
                        return True
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(entry.path)
        except OSError:
            continue
    return False


def match_report_ready(match: MatchFolder) -> bool:
    return _report_pdf_exists(match.path)


_VIDEO_FRAME_COUNT_CACHE: dict[tuple[str, int, int], int | None] = {}
_VIDEO_FRAME_COUNT_LOCK = threading.Lock()


def _video_cache_key(path: Path) -> tuple[str, int, int] | None:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (
        os.path.normcase(str(path.resolve())),
        int(stat.st_size),
        int(stat.st_mtime_ns),
    )


def _probe_video_frame_count(path: Path) -> int | None:
    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                return None
            stream = container.streams.video[0]
            frames = int(stream.frames) if stream.frames and stream.frames > 0 else 0
            if frames > 0:
                return frames
            fps = stream.average_rate or stream.guessed_rate or stream.base_rate
            duration: float | None = None
            if stream.duration and stream.time_base:
                duration = float(stream.duration) * float(stream.time_base)
            elif container.duration:
                duration = float(container.duration) / float(av.time_base)
            if duration and duration > 0 and fps and float(fps) > 0:
                return max(1, int(round(duration * float(fps))))
    except Exception:
        return None
    return None


def video_frame_count(path: str | Path) -> int | None:
    video_path = Path(path)
    key = _video_cache_key(video_path)
    if key is None:
        return None
    with _VIDEO_FRAME_COUNT_LOCK:
        if key in _VIDEO_FRAME_COUNT_CACHE:
            return _VIDEO_FRAME_COUNT_CACHE[key]
    frames = _probe_video_frame_count(video_path)
    with _VIDEO_FRAME_COUNT_LOCK:
        _VIDEO_FRAME_COUNT_CACHE[key] = frames
    return frames


def latest_annotated_event_frames(project_root: str | Path) -> dict[int, int]:
    database_path = find_project_database(project_root)
    if database_path is None or not database_path.is_file():
        return {}
    connection: sqlite3.Connection | None = None
    try:
        uri = f"{database_path.resolve().as_uri()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=1.0)
        connection.row_factory = sqlite3.Row
        project_row = connection.execute(
            "SELECT id FROM projects ORDER BY id ASC LIMIT 1"
        ).fetchone()
        if project_row is not None:
            rows = connection.execute(
                "SELECT half, MAX(frame_index) AS max_frame FROM events "
                "WHERE project_id = ? AND frame_index IS NOT NULL "
                "AND lower(trim(event_type)) NOT IN ('substitution', 'sub') "
                "GROUP BY half",
                (int(project_row[0]),),
            ).fetchall()
        else:
            rows = connection.execute(
                "SELECT half, MAX(frame_index) AS max_frame FROM events "
                "WHERE frame_index IS NOT NULL "
                "AND lower(trim(event_type)) NOT IN ('substitution', 'sub') "
                "GROUP BY half"
            ).fetchall()
    except sqlite3.Error:
        return {}
    finally:
        if connection is not None:
            connection.close()
    latest: dict[int, int] = {}
    for row in rows:
        half = row["half"]
        max_frame = row["max_frame"]
        if half in (1, 2) and max_frame is not None:
            latest[int(half)] = int(max_frame)
    return latest


def annotation_progress_percent(project_root: str | Path) -> float:
    root = Path(project_root)
    if _report_pdf_exists(root):
        return 100.0
    latest = latest_annotated_event_frames(root)
    if not latest:
        return 0.0
    videos = discover_project_videos(root)
    counts: dict[int, int] = {}
    for half, video_path in videos.items():
        if half not in (1, 2):
            continue
        frames = video_frame_count(video_path)
        if frames is not None and frames > 0:
            counts[half] = frames
    total_frames = sum(counts.values())
    if total_frames <= 0:
        return 0.0
    latest_position: int | None = None
    for half, max_frame in latest.items():
        if half not in counts:
            continue
        frame = max(0, min(int(max_frame), counts[half] - 1))
        offset = counts.get(1, 0) if half == 2 else 0
        position = offset + frame
        if latest_position is None or position > latest_position:
            latest_position = position
    if latest_position is None:
        return 0.0
    return max(0.0, min(100.0, latest_position * 100.0 / total_frames))


def is_match_folder_completed(match: MatchFolder, *, report_ready: bool | None = None) -> bool:
    if report_ready is None:
        report_ready = match_report_ready(match)
    if report_ready:
        return True
    if manifest_progress_counts(match.path) is not None:
        return is_match_fully_processed(match.path)
    return _canonical_annotations_complete(match.path)


def _path_key(path: str | Path) -> str:
    return os.path.normcase(str(Path(path).resolve()))


def _config_with_workers(config: object, workers: int) -> object:
    if is_dataclass(config):
        try:
            return replace(config, workers=workers)
        except (TypeError, ValueError):
            pass
    try:
        config.workers = workers
    except Exception:
        pass
    return config


class MatchQueueManager(QObject):
    queueChanged = Signal()
    jobStarted = Signal(object)
    jobProgress = Signal(object, str)
    jobAnnotationsUpdated = Signal(object, int, str)
    jobEtaUpdated = Signal(object, float)
    jobFinished = Signal(object, bool, str)

    def __init__(
        self,
        controller: LiveProcessingController,
        *,
        config_factory: Callable[[], PipelineConfig] | None = None,
        playback_active: Callable[[], bool] | None = None,
        match_root: str | Path | None = None,
        state_path: str | Path | None = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._controller = controller
        self._config_factory = config_factory or PipelineConfig.from_environment
        self._playback_active = playback_active
        self._match_root = Path(match_root) if match_root is not None else None
        self._explicit_state_path = state_path is not None
        if state_path is not None:
            self._state_path = Path(state_path)
        elif self._match_root is not None:
            self._state_path = self._match_root / MATCH_QUEUE_STATE_FILENAME
        else:
            self._state_path = None
        self._queue: list[MatchFolder] = []
        self._worker_counts: dict[str, int] = {}
        self._active: MatchFolder | None = None
        self._external_root: Path | None = None
        self._queue_paused = False
        self._active_message = ""
        self._last_message = "Ready."
        self._active_eta_seconds: float | None = None
        self._active_eta_updated_at: float | None = None
        self._shutting_down = False
        self._restored_resume_pending = False
        controller.progress.connect(self._on_controller_progress)
        controller.annotationsUpdated.connect(self._on_controller_annotations_updated)
        eta_signal = getattr(controller, "etaUpdated", None)
        if eta_signal is not None:
            eta_signal.connect(self._on_controller_eta)
        controller.finished.connect(self._on_controller_finished)
        self._load_state()
        if self._restored_resume_pending:
            QTimer.singleShot(0, self._resume_restored_queue)

    @property
    def match_root(self) -> Path | None:
        return self._match_root

    @property
    def active_match(self) -> MatchFolder | None:
        return self._active

    @property
    def active_root(self) -> Path | None:
        if self._active is not None:
            return self._active.path.resolve()
        if self._external_root is not None:
            return self._external_root
        return None

    @property
    def queued_matches(self) -> tuple[MatchFolder, ...]:
        return tuple(self._queue)

    @property
    def active_message(self) -> str:
        return self._active_message

    @property
    def last_message(self) -> str:
        return self._last_message

    @property
    def is_queue_paused(self) -> bool:
        return self._queue_paused

    @property
    def is_queue_running(self) -> bool:
        return bool(
            not self._queue_paused
            and (
                self._active is not None
                or self._external_root is not None
                or self._controller.is_running
            )
        )

    @property
    def is_running(self) -> bool:
        return bool(
            self._active is not None
            or self._external_root is not None
            or self._controller.is_running
        )

    def set_match_root(self, match_root: str | Path) -> bool:
        if self._shutting_down:
            return False
        if self._active is not None or self._external_root is not None or self._queue:
            return False
        if self._controller.is_running:
            return False
        root = Path(match_root)
        if self._match_root is not None and _path_key(self._match_root) == _path_key(root):
            return False
        self._match_root = root
        if not self._explicit_state_path:
            self._state_path = root / MATCH_QUEUE_STATE_FILENAME
        return True

    @property
    def active_eta_seconds(self) -> float | None:
        if self.active_root is None:
            return None
        if self._active_eta_seconds is None or self._active_eta_updated_at is None:
            return None
        elapsed = max(0.0, time.monotonic() - self._active_eta_updated_at)
        return max(0.0, self._active_eta_seconds - elapsed)

    def is_active_path(self, path: str | Path) -> bool:
        root = self.active_root
        return root is not None and _path_key(root) == _path_key(path)

    def is_queued_path(self, path: str | Path) -> bool:
        key = _path_key(path)
        return any(_path_key(item.path) == key for item in self._queue)

    def is_active(self, match: MatchFolder) -> bool:
        return self.is_active_path(match.path)

    def is_queued(self, match: MatchFolder) -> bool:
        return self.is_queued_path(match.path)

    def worker_count_for(self, match: MatchFolder) -> int:
        return self._worker_counts.get(_path_key(match.path), DEFAULT_MATCH_WORKERS)

    def _load_state(self) -> None:
        path = self._state_path
        if path is None or self._match_root is None or not path.is_file():
            return
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return
        if not isinstance(data, dict) or data.get("version") != MATCH_QUEUE_STATE_VERSION:
            return
        entries = data.get("entries")
        if not isinstance(entries, list):
            return
        matches = scan_match_folders(self._match_root)
        by_name = {match.folder_name: match for match in matches}
        by_base: dict[tuple[int, str, str], list[MatchFolder]] = {}
        for match in matches:
            by_base.setdefault((match.round_number, match.team1, match.team2), []).append(match)
        used: set[str] = set()
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            folder = entry.get("folder")
            if not isinstance(folder, str) or not folder:
                continue
            match = by_name.get(folder)
            if match is not None:
                key = _path_key(match.path)
                if key in used:
                    continue
            else:
                parsed = parse_match_folder_name(folder)
                if parsed is None:
                    continue
                candidates = [
                    item for item in by_base.get(parsed[:3], []) if _path_key(item.path) not in used
                ]
                if not candidates:
                    continue
                match = candidates[0]
                key = _path_key(match.path)
            used.add(key)
            try:
                workers = int(entry.get("workers", DEFAULT_MATCH_WORKERS))
            except (TypeError, ValueError):
                workers = DEFAULT_MATCH_WORKERS
            self._worker_counts[key] = max(1, min(MAX_PIPELINE_WORKERS, workers))
            self._queue.append(match)
        if not self._queue:
            self._queue_paused = False
            return
        self._queue_paused = bool(data.get("paused", False))
        self._last_message = f"Restored {len(self._queue)} queued match(es)."
        if self._queue_paused:
            self._last_message += " Queue paused."
        else:
            self._restored_resume_pending = True

    def _persist_state(self) -> None:
        path = self._state_path
        if path is None:
            return
        ordered: list[MatchFolder] = []
        if self._active is not None:
            ordered.append(self._active)
        ordered.extend(self._queue)
        entries: list[dict[str, object]] = []
        seen: set[str] = set()
        for match in ordered:
            key = _path_key(match.path)
            if key in seen:
                continue
            seen.add(key)
            try:
                workers = int(self._worker_counts.get(key, DEFAULT_MATCH_WORKERS))
            except (TypeError, ValueError):
                workers = DEFAULT_MATCH_WORKERS
            workers = max(1, min(MAX_PIPELINE_WORKERS, workers))
            entries.append({"folder": match.folder_name, "workers": workers})
        if not entries and not path.exists():
            return
        if not path.parent.is_dir():
            return
        payload = (
            json.dumps(
                {
                    "version": MATCH_QUEUE_STATE_VERSION,
                    "paused": bool(self._queue_paused),
                    "entries": entries,
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n"
        )
        temp_path: Path | None = None
        try:
            handle, temp_name = tempfile.mkstemp(
                prefix=".match_queue.",
                suffix=".tmp",
                dir=path.parent,
            )
            temp_path = Path(temp_name)
            with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as writer:
                writer.write(payload)
            os.replace(temp_path, path)
        except OSError:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    def _resume_restored_queue(self) -> None:
        self._restored_resume_pending = False
        if (
            self._shutting_down
            or self._queue_paused
            or not self._queue
            or self._active is not None
            or self._external_root is not None
            or self._controller.is_running
        ):
            return
        self._start_next()

    def reorder_queue(self, order: Iterable[MatchFolder | str | Path]) -> bool:
        if self._shutting_down:
            return False
        by_key = {_path_key(match.path): match for match in self._queue}
        if len(by_key) <= 1:
            return False
        ordered_keys: list[str] = []
        seen: set[str] = set()
        for item in order:
            if isinstance(item, MatchFolder):
                key = _path_key(item.path)
            else:
                key = _path_key(Path(str(item)))
            if key in by_key and key not in seen:
                ordered_keys.append(key)
                seen.add(key)
        if len(ordered_keys) != len(by_key):
            return False
        current_keys = [_path_key(match.path) for match in self._queue]
        if ordered_keys == current_keys:
            return False
        self._queue = [by_key[key] for key in ordered_keys]
        self._last_message = "Reordered processing queue."
        self._persist_state()
        self.queueChanged.emit()
        return True

    def start_queue(self) -> bool:
        if self._shutting_down:
            return False
        if not self._queue and self._active is None and self._external_root is None:
            return False
        self._queue_paused = False
        if (
            self._active is not None
            or self._external_root is not None
            or self._controller.is_running
        ):
            self._last_message = "Resuming processing queue..."
            self._persist_state()
            self.queueChanged.emit()
            return True
        if not self._queue:
            return False
        self._last_message = "Starting processing queue..."
        self._persist_state()
        self.queueChanged.emit()
        self._start_next()
        return True

    def pause_queue(self) -> bool:
        if self._shutting_down:
            return False
        if (
            self._queue_paused
            and self._active is None
            and self._external_root is None
            and not self._controller.is_running
        ):
            return False
        if self._active is not None:
            active = self._active
            key = _path_key(active.path)
            self._active = None
            self._active_message = ""
            self._reset_eta()
            if not any(_path_key(item.path) == key for item in self._queue):
                self._queue.insert(0, active)
            self._queue_paused = True
            self._last_message = (
                "Paused queue at "
                f"{active.folder_name}; completed clips are checkpointed for resume."
            )
            self._persist_state()
            self._controller.cancel()
            self.jobFinished.emit(active, False, self._last_message)
            self.queueChanged.emit()
            return True
        self._queue_paused = True
        if self._external_root is not None:
            external = self._external_root
            self._external_root = None
            self._reset_eta()
            self._last_message = f"Paused {external.name}; queue paused."
            self._persist_state()
            self._controller.cancel()
            self.queueChanged.emit()
            return True
        if self._controller.is_running:
            self._reset_eta()
            self._last_message = "Pausing processing queue..."
            self._persist_state()
            self._controller.cancel()
            self.queueChanged.emit()
            return True
        if self._queue:
            self._last_message = "Processing queue paused."
            self._persist_state()
            self.queueChanged.emit()
            return True
        self._queue_paused = False
        return False

    def note_external_start(self, project_root: str | Path) -> None:
        if self._shutting_down:
            return
        if self._active is None:
            self._external_root = Path(project_root).resolve()
            self._last_message = f"Processing {self._external_root.name}..."
            self._reset_eta()
            self.queueChanged.emit()

    def enqueue(self, match: MatchFolder, workers: int | None = None) -> bool:
        if self._shutting_down:
            return False
        key = _path_key(match.path)
        if self._active is not None and _path_key(self._active.path) == key:
            return False
        if self._external_root is not None and _path_key(self._external_root) == key:
            return False
        if any(_path_key(item.path) == key for item in self._queue):
            return False
        try:
            count = int(workers) if workers is not None else DEFAULT_MATCH_WORKERS
        except (TypeError, ValueError):
            count = DEFAULT_MATCH_WORKERS
        self._worker_counts[key] = max(1, min(MAX_PIPELINE_WORKERS, count))
        self._queue.append(match)
        self._last_message = f"Queued {match.folder_name}."
        self._persist_state()
        self.queueChanged.emit()
        if not self._queue_paused and not self._controller.is_running:
            self._start_next()
        return True

    def cancel(self, match: MatchFolder | str | Path) -> bool:
        root = match.path if isinstance(match, MatchFolder) else Path(match)
        key = _path_key(root)
        if self._active is not None and _path_key(self._active.path) == key:
            active = self._active
            self._active = None
            self._active_message = ""
            self._reset_eta()
            self._worker_counts.pop(key, None)
            self._last_message = (
                f"Paused {active.folder_name}; completed clips are checkpointed for resume."
            )
            self._persist_state()
            self._controller.cancel()
            self.jobFinished.emit(active, False, self._last_message)
            self.queueChanged.emit()
            return True
        if self._external_root is not None and _path_key(self._external_root) == key:
            self._external_root = None
            self._reset_eta()
            self._last_message = "Pausing processing; completed clips are checkpointed for resume."
            self._persist_state()
            self._controller.cancel()
            self.queueChanged.emit()
            return True
        for index, queued in enumerate(self._queue):
            if _path_key(queued.path) == key:
                removed = self._queue.pop(index)
                self._worker_counts.pop(key, None)
                if not self._queue and self._active is None and self._external_root is None:
                    self._queue_paused = False
                self._last_message = f"Removed {removed.folder_name} from the queue."
                self._persist_state()
                self.queueChanged.emit()
                return True
        return False

    def cancel_active(self) -> bool:
        root = self.active_root
        if root is not None:
            return self.cancel(root)
        if not self._controller.is_running:
            return False
        self._reset_eta()
        self._last_message = "Pausing processing; completed clips are checkpointed for resume."
        self._persist_state()
        self._controller.cancel()
        self.queueChanged.emit()
        return True

    def _reset_eta(self) -> None:
        self._active_eta_seconds = None
        self._active_eta_updated_at = None

    def shutdown(self) -> None:
        self._persist_state()
        self._shutting_down = True
        self._queue.clear()
        self._worker_counts.clear()
        self._active = None
        self._external_root = None
        self._active_message = ""
        self._reset_eta()
        if self._controller.is_running:
            self._controller.cancel()
        self.queueChanged.emit()

    def _start_next(self) -> None:
        if (
            self._shutting_down
            or self._queue_paused
            or self._controller.is_running
            or not self._queue
        ):
            return
        match = self._queue.pop(0)
        key = _path_key(match.path)
        worker_count = max(
            1,
            min(
                MAX_PIPELINE_WORKERS,
                self._worker_counts.get(key, DEFAULT_MATCH_WORKERS),
            ),
        )
        self._active = match
        self._active_message = "Starting..."
        self._last_message = f"Starting {match.folder_name}..."
        self._reset_eta()
        self._persist_state()
        self.queueChanged.emit()
        root = match.path
        if not is_structured_project_root(root):
            self._skip_active(match, "Match folder does not contain input/ and output/.")
            return
        if not discover_project_videos(root):
            self._skip_active(match, "Match folder has no videos in input/videos/.")
            return
        try:
            config = self._config_factory()
        except Exception as exc:
            self._skip_active(match, f"Configuration error: {exc}")
            return
        config = _config_with_workers(config, worker_count)
        try:
            complete = is_match_fully_processed(
                root,
                sampling_fps=getattr(config, "sampling_fps", None),
                clip_seconds=getattr(config, "clip_seconds", None),
            )
        except Exception:
            complete = False
        if complete:
            self._skip_active(match, f"{match.folder_name} is already fully processed.")
            return
        try:
            started = self._controller.start(
                str(root),
                1,
                config=config,
                playback_active=self._playback_active,
            )
        except Exception as exc:
            self._skip_active(match, str(exc))
            return
        if not started:
            self._skip_active(match, "Live processing is already running.")
            return
        self.jobStarted.emit(match)

    def _skip_active(self, match: MatchFolder, message: str) -> None:
        self._active = None
        self._active_message = ""
        self._last_message = message
        self._persist_state()
        self.jobFinished.emit(match, False, message)
        self.queueChanged.emit()
        if self._queue and not self._shutting_down and not self._queue_paused:
            QTimer.singleShot(0, self._start_next)

    def _on_controller_progress(self, message: str) -> None:
        self._last_message = message
        if self._active is not None:
            self._active_message = message
            self.jobProgress.emit(self._active, message)

    def _on_controller_annotations_updated(self, half: int, raw_path: str) -> None:
        if self._active is not None:
            self.jobAnnotationsUpdated.emit(self._active, half, raw_path)

    def _on_controller_eta(self, seconds: float) -> None:
        try:
            value = max(0.0, float(seconds))
        except (TypeError, ValueError):
            return
        if self.active_root is None:
            return
        self._active_eta_seconds = value
        self._active_eta_updated_at = time.monotonic()
        target = self._active if self._active is not None else self.active_root
        self.jobEtaUpdated.emit(target, value)

    def _on_controller_finished(self, ok: bool, message: str) -> None:
        active = self._active
        self._active = None
        self._external_root = None
        self._active_message = ""
        self._reset_eta()
        if active is None and self._queue_paused:
            self._last_message = "Processing queue paused; completed clips are checkpointed."
        else:
            self._last_message = message or (
                "Processing finished." if ok else "Processing stopped."
            )
        if active is not None:
            self._worker_counts.pop(_path_key(active.path), None)
            self.jobFinished.emit(active, bool(ok), message)
        self._persist_state()
        self.queueChanged.emit()
        if self._queue and not self._shutting_down and not self._queue_paused:
            QTimer.singleShot(0, self._start_next)
