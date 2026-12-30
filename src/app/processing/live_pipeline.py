from __future__ import annotations

import json
import math
import os
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

from app.core.paths import APP_ROOT
from app.detection.project_assets import (
    HALF_NAMES,
    PROJECT_VIDEO_SUFFIXES,
    discover_project_videos,
    is_structured_project_root,
)

CLIP_SEEK_OFFSET = 0.001
PIPELINE_MODE = "no-tracking-json"
LIVE_MANIFEST_VERSION = 1
DEFAULT_CLIP_SECONDS = 30.0
DEFAULT_SAMPLING_FPS = 30
DEFAULT_PIPELINE_REPO = APP_ROOT / "src" / "pipeline"
DEFAULT_PIPELINE_SCRIPT_RELATIVE_PATH = Path("run_pipeline.py")
DEFAULT_PIPELINE_VENV_RELATIVE_PATH = Path(".venv")
PROCESSING_RELATIVE_DIR = Path("output") / "processing"
PROCESSING_OUTPUTS_DIRNAME = "outputs"
POLL_INTERVAL_SECONDS = 0.2
PIPELINE_CLIP_START_MARKER = "__FOOTBALL_CLIP_START__"
PIPELINE_LAUNCHER_PATH = Path(__file__).with_name("pipeline_launcher.py")
DEFAULT_PIPELINE_CPU_LIMIT_PERCENT = 75
DEFAULT_PLAYBACK_CPU_LIMIT_PERCENT = 35
DEFAULT_MAX_PIPELINE_WORKERS = 4
MAX_PIPELINE_WORKERS = 8
PIPELINE_WORKER_MEMORY_BUDGET_FRACTION = 0.75
PIPELINE_WORKER_OVERHEAD_GB = 1.0
PIPELINE_WORKER_RESERVED_FREE_GB = 2.0
PIPELINE_WORKER_ESTIMATED_GB = 6.5
IDLE_PRIORITY_CLASS = 0x00000040
CLIP_PREPARE_WORKERS = 4


def default_pipeline_python() -> Path:
    venv_root = DEFAULT_PIPELINE_REPO / DEFAULT_PIPELINE_VENV_RELATIVE_PATH
    if os.name == "nt":
        venv_python = venv_root / "Scripts" / "python.exe"
    else:
        venv_python = venv_root / "bin" / "python"
    if venv_python.is_file():
        return venv_python
    return Path(sys.executable)


def pipeline_cpu_limit_percent() -> int:
    raw = os.environ.get("FOOTBALL_PIPELINE_CPU_LIMIT_PERCENT")
    try:
        value = int(raw) if raw else DEFAULT_PIPELINE_CPU_LIMIT_PERCENT
    except ValueError:
        value = DEFAULT_PIPELINE_CPU_LIMIT_PERCENT
    return max(1, min(100, value))


def pipeline_playback_cpu_limit_percent() -> int:
    raw = os.environ.get("FOOTBALL_PIPELINE_PLAYBACK_CPU_LIMIT_PERCENT")
    try:
        value = int(raw) if raw else DEFAULT_PLAYBACK_CPU_LIMIT_PERCENT
    except ValueError:
        value = DEFAULT_PLAYBACK_CPU_LIMIT_PERCENT
    return max(1, min(100, value))


def _memory_status_gb() -> tuple[float, float] | None:
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", wintypes.DWORD),
                    ("dwMemoryLoad", wintypes.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return None
            if status.ullTotalPhys <= 0:
                return None
            return (
                status.ullTotalPhys / (1024.0**3),
                status.ullAvailPhys / (1024.0**3),
            )
        except (AttributeError, OSError, ValueError):
            return None
    total_gb: float | None = None
    available_gb: float | None = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as reader:
            for line in reader:
                if line.startswith("MemTotal:"):
                    total_gb = float(line.split()[1]) / (1024.0**2)
                elif line.startswith("MemAvailable:"):
                    available_gb = float(line.split()[1]) / (1024.0**2)
    except (OSError, ValueError, IndexError):
        return None
    if total_gb is None:
        return None
    return total_gb, available_gb if available_gb is not None else total_gb


def _total_physical_memory_gb() -> float | None:
    status = _memory_status_gb()
    return None if status is None else status[0]


def _available_physical_memory_gb() -> float | None:
    status = _memory_status_gb()
    return None if status is None else status[1]


def _pipeline_memory_budget_gb(total_gb: float | None, available_gb: float | None) -> float:
    if total_gb is None or total_gb <= 0:
        return 0.0
    budget_gb = total_gb * PIPELINE_WORKER_MEMORY_BUDGET_FRACTION
    if available_gb is not None and available_gb > 0:
        budget_gb = min(
            budget_gb,
            max(0.0, available_gb - PIPELINE_WORKER_RESERVED_FREE_GB),
        )
    return max(0.0, budget_gb)


def pipeline_worker_count() -> int:
    raw = os.environ.get("FOOTBALL_PIPELINE_WORKERS")
    if raw:
        try:
            return max(1, min(MAX_PIPELINE_WORKERS, int(raw)))
        except ValueError:
            pass
    cpu_count = os.cpu_count() or 1
    workers = max(1, min(DEFAULT_MAX_PIPELINE_WORKERS, cpu_count // 7))
    budget_gb = _pipeline_memory_budget_gb(
        _total_physical_memory_gb(),
        _available_physical_memory_gb(),
    )
    if budget_gb > 0:
        memory_workers = max(
            1,
            int(budget_gb // PIPELINE_WORKER_ESTIMATED_GB),
        )
        workers = min(workers, memory_workers)
    return max(1, workers)


def _background_priority_class() -> int:
    if os.name != "nt":
        return 0
    return int(getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0))


def _background_creationflags() -> int:
    if os.name != "nt":
        return 0
    return _background_priority_class() | int(getattr(subprocess, "CREATE_NO_WINDOW", 0))


def _set_process_priority(process: subprocess.Popen[str], priority_class: int) -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL
        handle = getattr(process, "_handle", None)
        if handle is None:
            return
        kernel32.SetPriorityClass(wintypes.HANDLE(int(handle)), priority_class)
    except Exception:
        pass


class _CpuLimitJob:
    def __init__(self, percent: int) -> None:
        self._handle = None
        self._kernel32 = None
        self._wintypes = None
        self._ctypes = None
        self._percent = max(1, min(100, int(percent)))
        if os.name != "nt" or percent <= 0:
            return
        try:
            import ctypes
            from ctypes import wintypes

            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            kernel32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
            kernel32.CreateJobObjectW.restype = wintypes.HANDLE
            kernel32.SetInformationJobObject.argtypes = [
                wintypes.HANDLE,
                ctypes.c_int,
                wintypes.LPVOID,
                wintypes.DWORD,
            ]
            kernel32.SetInformationJobObject.restype = wintypes.BOOL
            kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
            kernel32.AssignProcessToJobObject.restype = wintypes.BOOL
            kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
            kernel32.CloseHandle.restype = wintypes.BOOL
            handle = kernel32.CreateJobObjectW(None, None)
            if not handle:
                return
            if not self._apply_rate(kernel32, ctypes, wintypes, handle, self._percent):
                kernel32.CloseHandle(handle)
                return
            self._handle = handle
            self._kernel32 = kernel32
            self._wintypes = wintypes
            self._ctypes = ctypes
        except Exception:
            self._handle = None
            self._kernel32 = None
            self._wintypes = None
            self._ctypes = None

    @staticmethod
    def _apply_rate(kernel32, ctypes, wintypes, handle, percent: int) -> bool:
        class _CpuRateInfo(ctypes.Structure):
            _fields_ = [("ControlFlags", wintypes.DWORD), ("CpuRate", wintypes.DWORD)]

        info = _CpuRateInfo()
        info.ControlFlags = 0x1 | 0x4
        info.CpuRate = max(1, min(100, int(percent))) * 100
        return bool(
            kernel32.SetInformationJobObject(handle, 15, ctypes.byref(info), ctypes.sizeof(info))
        )

    def assign(self, process: subprocess.Popen[str]) -> bool:
        if self._handle is None or self._kernel32 is None or self._wintypes is None:
            return False
        try:
            handle = getattr(process, "_handle", None)
            if handle is None:
                return False
            return bool(
                self._kernel32.AssignProcessToJobObject(
                    self._handle, self._wintypes.HANDLE(int(handle))
                )
            )
        except Exception:
            return False

    def set_percent(self, percent: int) -> None:
        if (
            self._handle is None
            or self._kernel32 is None
            or self._wintypes is None
            or self._ctypes is None
        ):
            return
        try:
            self._percent = max(1, min(100, int(percent)))
            self._apply_rate(
                self._kernel32, self._ctypes, self._wintypes, self._handle, self._percent
            )
        except Exception:
            pass

    def close(self) -> None:
        handle = self._handle
        kernel32 = self._kernel32
        self._handle = None
        self._kernel32 = None
        self._wintypes = None
        self._ctypes = None
        if handle is None or kernel32 is None:
            return
        try:
            kernel32.CloseHandle(handle)
        except Exception:
            pass


class LiveProcessingError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    repo_root: Path
    python_executable: Path
    script_path: Path
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    clip_seconds: float = DEFAULT_CLIP_SECONDS
    sampling_fps: int = DEFAULT_SAMPLING_FPS
    workers: int = 1

    @classmethod
    def from_environment(cls) -> PipelineConfig:
        repo_default = Path(os.environ.get("FOOTBALL_PIPELINE_REPO", str(DEFAULT_PIPELINE_REPO)))
        python_default = Path(
            os.environ.get("FOOTBALL_PIPELINE_PYTHON", str(default_pipeline_python()))
        )
        if not python_default.is_file():
            python_default = Path(sys.executable)
        script_default = Path(
            os.environ.get(
                "FOOTBALL_PIPELINE_SCRIPT",
                str(repo_default / DEFAULT_PIPELINE_SCRIPT_RELATIVE_PATH),
            )
        )
        clip_value = os.environ.get("FOOTBALL_LIVE_CLIP_SECONDS")
        try:
            clip_seconds = float(clip_value) if clip_value else DEFAULT_CLIP_SECONDS
        except ValueError:
            clip_seconds = DEFAULT_CLIP_SECONDS
        if not math.isfinite(clip_seconds) or clip_seconds <= 0:
            clip_seconds = DEFAULT_CLIP_SECONDS
        fps_value = os.environ.get("FOOTBALL_PIPELINE_SAMPLE_FPS")
        try:
            sampling_fps = int(fps_value) if fps_value else DEFAULT_SAMPLING_FPS
        except ValueError:
            sampling_fps = DEFAULT_SAMPLING_FPS
        if sampling_fps <= 0:
            sampling_fps = DEFAULT_SAMPLING_FPS
        return cls(
            repo_root=repo_default,
            python_executable=python_default,
            script_path=script_default,
            ffmpeg=os.environ.get("FOOTBALL_FFMPEG", "ffmpeg"),
            ffprobe=os.environ.get("FOOTBALL_FFPROBE", "ffprobe"),
            clip_seconds=clip_seconds,
            sampling_fps=sampling_fps,
            workers=pipeline_worker_count(),
        )


@dataclass(frozen=True, slots=True)
class ClipSpec:
    path: Path
    start: float
    end: float

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def stem(self) -> str:
        return self.path.stem


@dataclass(frozen=True, slots=True)
class LiveProcessingResult:
    completed_clips: int = 0
    reused_clips: int = 0
    failed_clips: int = 0
    skipped_halves: tuple[str, ...] = ()
    errors: tuple[str, ...] = ()
    cancelled: bool = False
    message: str = ""

    @property
    def ok(self) -> bool:
        return not self.cancelled and not self.errors and self.failed_clips == 0


class ProcessSlot:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._processes: list[subprocess.Popen[str]] = []
        self._terminated = False

    def attach(self, process: subprocess.Popen[str]) -> None:
        terminate_now = False
        with self._lock:
            if process not in self._processes:
                self._processes.append(process)
            terminate_now = self._terminated
        if terminate_now:
            self._stop_process(process)

    def detach(self, process: subprocess.Popen[str]) -> None:
        with self._lock:
            if process in self._processes:
                self._processes.remove(process)

    def terminate(self) -> None:
        with self._lock:
            self._terminated = True
            processes = list(self._processes)
        for process in processes:
            self._stop_process(process)

    def reset(self) -> None:
        with self._lock:
            self._terminated = False
            self._processes.clear()

    @staticmethod
    def _stop_process(process: subprocess.Popen[str]) -> None:
        if process.poll() is not None:
            return
        try:
            process.terminate()
        except OSError:
            pass


class _LineReader(threading.Thread):
    def __init__(self, stream, target: queue.Queue[str]) -> None:
        super().__init__(daemon=True)
        self._stream = stream
        self._target = target

    def run(self) -> None:
        try:
            for raw_line in self._stream:
                self._target.put(raw_line.rstrip("\r\n"))
        except Exception:
            pass
        finally:
            try:
                self._stream.close()
            except Exception:
                pass


_RATE_IT_PER_SECOND = re.compile(r"(?P<value>\d+(?:\.\d+)?)\s*(?P<unit>[kKmM]?)it/s")
_RATE_SECONDS_PER_IT = re.compile(r"(?P<value>\d+(?:\.\d+)?)\s*s/it")


def parse_processing_rate(line: str) -> float | None:
    it_match = _RATE_IT_PER_SECOND.search(line)
    if it_match is not None:
        unit = it_match.group("unit").lower()
        multiplier = {"": 1.0, "k": 1000.0, "m": 1_000_000.0}[unit]
        rate = float(it_match.group("value")) * multiplier
        if math.isfinite(rate) and rate > 0:
            return rate
        return None
    second_match = _RATE_SECONDS_PER_IT.search(line)
    if second_match is not None:
        seconds = float(second_match.group("value"))
        if math.isfinite(seconds) and seconds > 0:
            return 1.0 / seconds
    return None


def probe_duration(path: str | Path, ffprobe: str = "ffprobe") -> float:
    output = _run_capture(
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "csv=p=0",
            str(path),
        ]
    )
    try:
        value = float(output.strip())
    except ValueError as exc:
        raise LiveProcessingError(f"Cannot read duration for {Path(path).name}") from exc
    if not math.isfinite(value) or value <= 0:
        raise LiveProcessingError(f"Invalid duration for {Path(path).name}")
    return value


def probe_fps(path: str | Path, ffprobe: str = "ffprobe") -> float:
    output = _run_capture(
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=r_frame_rate",
            "-of",
            "csv=p=0",
            str(path),
        ]
    ).strip()
    number, _separator, denominator = output.partition("/")
    try:
        value = float(number) / float(denominator or 1)
    except (ValueError, ZeroDivisionError) as exc:
        raise LiveProcessingError(f"Cannot read frame rate for {Path(path).name}") from exc
    if not math.isfinite(value) or value <= 0:
        raise LiveProcessingError(f"Invalid frame rate for {Path(path).name}")
    return value


def probe_start_time(path: str | Path, ffprobe: str = "ffprobe") -> float:
    commands = (
        [
            ffprobe,
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=start_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
        [
            ffprobe,
            "-v",
            "error",
            "-show_entries",
            "format=start_time",
            "-of",
            "csv=p=0",
            str(path),
        ],
    )
    for command in commands:
        try:
            output = _run_capture(command).strip().splitlines()
        except LiveProcessingError:
            continue
        value = output[0].split(",")[0].strip() if output else ""
        try:
            return float(value)
        except ValueError:
            continue
    return 0.0


def probe_video_size(path: str | Path, ffprobe: str = "ffprobe") -> tuple[int, int] | None:
    try:
        output = _run_capture(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0:s=x",
                str(path),
            ]
        )
    except LiveProcessingError:
        return None
    for line in output.strip().splitlines():
        parts = line.strip().split("x")
        if len(parts) < 2:
            parts = line.strip().split(",")
        if len(parts) < 2:
            continue
        try:
            width = int(parts[0])
            height = int(parts[1])
        except ValueError:
            continue
        if width > 0 and height > 0:
            return width, height
    return None


def keyframe_times(path: str | Path, ffprobe: str = "ffprobe") -> list[float]:
    try:
        output = _run_capture(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-skip_frame",
                "nokey",
                "-show_entries",
                "frame=pts_time",
                "-of",
                "csv=p=0",
                str(path),
            ]
        )
    except LiveProcessingError:
        return []
    times: list[float] = []
    for line in output.split():
        try:
            times.append(float(line.split(",")[0]))
        except ValueError:
            continue
    return sorted(times)


def clip_boundaries_with(
    duration: float,
    keyframes: list[float],
    clip_seconds: float,
) -> list[float]:
    if not keyframes:
        targets = [i * clip_seconds for i in range(1, int(duration // clip_seconds) + 1)]
        return [0.0] + targets + [duration]
    start = next((value for value in keyframes if value >= 0.0), 0.0)
    cuts = sorted({start, duration, *(value for value in keyframes if start < value < duration)})
    cost = [0.0] + [float("inf")] * (len(cuts) - 1)
    previous = [0] * len(cuts)
    for j in range(1, len(cuts)):
        for i in range(j):
            candidate = cost[i] + (cuts[j] - cuts[i] - clip_seconds) ** 2
            if candidate < cost[j]:
                cost[j], previous[j] = candidate, i
    order = [len(cuts) - 1]
    while order[-1]:
        order.append(previous[order[-1]])
    return [cuts[i] for i in reversed(order)]


def clip_boundaries(path: str | Path, clip_seconds: float, ffprobe: str = "ffprobe") -> list[float]:
    return clip_boundaries_with(
        probe_duration(path, ffprobe),
        keyframe_times(path, ffprobe),
        clip_seconds,
    )


def clip_source_frame(start: float, source_start: float, native_fps: float) -> int:
    delta = (start + CLIP_SEEK_OFFSET - source_start) * native_fps
    return max(0, int(math.ceil(delta - 1e-9)))


def format_time_text(frame_index: int, fps: float) -> str:
    seconds = int(frame_index / fps + 1e-9)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def fps_json_value(fps: float) -> int | float:
    rounded = round(fps)
    return rounded if abs(fps - rounded) < 1e-3 else fps


def effective_sampling_fps(native_fps: float, requested_fps: int) -> int:
    limit = max(1, int(math.floor(native_fps)))
    return max(1, min(int(requested_fps), limit))


def source_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def processing_dir(project_root: str | Path) -> Path:
    return Path(project_root) / PROCESSING_RELATIVE_DIR


def manifest_path(project_root: str | Path) -> Path:
    return processing_dir(project_root) / "live_manifest.json"


def outputs_dir(project_root: str | Path) -> Path:
    return processing_dir(project_root) / PROCESSING_OUTPUTS_DIRNAME


def clip_output_paths(project_root: str | Path, stem: str) -> dict[str, Path]:
    root = outputs_dir(project_root)
    return {
        "annotated": root / f"{stem}_annotated.mp4",
        "raw": root / f"{stem}_raw_coordinates.json",
        "metadata": root / f"{stem}_metadata.json",
        "raw_data": root / f"{stem}_raw_data.json",
        "processed_data": root / f"{stem}_processed_data.json",
    }


def _remove_empty_dir(path: Path) -> bool:
    try:
        path.rmdir()
    except OSError:
        return False
    return True


def _prune_empty_processing_dirs(root: Path, directory: Path) -> None:
    processing_root = processing_dir(root).resolve()
    try:
        current = directory.resolve()
        current.relative_to(processing_root)
    except (OSError, ValueError):
        return
    while True:
        if not _remove_empty_dir(current):
            return
        if current == processing_root:
            return
        current = current.parent


def _prune_empty_clip_dirs(clip_dir: Path) -> None:
    removable = {"clips", PROCESSING_RELATIVE_DIR.name, *HALF_NAMES.values()}
    current = clip_dir
    while current.name in removable:
        if not _remove_empty_dir(current):
            return
        current = current.parent


def remove_clip_outputs(project_root: str | Path, stem: str) -> None:
    paths = clip_output_paths(project_root, stem)
    for path in paths.values():
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass
    _prune_empty_processing_dirs(Path(project_root), paths["raw"].parent)


def remove_clip_data_outputs(project_root: str | Path, stem: str) -> None:
    paths = clip_output_paths(project_root, stem)
    for key in ("raw_data", "processed_data"):
        try:
            paths[key].unlink(missing_ok=True)
        except OSError:
            pass
    _prune_empty_processing_dirs(Path(project_root), paths["raw"].parent)


def remove_clip_file(root: Path, clip: dict[str, Any]) -> None:
    clip_rel = clip.get("clip_rel")
    if not isinstance(clip_rel, str) or not clip_rel:
        return
    clip_path = _resolve_path(root, clip_rel)
    try:
        clip_path.unlink(missing_ok=True)
    except OSError:
        pass
    _prune_empty_processing_dirs(root, clip_path.parent)


def remove_annotated_output(root: Path, clip: dict[str, Any]) -> None:
    stem = clip.get("stem")
    if not isinstance(stem, str) or not stem:
        return
    annotated = clip_output_paths(root, stem)["annotated"]
    try:
        annotated.unlink(missing_ok=True)
    except OSError:
        pass
    _prune_empty_processing_dirs(root, annotated.parent)


def remove_completed_clip_media(root: Path, clip: dict[str, Any]) -> None:
    remove_clip_file(root, clip)
    remove_annotated_output(root, clip)
    stem = clip.get("stem")
    if isinstance(stem, str) and stem:
        remove_clip_data_outputs(root, stem)


def annotation_paths(project_root: str | Path, half: int) -> tuple[Path, Path]:
    directory = Path(project_root) / "output" / "annotation" / HALF_NAMES[half]
    return directory / "raw_coordinates.json", directory / "metadata.json"


def processed_ranges_ms(
    project_root: str | Path,
    half: int,
    *,
    duration_ms: int = 0,
    video_path: str | Path | None = None,
) -> list[tuple[int, int]]:
    if half not in HALF_NAMES:
        return []
    root = Path(project_root)
    manifest = load_manifest(root)
    halves = manifest.get("halves")
    entry = halves.get(HALF_NAMES[half]) if isinstance(halves, dict) else None
    if isinstance(entry, dict):
        source_candidates: list[Path] = []
        for key in ("source_path", "source_rel"):
            value = entry.get(key)
            if isinstance(value, str) and value:
                source_candidates.append(_resolve_path(root, value))
        if video_path is not None and source_candidates:
            current = Path(video_path).resolve()
            if not any(candidate.resolve() == current for candidate in source_candidates):
                return []
        try:
            source_start = float(entry.get("source_start", 0.0))
        except (TypeError, ValueError):
            source_start = 0.0
        if not math.isfinite(source_start):
            source_start = 0.0
        ranges: list[tuple[int, int]] = []
        clips = entry.get("clips")
        if isinstance(clips, list):
            for clip in clips:
                if not isinstance(clip, dict) or clip.get("status") != "completed":
                    continue
                try:
                    start = float(clip.get("start_seconds"))
                    end = float(clip.get("end_seconds"))
                except (TypeError, ValueError):
                    continue
                if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
                    continue
                start_ms = max(0, int(round((start - source_start) * 1000.0)))
                end_ms = max(0, int(round((end - source_start) * 1000.0)))
                if duration_ms > 0:
                    start_ms = min(start_ms, int(duration_ms))
                    end_ms = min(end_ms, int(duration_ms))
                if end_ms > start_ms:
                    ranges.append((start_ms, end_ms))
        ranges.sort()
        return ranges
    raw_target, metadata_target = annotation_paths(root, half)
    if not (raw_target.is_file() and metadata_target.is_file()):
        return []
    if video_path is not None:
        expected = discover_project_videos(root).get(half)
        if expected is not None and Path(video_path).resolve() != expected.resolve():
            return []
    if duration_ms > 0:
        return [(0, int(duration_ms))]
    return []


def _half_processing_complete(
    root: Path,
    half: int,
    video: Path,
    entry: Any,
    sampling_fps: int | None,
    clip_seconds: float | None,
) -> bool:
    if entry is None:
        raw_target, metadata_target = annotation_paths(root, half)
        return raw_target.is_file() and metadata_target.is_file()
    if not isinstance(entry, dict):
        return False
    source = video.resolve()
    try:
        fingerprint = source_fingerprint(source)
    except OSError:
        return False
    if entry.get("fingerprint") != fingerprint:
        return False
    if str(entry.get("source_rel")) != _relative_path(root, source):
        return False
    if str(entry.get("source_video")) != source.name:
        return False
    if entry.get("pipeline_mode") != PIPELINE_MODE:
        return False
    try:
        native_fps = float(entry.get("native_fps"))
    except (TypeError, ValueError):
        return False
    if not math.isfinite(native_fps) or native_fps <= 0:
        return False
    if sampling_fps is not None:
        try:
            recorded_fps = int(entry.get("sampling_fps"))
        except (TypeError, ValueError):
            return False
        if recorded_fps != effective_sampling_fps(native_fps, sampling_fps):
            return False
    if clip_seconds is not None:
        try:
            recorded_clip_seconds = float(entry.get("clip_seconds"))
        except (TypeError, ValueError):
            return False
        if (
            not math.isfinite(recorded_clip_seconds)
            or abs(recorded_clip_seconds - clip_seconds) > 1e-6
        ):
            return False
    clips = entry.get("clips")
    if not isinstance(clips, list) or not clips:
        return False
    return all(isinstance(clip, dict) and clip.get("status") == "completed" for clip in clips)


def is_match_fully_processed(
    project_root: str | Path,
    *,
    sampling_fps: int | None = None,
    clip_seconds: float | None = None,
) -> bool:
    root = Path(project_root)
    if not is_structured_project_root(root):
        return False
    videos = discover_project_videos(root)
    if not videos:
        return False
    manifest = load_manifest(root)
    halves = manifest.get("halves") if manifest.get("version") == LIVE_MANIFEST_VERSION else {}
    entries = halves if isinstance(halves, dict) else {}
    for half in sorted(videos):
        if half not in (1, 2):
            return False
        if not _half_processing_complete(
            root,
            half,
            videos[half],
            entries.get(HALF_NAMES[half]),
            sampling_fps,
            clip_seconds,
        ):
            return False
    return True


def load_manifest(project_root: str | Path) -> dict[str, Any]:
    path = manifest_path(project_root)
    if not path.is_file():
        return {}
    raw: Any = None
    for attempt in range(3):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            break
        except FileNotFoundError:
            return {}
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            if attempt == 2:
                return {}
            time.sleep(0.01)
    return raw if isinstance(raw, dict) else {}


def write_manifest(project_root: str | Path, manifest: dict[str, Any]) -> None:
    path = manifest_path(project_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n"
    handle, temp_name = tempfile.mkstemp(prefix=".live_manifest.", suffix=".tmp", dir=path.parent)
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as writer:
            writer.write(payload)
        os.replace(temp_path, path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise


def _relative_path(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path.resolve())


def _resolve_path(root: Path, value: str) -> Path:
    path = Path(value)
    return path if path.is_absolute() else root / path


def _run_capture(command: list[Any]) -> str:
    try:
        completed = subprocess.run(
            [str(item) for item in command],
            check=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            creationflags=_background_creationflags(),
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise LiveProcessingError(str(detail).strip()) from exc
    return completed.stdout


def _run_ffmpeg(command: list[Any]) -> None:
    try:
        subprocess.run(
            [str(item) for item in command],
            check=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            creationflags=_background_creationflags(),
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise LiveProcessingError(str(detail).strip()) from exc


def ensure_clip_file(
    source: Path,
    clip_path: Path,
    start: float,
    end: float,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    probe_duration_fn: Callable[[str | Path], float] | None = None,
    run_ffmpeg_fn: Callable[[list[Any]], None] | None = None,
) -> None:
    duration_fn = probe_duration_fn or (lambda path: probe_duration(path, ffprobe))
    runner = run_ffmpeg_fn or _run_ffmpeg
    clip_path.parent.mkdir(parents=True, exist_ok=True)
    fresh = False
    if clip_path.is_file() and clip_path.stat().st_size > 0:
        try:
            fresh = abs(duration_fn(clip_path) - (end - start)) <= 0.5
        except LiveProcessingError:
            fresh = False
    if fresh:
        return
    temporary = clip_path.with_name(f"{clip_path.stem}.prep{clip_path.suffix}")
    try:
        runner(
            [
                ffmpeg,
                "-v",
                "error",
                "-y",
                "-ss",
                f"{start + CLIP_SEEK_OFFSET:.3f}",
                "-i",
                str(source),
                "-t",
                f"{end - start:.3f}",
                "-c",
                "copy",
                str(temporary),
            ]
        )
        os.replace(temporary, clip_path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _cleanup_stale_clip_files(clip_dir: Path, current_names: set[str]) -> None:
    if not clip_dir.is_dir():
        return
    for stale in clip_dir.iterdir():
        if (
            stale.is_file()
            and stale.suffix.lower() in PROJECT_VIDEO_SUFFIXES
            and stale.name not in current_names
        ):
            try:
                stale.unlink()
            except OSError:
                pass
    _prune_empty_clip_dirs(clip_dir)


def split_half_clips(
    source: Path,
    clip_dir: Path,
    prefix: str,
    clip_seconds: float,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    probe_duration_fn: Callable[[str | Path], float] | None = None,
    keyframe_times_fn: Callable[[str | Path], list[float]] | None = None,
    run_ffmpeg_fn: Callable[[list[Any]], None] | None = None,
    skip_names: set[str] | None = None,
    duration: float | None = None,
    create_clips: bool = True,
) -> list[ClipSpec]:
    duration_fn = probe_duration_fn or (lambda path: probe_duration(path, ffprobe))
    keyframes_fn = keyframe_times_fn or (lambda path: keyframe_times(path, ffprobe))
    runner = run_ffmpeg_fn or _run_ffmpeg
    duration_value = duration_fn(source) if duration is None else float(duration)
    boundaries = clip_boundaries_with(duration_value, keyframes_fn(source), clip_seconds)
    if create_clips:
        clip_dir.mkdir(parents=True, exist_ok=True)
    skipped = skip_names or set()
    clips: list[ClipSpec] = []
    for index in range(len(boundaries) - 1):
        start, end = boundaries[index], boundaries[index + 1]
        if end - start <= 0.05:
            continue
        clip_path = clip_dir / f"{prefix}_{index:03d}.mp4"
        if create_clips and clip_path.name not in skipped:
            ensure_clip_file(
                source,
                clip_path,
                start,
                end,
                ffmpeg=ffmpeg,
                ffprobe=ffprobe,
                probe_duration_fn=duration_fn,
                run_ffmpeg_fn=runner,
            )
        clips.append(ClipSpec(path=clip_path, start=start, end=end))
    current_names = {clip.name for clip in clips}
    _cleanup_stale_clip_files(clip_dir, current_names)
    return clips


def _clip_output_signature(project_root: str | Path, stem: str) -> dict[str, list[int]] | None:
    paths = clip_output_paths(project_root, stem)
    signature: dict[str, list[int]] = {}
    for key in ("raw", "metadata"):
        try:
            stat = paths[key].stat()
        except OSError:
            return None
        if stat.st_size <= 0:
            return None
        signature[key] = [int(stat.st_size), int(stat.st_mtime_ns)]
    return signature


def _clip_specs_from_previous(
    root: Path,
    half_name: str,
    previous: dict[str, Any],
) -> list[ClipSpec] | None:
    entries = previous.get("clips")
    if not isinstance(entries, list) or not entries:
        return None
    specs: list[ClipSpec] = []
    for entry in entries:
        if not isinstance(entry, dict):
            return None
        name = entry.get("name")
        if not isinstance(name, str) or not name:
            return None
        clip_rel = entry.get("clip_rel")
        if isinstance(clip_rel, str) and clip_rel:
            clip_path = _resolve_path(root, clip_rel)
        else:
            clip_path = processing_dir(root) / half_name / "clips" / name
        if clip_path.name != name:
            return None
        try:
            start = float(entry.get("start_seconds"))
            end = float(entry.get("end_seconds"))
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(start) and math.isfinite(end)) or end <= start:
            return None
        specs.append(ClipSpec(path=clip_path, start=start, end=end))
    return specs


def _reusable_half_setup(
    root: Path,
    half_name: str,
    previous: Any,
    source: Path,
    fingerprint: dict[str, Any],
    config: PipelineConfig,
) -> tuple[float, float, float, list[ClipSpec]] | None:
    if not isinstance(previous, dict):
        return None
    if previous.get("fingerprint") != fingerprint:
        return None
    if str(previous.get("source_rel")) != _relative_path(root, source):
        return None
    if str(previous.get("source_video")) != source.name:
        return None
    if previous.get("pipeline_mode") != PIPELINE_MODE:
        return None
    try:
        duration = float(previous.get("duration"))
        native_fps = float(previous.get("native_fps"))
        source_start = float(previous.get("source_start", 0.0))
        recorded_clip_seconds = float(previous.get("clip_seconds"))
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(value) for value in (duration, native_fps, source_start)):
        return None
    if duration <= 0 or native_fps <= 0:
        return None
    if abs(recorded_clip_seconds - config.clip_seconds) > 1e-6:
        return None
    sampling_fps = effective_sampling_fps(native_fps, config.sampling_fps)
    if previous.get("sampling_fps") != sampling_fps:
        return None
    clips = _clip_specs_from_previous(root, half_name, previous)
    if clips is None:
        return None
    return duration, native_fps, source_start, clips


def _prepare_clip_entry(
    root: Path,
    source: Path,
    config: PipelineConfig,
    clip_entry: dict[str, Any],
) -> None:
    clip_path = _resolve_path(root, str(clip_entry.get("clip_rel", "")))
    ensure_clip_file(
        source,
        clip_path,
        float(clip_entry["start_seconds"]),
        float(clip_entry["end_seconds"]),
        ffmpeg=config.ffmpeg,
        ffprobe=config.ffprobe,
    )


def verify_clip_output(
    project_root: str | Path,
    half_info: dict[str, Any],
    clip_entry: dict[str, Any],
) -> tuple[bool, str, int]:
    stem = str(clip_entry.get("stem", ""))
    if not stem:
        return False, "Missing clip stem", 0
    paths = clip_output_paths(project_root, stem)
    for key in ("raw", "metadata"):
        path = paths[key]
        if not path.is_file() or path.stat().st_size <= 0:
            return False, f"Missing output {path.name}", 0
    try:
        with paths["raw"].open("r", encoding="utf-8") as reader:
            raw = json.load(reader)
        with paths["metadata"].open("r", encoding="utf-8") as reader:
            metadata = json.load(reader)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"Cannot read clip outputs: {exc}", 0
    if not isinstance(raw, dict):
        return False, "Raw coordinates must be a JSON object", 0
    if not isinstance(metadata, dict):
        return False, "Clip metadata must be a JSON object", 0
    native_fps = half_info.get("native_fps")
    duration = half_info.get("duration")
    if (
        isinstance(native_fps, bool)
        or not isinstance(native_fps, (int, float))
        or not math.isfinite(native_fps)
        or native_fps <= 0
    ):
        return False, "Invalid native fps", 0
    try:
        clip_fps = float(metadata.get("fps"))
    except (TypeError, ValueError):
        return False, "Clip metadata has invalid fps", 0
    if not math.isfinite(clip_fps) or clip_fps <= 0:
        return False, "Clip metadata has invalid fps", 0
    native_fps = float(native_fps)
    skip = max(1, int(native_fps // clip_fps))
    offset = clip_entry.get("source_frame_start")
    start = clip_entry.get("start_seconds")
    end = clip_entry.get("end_seconds")
    if (
        isinstance(offset, bool)
        or not isinstance(offset, int)
        or offset < 0
        or isinstance(start, bool)
        or not isinstance(start, (int, float))
        or isinstance(end, bool)
        or not isinstance(end, (int, float))
        or isinstance(duration, bool)
        or not isinstance(duration, (int, float))
    ):
        return False, "Clip geometry is invalid", 0
    total_limit = int(math.ceil(float(duration) * native_fps)) + int(native_fps) + 4
    span_limit = (
        offset + int(math.ceil((float(end) - float(start)) * native_fps)) + int(native_fps) + 4
    )
    valid_frames = 0
    for raw_key, frame_obj in raw.items():
        try:
            sample_index = int(str(raw_key).strip())
        except (TypeError, ValueError):
            return False, f"Invalid sampled frame key {raw_key!r}", 0
        if sample_index < 0 or not isinstance(frame_obj, dict):
            return False, f"Invalid frame entry {raw_key!r}", 0
        frame_index = offset + sample_index * skip
        if frame_index < offset or frame_index > span_limit or frame_index >= total_limit:
            return False, f"Mapped frame {frame_index} is outside the clip span", 0
        valid_frames += 1
    if valid_frames == 0:
        return False, "Clip output contains no frames", 0
    return True, "", valid_frames


def merge_completed_clips(
    project_root: str | Path,
    half_info: dict[str, Any],
) -> tuple[int, Path, Path]:
    root = Path(project_root)
    half = int(half_info["half"])
    raw_target, metadata_target = annotation_paths(root, half)
    raw_target.parent.mkdir(parents=True, exist_ok=True)
    source = _resolve_path(root, str(half_info.get("source_rel") or half_info.get("source_path")))
    native_fps = float(half_info["native_fps"])
    sampling_fps = float(half_info.get("sampling_fps", native_fps))
    completed = [
        clip
        for clip in half_info.get("clips", [])
        if isinstance(clip, dict) and clip.get("status") == "completed"
    ]
    completed.sort(key=lambda item: (int(item.get("source_frame_start", 0)), str(item.get("stem"))))
    offsets = [int(clip.get("source_frame_start", 0)) for clip in completed]
    raw_temp = raw_target.with_name(raw_target.name + ".tmp")
    metadata_temp = metadata_target.with_name(metadata_target.name + ".tmp")
    team_mapping: dict[str, Any] = {}
    tracking = None
    teams = None
    clip_records: list[dict[str, Any]] = []
    total_frames = 0
    last_frame = -1
    try:
        with raw_temp.open("w", encoding="utf-8") as writer:
            writer.write("{")
            first_frame = True
            for index, clip in enumerate(completed):
                stem = str(clip.get("stem"))
                paths = clip_output_paths(root, stem)
                with paths["raw"].open("r", encoding="utf-8") as reader:
                    clip_raw = json.load(reader)
                with paths["metadata"].open("r", encoding="utf-8") as reader:
                    clip_metadata = json.load(reader)
                if not isinstance(clip_raw, dict) or not isinstance(clip_metadata, dict):
                    raise LiveProcessingError(f"Invalid clip output for {stem}")
                try:
                    clip_fps = float(clip_metadata.get("fps"))
                except (TypeError, ValueError):
                    clip_fps = sampling_fps
                if not math.isfinite(clip_fps) or clip_fps <= 0:
                    clip_fps = sampling_fps
                skip = max(1, int(native_fps // clip_fps))
                offset = offsets[index]
                next_offset = offsets[index + 1] if index + 1 < len(offsets) else None
                limit = next_offset if next_offset is not None and next_offset > offset else None
                frames: list[tuple[int, dict[str, Any]]] = []
                for raw_key, frame_obj in clip_raw.items():
                    try:
                        sample_index = int(str(raw_key).strip())
                    except (TypeError, ValueError):
                        continue
                    if sample_index < 0 or not isinstance(frame_obj, dict):
                        continue
                    frame_index = offset + sample_index * skip
                    if limit is not None and frame_index >= limit:
                        continue
                    frames.append((frame_index, frame_obj))
                frames.sort(key=lambda item: item[0])
                written = 0
                for frame_index, frame_obj in frames:
                    if frame_index <= last_frame:
                        continue
                    frame_obj["Time"] = format_time_text(frame_index, native_fps)
                    if not first_frame:
                        writer.write(",")
                    first_frame = False
                    writer.write(json.dumps(str(frame_index)))
                    writer.write(":")
                    writer.write(json.dumps(frame_obj, default=float, separators=(",", ":")))
                    last_frame = frame_index
                    written += 1
                total_frames += written
                mapping = clip_metadata.get("team_mapping")
                if isinstance(mapping, dict):
                    team_mapping.update({str(key): value for key, value in mapping.items()})
                if tracking is None:
                    tracking = clip_metadata.get("tracking")
                if teams is None:
                    teams = clip_metadata.get("teams")
                clip_records.append(
                    {
                        "clip": str(clip.get("name", "")),
                        "stem": stem,
                        "start_seconds": clip.get("start_seconds"),
                        "end_seconds": clip.get("end_seconds"),
                        "source_frame_start": offset,
                        "sampling_fps": fps_json_value(clip_fps),
                        "frame_skip": skip,
                        "frames": written,
                        "status": "completed",
                    }
                )
            writer.write("}")
        metadata = {
            "fps": fps_json_value(native_fps),
            "sampling_fps": fps_json_value(sampling_fps),
            "frame_indexing": "native",
            "half": HALF_NAMES[half],
            "source_video": source.name,
            "source_path": str(source),
            "team_mapping": team_mapping,
            "tracking": tracking,
            "teams": teams,
            "live_processing": True,
            "clips": clip_records,
        }
        with metadata_temp.open("w", encoding="utf-8", newline="\n") as writer:
            json.dump(metadata, writer, default=str, indent=2)
            writer.write("\n")
        os.replace(raw_temp, raw_target)
        os.replace(metadata_temp, metadata_target)
    except Exception:
        raw_temp.unlink(missing_ok=True)
        metadata_temp.unlink(missing_ok=True)
        raise
    return total_frames, raw_target, metadata_target


def _half_matches_manifest(
    half_entry: Any,
    fingerprint: dict[str, Any],
    native_fps: float,
    source_start: float,
    sampling_fps: int,
    config: PipelineConfig,
) -> bool:
    if not isinstance(half_entry, dict):
        return False
    if half_entry.get("fingerprint") != fingerprint:
        return False
    try:
        if abs(float(half_entry.get("native_fps")) - native_fps) > 1e-4:
            return False
        if abs(float(half_entry.get("source_start")) - source_start) > 1e-4:
            return False
        if abs(float(half_entry.get("clip_seconds")) - config.clip_seconds) > 1e-6:
            return False
    except (TypeError, ValueError):
        return False
    if half_entry.get("sampling_fps") != sampling_fps:
        return False
    if half_entry.get("pipeline_mode") != PIPELINE_MODE:
        return False
    return True


def _build_half_entry(
    root: Path,
    half: int,
    source: Path,
    fingerprint: dict[str, Any],
    duration: float,
    native_fps: float,
    source_start: float,
    clips: list[ClipSpec],
    previous: Any,
    config: PipelineConfig,
) -> tuple[dict[str, Any], bool]:
    sampling_fps = effective_sampling_fps(native_fps, config.sampling_fps)
    reusable = (
        _half_matches_manifest(
            previous, fingerprint, native_fps, source_start, sampling_fps, config
        )
        and isinstance(previous, dict)
        and str(previous.get("source_rel")) == _relative_path(root, source)
        and str(previous.get("source_video")) == source.name
    )
    previous_clips: dict[str, dict[str, Any]] = {}
    if reusable and isinstance(previous.get("clips"), list):
        for entry in previous["clips"]:
            if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                previous_clips[entry["name"]] = entry
    boundaries_match = reusable and len(previous_clips) == len(clips)
    if boundaries_match:
        for clip in clips:
            offset = clip_source_frame(clip.start, source_start, native_fps)
            old = previous_clips.get(clip.name)
            if old is None:
                boundaries_match = False
                break
            try:
                same_start = abs(float(old.get("start_seconds", -1)) - clip.start) <= 1e-6
                same_end = abs(float(old.get("end_seconds", -1)) - clip.end) <= 1e-6
                same_offset = int(old.get("source_frame_start", -1)) == offset
            except (TypeError, ValueError):
                same_start = same_end = same_offset = False
            if not (same_start and same_end and same_offset):
                boundaries_match = False
                break
    if not boundaries_match:
        for clip in clips:
            remove_clip_outputs(root, clip.stem)
        for old in previous_clips.values():
            stem = old.get("stem")
            if isinstance(stem, str):
                remove_clip_outputs(root, stem)
    clip_entries: list[dict[str, Any]] = []
    for index, clip in enumerate(clips):
        offset = clip_source_frame(clip.start, source_start, native_fps)
        old = previous_clips.get(clip.name) if boundaries_match else None
        entry = {
            "index": index,
            "name": clip.name,
            "stem": clip.stem,
            "clip_rel": _relative_path(root, clip.path),
            "start_seconds": clip.start,
            "end_seconds": clip.end,
            "source_frame_start": offset,
            "status": "pending",
            "frames": 0,
        }
        if (
            old is not None
            and old.get("status") not in CLIP_DONE_STATUSES
            and old.get("clip_prepared") is True
        ):
            entry["clip_prepared"] = True
        clip_entries.append(entry)
        if old is not None and old.get("status") in CLIP_DONE_STATUSES:
            cached_signature = old.get("output_signature")
            current_signature = _clip_output_signature(root, entry["stem"])
            cached_frames = old.get("frames")
            if (
                isinstance(cached_signature, dict)
                and cached_signature == current_signature
                and isinstance(cached_frames, int)
                and cached_frames > 0
            ):
                entry["status"] = str(old.get("status"))
                entry["frames"] = cached_frames
                entry["output_signature"] = current_signature
                remove_completed_clip_media(root, entry)
                continue
            info = {
                "native_fps": native_fps,
                "duration": duration,
            }
            valid, _reason, frames = verify_clip_output(root, info, entry)
            if valid:
                entry["status"] = str(old.get("status"))
                entry["frames"] = frames
                entry["output_signature"] = _clip_output_signature(root, entry["stem"])
                remove_completed_clip_media(root, entry)
                continue
        elif old is not None:
            info = {
                "native_fps": native_fps,
                "duration": duration,
            }
            valid, _reason, frames = verify_clip_output(root, info, entry)
            if valid:
                entry["status"] = "ready"
                entry["frames"] = frames
                entry["output_signature"] = _clip_output_signature(root, entry["stem"])
                entry.pop("clip_prepared", None)
                remove_completed_clip_media(root, entry)
                continue
        remove_clip_outputs(root, clip.stem)
    half_entry = {
        "half": half,
        "half_name": HALF_NAMES[half],
        "source_video": source.name,
        "source_rel": _relative_path(root, source),
        "source_path": str(source),
        "fingerprint": fingerprint,
        "duration": duration,
        "native_fps": native_fps,
        "source_start": source_start,
        "sampling_fps": sampling_fps,
        "clip_seconds": config.clip_seconds,
        "pipeline_mode": PIPELINE_MODE,
        "clips": clip_entries,
    }
    return half_entry, not boundaries_match


CLIP_DONE_STATUSES = ("completed", "ready")


def _clip_sort_key(clip: dict[str, Any]) -> tuple[float, int, int]:
    try:
        start = float(clip.get("start_seconds", 0.0))
    except (TypeError, ValueError):
        start = 0.0
    if not math.isfinite(start):
        start = 0.0
    try:
        source_frame = int(clip.get("source_frame_start", 0))
    except (TypeError, ValueError):
        source_frame = 0
    try:
        index = int(clip.get("index", 0))
    except (TypeError, ValueError):
        index = 0
    return (start, source_frame, index)


def _ordered_half_clips(half_entry: dict[str, Any]) -> list[dict[str, Any]]:
    clips = [clip for clip in half_entry.get("clips", []) if isinstance(clip, dict)]
    return sorted(clips, key=_clip_sort_key)


def _promote_ready_clips(half_entry: dict[str, Any]) -> list[dict[str, Any]]:
    promoted: list[dict[str, Any]] = []
    for clip in _ordered_half_clips(half_entry):
        status = clip.get("status")
        if status == "completed":
            continue
        if status == "ready":
            clip["status"] = "completed"
            promoted.append(clip)
            continue
        break
    return promoted


def _pending_clips_for_half(half_entry: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        clip
        for clip in half_entry.get("clips", [])
        if isinstance(clip, dict) and clip.get("status") not in CLIP_DONE_STATUSES
    ]


def _canonical_annotations_current(root: Path, half_entry: dict[str, Any]) -> bool:
    try:
        half = int(half_entry["half"])
    except (KeyError, TypeError, ValueError):
        return False
    if half not in (1, 2):
        return False
    raw_target, metadata_target = annotation_paths(root, half)
    try:
        raw_stat = raw_target.stat()
        if raw_stat.st_size <= 0:
            return False
        metadata = json.loads(metadata_target.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return False
    if not isinstance(metadata, dict) or metadata.get("live_processing") is not True:
        return False
    if metadata.get("half") != HALF_NAMES[half]:
        return False
    records = metadata.get("clips")
    if not isinstance(records, list):
        return False
    completed = sorted(
        (
            clip
            for clip in half_entry.get("clips", [])
            if isinstance(clip, dict) and clip.get("status") == "completed"
        ),
        key=_clip_sort_key,
    )
    if not completed or len(records) != len(completed):
        return False
    latest_clip_mtime = 0
    for record, clip in zip(records, completed, strict=True):
        if not isinstance(record, dict):
            return False
        if str(record.get("stem")) != str(clip.get("stem")):
            return False
        if record.get("status") != "completed":
            return False
        try:
            same_span = (
                abs(float(record.get("start_seconds")) - float(clip.get("start_seconds"))) <= 1e-6
                and abs(float(record.get("end_seconds")) - float(clip.get("end_seconds"))) <= 1e-6
            )
            same_offset = int(record.get("source_frame_start")) == int(
                clip.get("source_frame_start")
            )
        except (TypeError, ValueError):
            return False
        if not (same_span and same_offset):
            return False
        paths = clip_output_paths(root, str(clip.get("stem")))
        try:
            latest_clip_mtime = max(
                latest_clip_mtime,
                paths["raw"].stat().st_mtime_ns,
                paths["metadata"].stat().st_mtime_ns,
            )
        except OSError:
            return False
    return raw_stat.st_mtime_ns + 1_000_000 >= latest_clip_mtime


def _merge_and_notify(
    root: Path,
    half_entry: dict[str, Any],
    on_annotations_updated: Callable[[int, str], None] | None,
) -> None:
    if _canonical_annotations_current(root, half_entry):
        raw_path = annotation_paths(root, int(half_entry["half"]))[0]
    else:
        _total, raw_path, _metadata = merge_completed_clips(root, half_entry)
    if on_annotations_updated is not None:
        on_annotations_updated(int(half_entry["half"]), str(raw_path))


def _phase_worker_limit(
    phase_clips: list[tuple[int, dict[str, Any]]],
    prepared_halves: dict[int, dict[str, Any]],
    video_sizes: dict[int, tuple[int, int] | None],
    requested: int,
) -> int:
    requested = max(1, min(MAX_PIPELINE_WORKERS, int(requested)))
    if requested <= 1 or len(phase_clips) <= 1:
        return 1
    total_gb = _total_physical_memory_gb()
    budget_gb = _pipeline_memory_budget_gb(total_gb, _available_physical_memory_gb())
    if total_gb is None or total_gb <= 0:
        return min(requested, len(phase_clips))
    max_clip_bytes = 0
    for half, clip in phase_clips:
        entry = prepared_halves.get(half, {})
        try:
            native_fps = float(entry.get("native_fps") or 30.0)
        except (TypeError, ValueError):
            native_fps = 30.0
        try:
            duration = max(0.0, float(clip["end_seconds"]) - float(clip["start_seconds"]))
        except (KeyError, TypeError, ValueError):
            duration = 0.0
        frames = max(1, int(math.ceil(duration * max(1.0, native_fps))))
        width, height = video_sizes.get(half) or (1920, 1080)
        max_clip_bytes = max(max_clip_bytes, frames * int(width) * int(height) * 3)
    per_worker_gb = max_clip_bytes / (1024.0**3) + PIPELINE_WORKER_OVERHEAD_GB
    if budget_gb <= 0:
        return 1
    allowed = max(1, int(budget_gb // per_worker_gb))
    return max(1, min(requested, allowed, len(phase_clips)))


def process_live_project(
    project_root: str | Path,
    active_half: int = 1,
    *,
    config: PipelineConfig | None = None,
    on_progress: Callable[[str], None] | None = None,
    on_annotations_updated: Callable[[int, str], None] | None = None,
    on_rate: Callable[[float], None] | None = None,
    on_eta: Callable[[float], None] | None = None,
    cancel_event: threading.Event | None = None,
    process_slot: ProcessSlot | None = None,
    playback_active: Callable[[], bool] | None = None,
) -> LiveProcessingResult:
    root = Path(project_root).resolve()
    cfg = config or PipelineConfig.from_environment()
    progress = on_progress or (lambda _message: None)
    cancel = cancel_event or threading.Event()
    slot = process_slot or ProcessSlot()
    errors: list[str] = []
    skipped_halves: list[str] = []
    completed_this_run = 0
    reused_clips = 0
    failed_clips = 0
    deferred_merges: dict[int, dict[str, Any]] = {}
    deferred_checks: list[tuple[int, dict[str, Any]]] = []
    completed_stems: set[str] = set()
    failed_stems: set[str] = set()

    def is_playback_active() -> bool:
        return playback_active is not None and bool(playback_active())

    def merge_or_defer(half_entry: dict[str, Any]) -> None:
        half = int(half_entry["half"])
        if is_playback_active():
            deferred_merges[half] = half_entry
            return
        deferred_merges.pop(half, None)
        _merge_and_notify(root, half_entry, on_annotations_updated)

    def flush_deferred_merges(*, force: bool = False) -> None:
        if not deferred_merges:
            return
        if not force and is_playback_active():
            return
        for half in list(deferred_merges):
            entry = deferred_merges.pop(half)
            _merge_and_notify(root, entry, on_annotations_updated)

    def cleanup_completed_clip_files() -> None:
        for prepared in prepared_halves.values():
            for entry in prepared.get("clips", []):
                if isinstance(entry, dict) and entry.get("status") in CLIP_DONE_STATUSES:
                    remove_completed_clip_media(root, entry)
        for half_name in HALF_NAMES.values():
            clip_dir = processing_dir(root) / half_name / "clips"
            _prune_empty_processing_dirs(root, clip_dir)
            _prune_empty_processing_dirs(root, clip_dir.parent)
        _prune_empty_processing_dirs(root, outputs_dir(root))
        _prune_empty_processing_dirs(root, processing_dir(root))

    def complete_clip(half: int, clip: dict[str, Any]) -> None:
        nonlocal completed_this_run, failed_clips
        stem = str(clip["stem"])
        if stem in completed_stems or stem in failed_stems:
            return
        valid, reason, frames = verify_clip_output(root, prepared_halves[half], clip)
        if valid:
            clip["status"] = "ready"
            clip["frames"] = frames
            clip["output_signature"] = _clip_output_signature(root, stem)
            clip.pop("clip_prepared", None)
            completed_stems.add(stem)
            completed_this_run += 1
            remove_completed_clip_media(root, clip)
            promoted = _promote_ready_clips(prepared_halves[half])
            write_manifest(root, manifest)
            if promoted:
                for promoted_clip in promoted:
                    progress(
                        f"Half {half}: {promoted_clip['name']} complete "
                        f"({promoted_clip.get('frames', 0)} frames)."
                    )
                merge_or_defer(prepared_halves[half])
            else:
                progress(f"Half {half}: {clip['name']} processed; waiting for earlier clips.")
        else:
            clip["status"] = "failed"
            clip["frames"] = 0
            clip.pop("output_signature", None)
            clip.pop("clip_prepared", None)
            failed_stems.add(stem)
            failed_clips += 1
            write_manifest(root, manifest)
            progress(f"Half {half}: {clip['name']} failed verification: {reason}")

    def defer_or_complete_clip(half: int, clip: dict[str, Any]) -> None:
        stem = str(clip["stem"])
        if stem in completed_stems or stem in failed_stems:
            return
        if is_playback_active():
            if all(queued["stem"] != clip["stem"] for _half, queued in deferred_checks):
                deferred_checks.append((half, clip))
            return
        complete_clip(half, clip)

    def flush_deferred_checks(*, force: bool = False) -> None:
        if not deferred_checks:
            return
        if not force and is_playback_active():
            return
        pending = list(deferred_checks)
        deferred_checks.clear()
        for half, clip in pending:
            complete_clip(half, clip)

    if not is_structured_project_root(root):
        raise LiveProcessingError(
            "Live processing requires a structured match folder with input/ and output/."
        )
    videos = discover_project_videos(root)
    if not videos:
        raise LiveProcessingError(
            "No identifiable half videos found in input/videos (expected one first-half and "
            "one second-half video)."
        )
    if not cfg.script_path.is_file():
        raise LiveProcessingError(
            f"Pipeline script not found: {cfg.script_path}. "
            "Set FOOTBALL_PIPELINE_REPO or FOOTBALL_PIPELINE_SCRIPT."
        )
    if not cfg.python_executable.is_file():
        raise LiveProcessingError(
            f"Pipeline Python executable not found: {cfg.python_executable}. "
            "Set FOOTBALL_PIPELINE_PYTHON."
        )
    manifest = load_manifest(root)
    if manifest.get("version") != LIVE_MANIFEST_VERSION:
        manifest = {"version": LIVE_MANIFEST_VERSION, "halves": {}}
    halves = manifest.setdefault("halves", {})
    if not isinstance(halves, dict):
        halves = {}
        manifest["halves"] = halves
    order = [active_half] + [half for half in sorted(videos) if half != active_half]
    prepared_halves: dict[int, dict[str, Any]] = {}
    video_sizes: dict[int, tuple[int, int] | None] = {}
    pending_order: list[tuple[int, dict[str, Any]]] = []
    for half in order:
        if half not in (1, 2) or half not in videos:
            continue
        source = videos[half].resolve()
        if not source.is_file():
            errors.append(f"Half {half} video not found: {source}")
            continue
        half_name = HALF_NAMES[half]
        raw_target, metadata_target = annotation_paths(root, half)
        previous = halves.get(half_name)
        if previous is None and raw_target.is_file() and metadata_target.is_file():
            skipped_halves.append(half_name)
            progress(f"Half {half}: existing annotations found; skipping live processing.")
            continue
        progress(f"Preparing half {half} clips from {source.name}...")
        try:
            fingerprint = source_fingerprint(source)
            clip_dir = processing_dir(root) / half_name / "clips"
            reused_setup = _reusable_half_setup(root, half_name, previous, source, fingerprint, cfg)
            if reused_setup is not None:
                duration, native_fps, source_start, clips = reused_setup
                video_sizes[half] = None
                _cleanup_stale_clip_files(clip_dir, {clip.name for clip in clips})
            else:
                duration = probe_duration(source, cfg.ffprobe)
                native_fps = probe_fps(source, cfg.ffprobe)
                source_start = probe_start_time(source, cfg.ffprobe)
                video_sizes[half] = probe_video_size(source, cfg.ffprobe)
                skip_names: set[str] = set()
                sampling_fps = effective_sampling_fps(native_fps, cfg.sampling_fps)
                if (
                    isinstance(previous, dict)
                    and _half_matches_manifest(
                        previous, fingerprint, native_fps, source_start, sampling_fps, cfg
                    )
                    and str(previous.get("source_rel")) == _relative_path(root, source)
                    and str(previous.get("source_video")) == source.name
                ):
                    for old in previous.get("clips", []):
                        if (
                            isinstance(old, dict)
                            and old.get("status") in CLIP_DONE_STATUSES
                            and isinstance(old.get("name"), str)
                        ):
                            skip_names.add(old["name"])
                clips = split_half_clips(
                    source,
                    clip_dir,
                    half_name,
                    cfg.clip_seconds,
                    ffmpeg=cfg.ffmpeg,
                    ffprobe=cfg.ffprobe,
                    skip_names=skip_names,
                    duration=duration,
                    create_clips=False,
                )
            half_entry, boundaries_changed = _build_half_entry(
                root,
                half,
                source,
                fingerprint,
                duration,
                native_fps,
                source_start,
                clips,
                previous,
                cfg,
            )
            _promote_ready_clips(half_entry)
            if boundaries_changed and previous is not None:
                raw_target.unlink(missing_ok=True)
                metadata_target.unlink(missing_ok=True)
            halves[half_name] = half_entry
            prepared_halves[half] = half_entry
            write_manifest(root, manifest)
            half_clips = half_entry["clips"]
            pending_clips = _pending_clips_for_half(half_entry)
            pending_to_prepare: list[dict[str, Any]] = []
            for clip_entry in pending_clips:
                if clip_entry.get("clip_prepared") is True:
                    clip_path = _resolve_path(root, str(clip_entry.get("clip_rel", "")))
                    try:
                        if clip_path.is_file() and clip_path.stat().st_size > 0:
                            continue
                    except OSError:
                        pass
                pending_to_prepare.append(clip_entry)
            if pending_to_prepare:
                prepare = partial(_prepare_clip_entry, root, source, cfg)
                executor_workers = min(CLIP_PREPARE_WORKERS, len(pending_to_prepare))
                with ThreadPoolExecutor(max_workers=executor_workers) as executor:
                    list(executor.map(prepare, pending_to_prepare))
                for clip_entry in pending_to_prepare:
                    clip_entry["clip_prepared"] = True
                write_manifest(root, manifest)
            if pending_clips and video_sizes.get(half) is None:
                video_sizes[half] = probe_video_size(source, cfg.ffprobe)
            complete_count = sum(
                1 for clip in half_clips if clip.get("status") in CLIP_DONE_STATUSES
            )
            completed_count = sum(1 for clip in half_clips if clip.get("status") == "completed")
            pending_count = len(half_clips) - complete_count
            reused_clips += complete_count
            progress(
                f"Half {half}: {len(half_clips)} clip(s), {completed_count} completed, "
                f"{pending_count} pending."
            )
            if completed_count > 0:
                merge_or_defer(half_entry)
            elif previous is not None:
                raw_target.unlink(missing_ok=True)
                metadata_target.unlink(missing_ok=True)
            for clip in pending_clips:
                pending_order.append((half, clip))
        except LiveProcessingError as exc:
            errors.append(f"Half {half}: {exc}")
        except Exception as exc:
            errors.append(f"Half {half}: {exc}")
    if cancel.is_set():
        cleanup_completed_clip_files()
        write_manifest(root, manifest)
        flush_deferred_merges(force=True)
        return LiveProcessingResult(
            completed_clips=0,
            reused_clips=reused_clips,
            failed_clips=0,
            skipped_halves=tuple(skipped_halves),
            errors=tuple(errors),
            cancelled=True,
            message="Live processing cancelled; completed clips were checkpointed.",
        )
    if not pending_order:
        cleanup_completed_clip_files()
        write_manifest(root, manifest)
        flush_deferred_merges(force=True)
        if errors:
            message = "Live processing finished with errors: " + " | ".join(errors)
        elif reused_clips:
            message = f"All clips already processed ({reused_clips} clip(s) verified)."
        else:
            message = "No clips need processing."
        return LiveProcessingResult(
            completed_clips=0,
            reused_clips=reused_clips,
            failed_clips=0,
            skipped_halves=tuple(skipped_halves),
            errors=tuple(errors),
            message=message,
        )
    pending_groups: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for half, clip in pending_order:
        sampling_fps = int(prepared_halves[half].get("sampling_fps", cfg.sampling_fps))
        pending_groups.setdefault(sampling_fps, []).append((half, clip))
    phases: list[tuple[int, list[tuple[int, dict[str, Any]]]]] = []
    for sampling_fps, group_order in pending_groups.items():
        by_half: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for half, clip in group_order:
            by_half.setdefault(half, []).append((half, clip))
        for half_order in by_half.values():
            half_order.sort(key=lambda item: _clip_sort_key(item[1]))
            phases.append((sampling_fps, half_order))
    environment = os.environ.copy()
    environment["PYTHONIOENCODING"] = "utf-8"
    environment["PYTHONUNBUFFERED"] = "1"
    progress(f"Running reference pipeline on {len(pending_order)} clip(s)...")
    requested_workers = max(1, min(MAX_PIPELINE_WORKERS, int(cfg.workers)))
    max_phase_workers = max(
        _phase_worker_limit(phase_clips, prepared_halves, video_sizes, requested_workers)
        for _sampling_fps, phase_clips in phases
    )
    if max_phase_workers > 1:
        progress(f"Using up to {max_phase_workers} parallel pipeline workers.")
    last_progress_line = ""
    eta_durations: list[float] = []
    eta_finished_stems: set[str] = set()
    eta_has_estimate = False

    def emit_eta(worker_count: int) -> None:
        nonlocal eta_has_estimate
        if not eta_durations:
            return
        average_seconds = sum(eta_durations) / len(eta_durations)
        remaining_clips = max(0, len(pending_order) - len(eta_finished_stems))
        estimate = remaining_clips * average_seconds / max(1, int(worker_count))
        eta_has_estimate = True
        if on_eta is not None:
            on_eta(float(estimate))

    cancelled = False
    exit_codes: list[int] = []
    for sampling_fps, phase_clips in phases:
        if cancel.is_set():
            cancelled = True
            break
        worker_count = _phase_worker_limit(
            phase_clips, prepared_halves, video_sizes, requested_workers
        )
        shard_size = len(phase_clips) // worker_count
        remainder = len(phase_clips) % worker_count
        shards = []
        shard_start = 0
        for shard_index in range(worker_count):
            size = shard_size + (1 if shard_index < remainder else 0)
            if size <= 0:
                continue
            shards.append(phase_clips[shard_start : shard_start + size])
            shard_start += size
        for _half, clip in phase_clips:
            remove_clip_outputs(root, str(clip["stem"]))
        cpu_limit = pipeline_cpu_limit_percent()
        playback_cpu_limit = min(cpu_limit, pipeline_playback_cpu_limit_percent())
        cpu_job = _CpuLimitJob(cpu_limit)
        workers: list[dict[str, Any]] = []
        worker_rates: dict[int, float] = {}
        start_error: OSError | None = None
        for shard_index, shard in enumerate(shards):
            pending_paths = [
                str(_resolve_path(root, str(clip["clip_rel"]))) for _half, clip in shard
            ]
            command = [
                str(cfg.python_executable),
                str(PIPELINE_LAUNCHER_PATH),
                str(cfg.script_path),
                "--video_path",
                *pending_paths,
                "--fps",
                str(sampling_fps),
                "--no_tracking",
                "--no_teams",
                "--save_json",
                "--no_data_json",
                "--output_dir",
                str(outputs_dir(root)),
                "--skip_existing",
                "--no_video",
            ]
            lines: queue.Queue[str] = queue.Queue()
            worker_started_at = time.monotonic()
            try:
                process = subprocess.Popen(
                    command,
                    cwd=str(cfg.repo_root) if cfg.repo_root.is_dir() else None,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    env=environment,
                    creationflags=_background_creationflags(),
                )
            except OSError as exc:
                start_error = exc
                break
            slot.attach(process)
            cpu_job.assign(process)
            reader = _LineReader(process.stdout, lines)
            reader.start()
            workers.append(
                {
                    "index": shard_index,
                    "process": process,
                    "lines": lines,
                    "reader": reader,
                    "shard": shard,
                    "started_at": worker_started_at,
                }
            )
        if start_error is not None:
            slot.terminate()
            for worker in workers:
                process = worker["process"]
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                worker["reader"].join(timeout=2)
            cpu_job.close()
            for worker in workers:
                slot.detach(worker["process"])
            return LiveProcessingResult(
                reused_clips=reused_clips,
                failed_clips=len(pending_order),
                skipped_halves=tuple(skipped_halves),
                errors=tuple(errors + [f"Cannot start reference pipeline: {start_error}"]),
                message=f"Live processing failed to start: {start_error}",
            )

        clip_start_times: dict[str, float] = {}
        phase_worker_counts = {worker["index"]: len(worker["shard"]) for worker in workers}
        phase_worker_completed = {worker["index"]: 0 for worker in workers}
        phase_worker_started = {worker["index"]: worker["started_at"] for worker in workers}
        phase_worker_count = len(workers)
        phase_round_state = [1]

        def record_clip_timing(
            worker_index: int,
            stem: str,
            _clip_start_times: dict[str, float] = clip_start_times,
            _phase_worker_started: dict[int, float] = phase_worker_started,
            _phase_worker_completed: dict[int, int] = phase_worker_completed,
            _phase_worker_counts: dict[int, int] = phase_worker_counts,
            _phase_worker_count: int = phase_worker_count,
            _round_state: list[int] = phase_round_state,
        ) -> None:
            if stem in eta_finished_stems:
                return
            now = time.monotonic()
            started = _clip_start_times.pop(stem, None)
            if started is None:
                started = _phase_worker_started.get(worker_index, now)
            duration = max(0.0, now - started)
            eta_finished_stems.add(stem)
            eta_durations.append(duration)
            _phase_worker_completed[worker_index] = _phase_worker_completed.get(worker_index, 0) + 1
            current_round = _round_state[0]
            round_workers = [
                index for index, total in _phase_worker_counts.items() if total >= current_round
            ]
            round_complete = bool(round_workers) and all(
                _phase_worker_completed.get(index, 0) >= current_round for index in round_workers
            )
            if not eta_has_estimate or round_complete:
                emit_eta(_phase_worker_count)
            if round_complete:
                _round_state[0] = current_round + 1

        def handle_line(
            worker_index: int,
            line: str,
            shard: list[tuple[int, dict[str, Any]]],
            _worker_rates: dict[int, float] = worker_rates,
            _clip_start_times: dict[str, float] = clip_start_times,
        ) -> None:
            nonlocal last_progress_line
            stripped = line.strip()
            if not stripped:
                return
            if stripped.startswith(PIPELINE_CLIP_START_MARKER):
                parts = stripped.split(maxsplit=2)
                if len(parts) >= 3:
                    try:
                        marker_time = float(parts[1])
                    except ValueError:
                        marker_time = time.monotonic()
                    _clip_start_times[parts[2]] = marker_time
                return
            rate = parse_processing_rate(stripped)
            if rate is not None:
                _worker_rates[worker_index] = rate
                if on_rate is not None:
                    on_rate(sum(_worker_rates.values()))
                return
            if "Data saved to " in stripped:
                for half, clip in shard:
                    stem = str(clip["stem"])
                    if stem in completed_stems or stem in failed_stems:
                        continue
                    if stem in stripped or str(clip["name"]) in stripped:
                        record_clip_timing(worker_index, stem)
                        defer_or_complete_clip(half, clip)
                        return
                return
            if stripped.startswith("[") or "summary:" in stripped or "failed:" in stripped:
                if stripped != last_progress_line:
                    last_progress_line = stripped
                    progress(stripped)

        playback_state: list[bool | None] = [None]

        def apply_playback_throttle(
            _workers: list[dict[str, Any]] = workers,
            _cpu_job: _CpuLimitJob = cpu_job,
            _cpu_limit: int = cpu_limit,
            _playback_cpu_limit: int = playback_cpu_limit,
            _state: list[bool | None] = playback_state,
        ) -> None:
            active = is_playback_active()
            if active == _state[0]:
                return
            _state[0] = active
            _cpu_job.set_percent(_playback_cpu_limit if active else _cpu_limit)
            priority = IDLE_PRIORITY_CLASS if active else _background_priority_class()
            for worker in _workers:
                _set_process_priority(worker["process"], priority)

        apply_playback_throttle()
        while True:
            if cancel.is_set() and not cancelled:
                cancelled = True
                slot.terminate()
            if not cancelled:
                for worker in workers:
                    lines = worker["lines"]
                    while True:
                        try:
                            handle_line(worker["index"], lines.get_nowait(), worker["shard"])
                        except queue.Empty:
                            break
            flush_deferred_checks()
            flush_deferred_merges()
            for worker in workers:
                process = worker["process"]
                if process.poll() is not None and worker["index"] in worker_rates:
                    worker_rates.pop(worker["index"], None)
                    if on_rate is not None and worker_rates:
                        on_rate(sum(worker_rates.values()))
            if all(worker["process"].poll() is not None for worker in workers):
                break
            if cancelled:
                for worker in workers:
                    process = worker["process"]
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        slot.terminate()
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            try:
                                process.wait(timeout=5)
                            except subprocess.TimeoutExpired:
                                pass
                break
            apply_playback_throttle()
            time.sleep(POLL_INTERVAL_SECONDS)
        for worker in workers:
            process = worker["process"]
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                slot.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
            worker["reader"].join(timeout=2)
        cpu_job.close()
        for worker in workers:
            slot.detach(worker["process"])
        if cancel.is_set():
            cancelled = True
        if not cancelled:
            for worker in workers:
                lines = worker["lines"]
                while True:
                    try:
                        handle_line(worker["index"], lines.get_nowait(), worker["shard"])
                    except queue.Empty:
                        break
        flush_deferred_checks(force=True)
        flush_deferred_merges(force=True)
        if cancelled:
            break
        for half, clip in phase_clips:
            complete_clip(half, clip)
        cleanup_completed_clip_files()
        for worker in workers:
            returncode = worker["process"].returncode
            if returncode not in (0, None):
                exit_codes.append(returncode)
    if cancelled:
        cleanup_completed_clip_files()
        write_manifest(root, manifest)
        return LiveProcessingResult(
            completed_clips=completed_this_run,
            reused_clips=reused_clips,
            failed_clips=failed_clips,
            skipped_halves=tuple(skipped_halves),
            errors=tuple(errors),
            cancelled=True,
            message=(
                f"Live processing stopped; {completed_this_run} new clip(s) completed and "
                "checkpointed."
            ),
        )
    for half, clip in pending_order:
        complete_clip(half, clip)
    flush_deferred_merges(force=True)
    cleanup_completed_clip_files()
    write_manifest(root, manifest)
    if exit_codes and failed_clips == 0:
        errors.append(f"Reference pipeline exited with code {exit_codes[0]}.")
    if failed_clips:
        errors.append(f"{failed_clips} clip(s) failed and will be retried on the next run.")
    if errors:
        message = (
            f"Live processing finished: {completed_this_run} new clip(s), "
            f"{reused_clips} reused, {failed_clips} failed. " + " | ".join(errors)
        )
    else:
        message = (
            f"Live processing finished: {completed_this_run} new clip(s), {reused_clips} reused."
        )
    return LiveProcessingResult(
        completed_clips=completed_this_run,
        reused_clips=reused_clips,
        failed_clips=failed_clips,
        skipped_halves=tuple(skipped_halves),
        errors=tuple(errors),
        cancelled=False,
        message=message,
    )
