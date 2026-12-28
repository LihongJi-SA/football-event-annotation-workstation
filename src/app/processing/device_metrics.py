from __future__ import annotations

import ctypes
import ctypes.wintypes
import os
import shutil
import subprocess
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal

METRIC_OPTIONS: tuple[tuple[str, str], ...] = (
    ("cpu", "CPU"),
    ("gpu", "GPU"),
    ("dram", "DRAM"),
    ("fps", "FPS"),
)
METRIC_KEYS: tuple[str, ...] = tuple(key for key, _label in METRIC_OPTIONS)


@dataclass(frozen=True)
class DeviceMetrics:
    cpu_percent: float | None = None
    cpu_temp_c: float | None = None
    gpu_percent: float | None = None
    gpu_temp_c: float | None = None
    gpu_memory_used_mb: float | None = None
    gpu_memory_total_mb: float | None = None
    dram_used_gb: float | None = None
    dram_total_gb: float | None = None
    dram_percent: float | None = None
    fps: float | None = None


def _format_optional(value: float | None, suffix: str, digits: int = 0) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}f}{suffix}"


def _enabled_metric_keys(enabled_metrics: Iterable[str] | None) -> tuple[str, ...]:
    if enabled_metrics is None:
        return METRIC_KEYS
    enabled = set(enabled_metrics)
    return tuple(key for key in METRIC_KEYS if key in enabled)


def _gpu_memory_percent(metrics: DeviceMetrics) -> float | None:
    used = metrics.gpu_memory_used_mb
    total = metrics.gpu_memory_total_mb
    if used is None or total is None or total <= 0:
        return None
    return max(0.0, min(100.0, used / total * 100.0))


def _format_gpu_memory(metrics: DeviceMetrics) -> str:
    used = metrics.gpu_memory_used_mb
    total = metrics.gpu_memory_total_mb
    percent = _gpu_memory_percent(metrics)
    if used is None or total is None or percent is None:
        return "VRAM N/A"
    return f"VRAM {used / 1024.0:.1f}/{total / 1024.0:.1f} GB ({percent:.0f}%)"


def format_device_metrics(
    metrics: DeviceMetrics,
    enabled_metrics: Iterable[str] | None = None,
) -> str:
    enabled = _enabled_metric_keys(enabled_metrics)
    parts: list[str] = []
    if "cpu" in enabled:
        parts.append(
            f"CPU {_format_optional(metrics.cpu_percent, '%')} "
            f"{_format_optional(metrics.cpu_temp_c, '°C')}"
        )
    if "gpu" in enabled:
        parts.append(
            f"GPU {_format_optional(metrics.gpu_percent, '%')} "
            f"{_format_optional(metrics.gpu_temp_c, '°C')} {_format_gpu_memory(metrics)}"
        )
    if "dram" in enabled:
        if metrics.dram_used_gb is not None and metrics.dram_total_gb is not None:
            percent_text = _format_optional(metrics.dram_percent, "%")
            parts.append(
                f"DRAM {metrics.dram_used_gb:.1f}/{metrics.dram_total_gb:.1f} GB ({percent_text})"
            )
        else:
            parts.append("DRAM N/A")
    if "fps" in enabled:
        parts.append(f"FPS {_format_optional(metrics.fps, '')}")
    if not parts:
        return "No metrics selected"
    return " | ".join(parts)


def format_device_metrics_tooltip(
    metrics: DeviceMetrics,
    enabled_metrics: Iterable[str] | None = None,
) -> str:
    enabled = _enabled_metric_keys(enabled_metrics)
    lines: list[str] = []
    if "cpu" in enabled:
        lines.append(
            f"CPU: {_format_optional(metrics.cpu_percent, '%')} at "
            f"{_format_optional(metrics.cpu_temp_c, '°C')}"
        )
    if "gpu" in enabled:
        lines.append(
            f"GPU: {_format_optional(metrics.gpu_percent, '%')} at "
            f"{_format_optional(metrics.gpu_temp_c, '°C')}"
        )
        if metrics.gpu_memory_used_mb is not None and metrics.gpu_memory_total_mb is not None:
            percent = _gpu_memory_percent(metrics)
            percent_text = f" ({percent:.0f}%)" if percent is not None else ""
            lines.append(
                f"VRAM: {metrics.gpu_memory_used_mb:.0f}/{metrics.gpu_memory_total_mb:.0f} MB"
                f"{percent_text}"
            )
    if "dram" in enabled:
        if metrics.dram_used_gb is not None and metrics.dram_total_gb is not None:
            lines.append(
                f"DRAM: {metrics.dram_used_gb:.1f}/{metrics.dram_total_gb:.1f} GB used "
                f"({_format_optional(metrics.dram_percent, '%')})"
            )
        else:
            lines.append("DRAM: N/A")
    if "fps" in enabled:
        lines.append(f"FPS: {_format_optional(metrics.fps, '')} pipeline frames/s")
    if not lines:
        lines.append("No metrics selected in the toolbar Metrics menu.")
    lines.append("Live telemetry while Process Match runs; N/A means unavailable.")
    return "\n".join(lines)


def parse_cpu_temperature_output(text: str) -> float | None:
    temperatures: list[float] = []
    for token in text.replace(",", " ").split():
        try:
            raw = float(token)
        except ValueError:
            continue
        celsius = raw / 10.0 - 273.15
        if -20.0 <= celsius <= 150.0:
            temperatures.append(celsius)
    if not temperatures:
        return None
    return max(temperatures)


def parse_nvidia_smi_output(text: str) -> DeviceMetrics:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split(",")]
        if len(parts) < 4:
            continue
        values = [_parse_float(token) for token in parts[:4]]
        return DeviceMetrics(
            gpu_temp_c=values[0],
            gpu_percent=values[1],
            gpu_memory_used_mb=values[2],
            gpu_memory_total_mb=values[3],
        )
    return DeviceMetrics()


def _parse_float(token: str) -> float | None:
    cleaned = token.strip()
    if not cleaned or cleaned.lower() in {"[n/a]", "n/a", "na"}:
        return None
    try:
        return float(cleaned)
    except ValueError:
        return None


def _run_command(command: list[str], timeout: float) -> str:
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
    try:
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
            creationflags=flags,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    if completed.returncode != 0:
        return ""
    return completed.stdout or ""


@lru_cache(maxsize=1)
def _nvidia_smi_executable() -> str:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    system_root = Path(os.environ.get("SystemRoot", "C:/Windows"))
    candidate = system_root / "System32" / "nvidia-smi.exe"
    if candidate.is_file():
        return str(candidate)
    return "nvidia-smi"


def _read_gpu_metrics() -> DeviceMetrics:
    output = _run_command(
        [
            _nvidia_smi_executable(),
            "--query-gpu=temperature.gpu,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        timeout=1.5,
    )
    if not output:
        return DeviceMetrics()
    return parse_nvidia_smi_output(output)


def _read_cpu_temperature() -> float | None:
    if os.name != "nt":
        return None
    output = _run_command(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            (
                "Get-CimInstance -Namespace root/WMI "
                "-ClassName MSAcpi_ThermalZoneTemperature "
                "-ErrorAction SilentlyContinue | ForEach-Object { $_.CurrentTemperature }"
            ),
        ],
        timeout=1.5,
    )
    if not output:
        return None
    return parse_cpu_temperature_output(output)


def _read_system_times() -> tuple[float, float] | None:
    if os.name == "nt":

        class FILETIME(ctypes.Structure):
            _fields_ = [
                ("dwLowDateTime", ctypes.wintypes.DWORD),
                ("dwHighDateTime", ctypes.wintypes.DWORD),
            ]

        idle = FILETIME()
        kernel = FILETIME()
        user = FILETIME()
        try:
            ok = ctypes.windll.kernel32.GetSystemTimes(
                ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
            )
        except (AttributeError, OSError):
            return None
        if not ok:
            return None

        def to_int(value: FILETIME) -> int:
            return (int(value.dwHighDateTime) << 32) | int(value.dwLowDateTime)

        idle_units = to_int(idle)
        total_units = to_int(kernel) + to_int(user)
        return float(idle_units), float(total_units)
    try:
        first_line = Path("/proc/stat").read_text(encoding="utf-8").splitlines()[0]
    except (OSError, IndexError):
        return None
    if not first_line.startswith("cpu "):
        return None
    fields = [float(value) for value in first_line.split()[1:]]
    if len(fields) < 4:
        return None
    return fields[3] + fields[4], sum(fields)


class CpuUsageTracker:
    def __init__(self, reader: Callable[[], tuple[float, float] | None] | None = None) -> None:
        self._reader = reader or _read_system_times
        self._last: tuple[float, float] | None = None

    def sample(self) -> float | None:
        current = self._reader()
        if current is None:
            return None
        previous = self._last
        self._last = current
        if previous is None:
            return None
        idle_delta = current[0] - previous[0]
        total_delta = current[1] - previous[1]
        if total_delta <= 0:
            return None
        busy = max(0.0, total_delta - idle_delta)
        return min(100.0, max(0.0, busy / total_delta * 100.0))


def _read_dram_usage() -> tuple[float, float, float] | None:
    if os.name != "nt":
        return None

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.wintypes.DWORD),
            ("dwMemoryLoad", ctypes.wintypes.DWORD),
            ("ullTotalPhys", ctypes.c_ulonglong),
            ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong),
            ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong),
            ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    status = MEMORYSTATUSEX()
    status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    try:
        ok = ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    except (AttributeError, OSError):
        return None
    if not ok or status.ullTotalPhys <= 0:
        return None
    total_gb = status.ullTotalPhys / (1024.0**3)
    used_gb = (status.ullTotalPhys - status.ullAvailPhys) / (1024.0**3)
    return used_gb, total_gb, used_gb / total_gb * 100.0


class DeviceMetricsSampler:
    def __init__(self, cpu_temp_interval_seconds: float = 3.0) -> None:
        self._cpu_usage = CpuUsageTracker()
        self._cpu_temp_interval = max(0.0, cpu_temp_interval_seconds)
        self._cpu_temp: float | None = None
        self._cpu_temp_sampled_at: float | None = None

    def sample(self) -> DeviceMetrics:
        now = time.monotonic()
        cpu_percent = self._cpu_usage.sample()
        if (
            self._cpu_temp_sampled_at is None
            or now - self._cpu_temp_sampled_at >= self._cpu_temp_interval
        ):
            self._cpu_temp = _read_cpu_temperature()
            self._cpu_temp_sampled_at = now
        gpu_metrics = _read_gpu_metrics()
        dram = _read_dram_usage()
        if dram is None:
            dram_used = None
            dram_total = None
            dram_percent = None
        else:
            dram_used, dram_total, dram_percent = dram
        return DeviceMetrics(
            cpu_percent=cpu_percent,
            cpu_temp_c=self._cpu_temp,
            gpu_percent=gpu_metrics.gpu_percent,
            gpu_temp_c=gpu_metrics.gpu_temp_c,
            gpu_memory_used_mb=gpu_metrics.gpu_memory_used_mb,
            gpu_memory_total_mb=gpu_metrics.gpu_memory_total_mb,
            dram_used_gb=dram_used,
            dram_total_gb=dram_total,
            dram_percent=dram_percent,
        )


class _DeviceMetricsThread(QThread):
    sampleReady = Signal(object)

    def __init__(
        self,
        sampler: Callable[[], DeviceMetrics | None],
        interval_ms: int,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._sampler = sampler
        self._interval_ms = max(50, int(interval_ms))
        self._stop_event = threading.Event()

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    def run(self) -> None:
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                metrics = self._sampler()
            except Exception:
                metrics = None
            if self._stop_event.is_set():
                break
            if metrics is not None:
                self.sampleReady.emit(metrics)
            elapsed = time.monotonic() - started
            wait_seconds = max(0.05, self._interval_ms / 1000.0 - elapsed)
            self._stop_event.wait(wait_seconds)

    def request_stop(self) -> None:
        self._stop_event.set()


class DeviceMetricsMonitor(QObject):
    metricsUpdated = Signal(object)

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        sampler: Callable[[], DeviceMetrics | None] | None = None,
        interval_ms: int = 1000,
    ) -> None:
        super().__init__(parent)
        self._sampler = sampler or DeviceMetricsSampler().sample
        self._interval_ms = max(50, int(interval_ms))
        self._thread: _DeviceMetricsThread | None = None

    @property
    def is_running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.isRunning()

    def start(self) -> bool:
        thread = self._thread
        if thread is not None:
            if thread.isRunning() and not thread.stop_requested:
                return False
            if thread.isRunning():
                thread.wait(3000)
            if thread.isRunning():
                return False
            self._thread = None
            thread.deleteLater()
        thread = _DeviceMetricsThread(self._sampler, self._interval_ms, self)
        thread.sampleReady.connect(self.metricsUpdated.emit)
        thread.finished.connect(self._on_thread_finished)
        self._thread = thread
        thread.start()
        return True

    def stop(self) -> None:
        thread = self._thread
        if thread is not None:
            thread.request_stop()

    def shutdown(self, timeout_ms: int = 3000) -> None:
        thread = self._thread
        if thread is None:
            return
        thread.request_stop()
        if thread.isRunning():
            thread.wait(timeout_ms)
        self._thread = None
        thread.deleteLater()

    def _on_thread_finished(self) -> None:
        if self.sender() is not self._thread:
            return
        thread = self._thread
        self._thread = None
        if thread is not None:
            thread.deleteLater()
