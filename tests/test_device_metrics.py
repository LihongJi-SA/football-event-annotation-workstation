from __future__ import annotations

from PySide6.QtWidgets import QApplication

from app.processing.device_metrics import (
    CpuUsageTracker,
    DeviceMetrics,
    DeviceMetricsMonitor,
    format_device_metrics,
    format_device_metrics_tooltip,
    parse_cpu_temperature_output,
    parse_nvidia_smi_output,
)


def test_format_device_metrics_includes_cpu_gpu_dram_and_fps() -> None:
    metrics = DeviceMetrics(
        cpu_percent=37.4,
        cpu_temp_c=61.6,
        gpu_percent=91.2,
        gpu_temp_c=74.4,
        gpu_memory_used_mb=4210.0,
        gpu_memory_total_mb=16376.0,
        dram_used_gb=18.52,
        dram_total_gb=31.75,
        dram_percent=58.3,
        fps=9.5,
    )
    assert format_device_metrics(metrics) == (
        "CPU 37% 62°C | GPU 91% 74°C VRAM 4.1/16.0 GB (26%) | DRAM 18.5/31.8 GB (58%) | FPS 10"
    )
    tooltip = format_device_metrics_tooltip(metrics)
    assert "CPU: 37% at 62°C" in tooltip
    assert "GPU: 91% at 74°C" in tooltip
    assert "VRAM: 4210/16376 MB (26%)" in tooltip
    assert "DRAM: 18.5/31.8 GB used (58%)" in tooltip
    assert "FPS: 10 pipeline frames/s" in tooltip


def test_format_device_metrics_marks_missing_values_unavailable() -> None:
    metrics = DeviceMetrics(cpu_percent=12.0)
    assert format_device_metrics(metrics) == (
        "CPU 12% N/A | GPU N/A N/A VRAM N/A | DRAM N/A | FPS N/A"
    )
    assert format_device_metrics(metrics, ("gpu",)) == "GPU N/A N/A VRAM N/A"
    assert "VRAM" not in format_device_metrics(metrics, ("cpu", "dram", "fps"))
    assert "VRAM" not in format_device_metrics_tooltip(metrics)


def test_format_device_metrics_respects_metric_selection() -> None:
    metrics = DeviceMetrics(
        cpu_percent=37.4,
        cpu_temp_c=61.6,
        gpu_percent=91.2,
        gpu_temp_c=74.4,
        gpu_memory_used_mb=8192.0,
        gpu_memory_total_mb=16384.0,
        dram_used_gb=18.52,
        dram_total_gb=31.75,
        dram_percent=58.3,
        fps=12.6,
    )
    assert format_device_metrics(metrics, ("cpu", "fps")) == "CPU 37% 62°C | FPS 13"
    assert format_device_metrics(metrics, ("gpu",)) == ("GPU 91% 74°C VRAM 8.0/16.0 GB (50%)")
    assert format_device_metrics(metrics, ("dram",)) == "DRAM 18.5/31.8 GB (58%)"
    assert format_device_metrics(metrics, ()) == "No metrics selected"
    tooltip = format_device_metrics_tooltip(metrics, ("fps",))
    assert "FPS: 13 pipeline frames/s" in tooltip
    assert "CPU:" not in tooltip
    assert "GPU:" not in tooltip
    assert "DRAM:" not in tooltip
    assert "No metrics selected" in format_device_metrics_tooltip(metrics, ())


def test_parse_nvidia_smi_output_handles_values_and_unavailable_fields() -> None:
    parsed = parse_nvidia_smi_output("71, 96, 8123, 16376\n40, 5, 100, 16376\n")
    assert parsed.gpu_temp_c == 71.0
    assert parsed.gpu_percent == 96.0
    assert parsed.gpu_memory_used_mb == 8123.0
    assert parsed.gpu_memory_total_mb == 16376.0

    unavailable = parse_nvidia_smi_output("[N/A], [N/A], 100, 16376\n")
    assert unavailable.gpu_temp_c is None
    assert unavailable.gpu_percent is None
    assert unavailable.gpu_memory_used_mb == 100.0
    assert parse_nvidia_smi_output("").gpu_percent is None


def test_parse_cpu_temperature_output_converts_decikelvin_to_celsius() -> None:
    assert parse_cpu_temperature_output("3010\n3020\n") == 302.0 - 273.15
    assert parse_cpu_temperature_output("not-a-number\n") is None
    assert parse_cpu_temperature_output("") is None


def test_cpu_usage_tracker_computes_delta_busy_percentage() -> None:
    readings = iter([(100.0, 200.0), (150.0, 300.0), (150.0, 300.0)])

    def reader() -> tuple[float, float]:
        return next(readings)

    tracker = CpuUsageTracker(reader=reader)
    assert tracker.sample() is None
    assert tracker.sample() == 50.0
    assert tracker.sample() is None


def test_device_metrics_monitor_emits_samples_and_stops(qtbot) -> None:
    samples = [DeviceMetrics(cpu_percent=25.0, cpu_temp_c=50.0, gpu_percent=10.0)]
    monitor = DeviceMetricsMonitor(sampler=lambda: samples[0], interval_ms=50)
    with qtbot.waitSignal(monitor.metricsUpdated, timeout=2000) as blocker:
        assert monitor.start() is True
    assert blocker.args[0] == samples[0]
    assert monitor.start() is False
    monitor.stop()
    qtbot.waitUntil(lambda: not monitor.is_running, timeout=2000)
    monitor.shutdown()
    QApplication.processEvents()
