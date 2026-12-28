from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import textwrap
import threading
import time
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app.annotation.event_service import EventService
from app.core.paths import CONFIG_DIR
from app.detection import detection_controller as detection_controller_module
from app.detection.project_assets import discover_project_videos
from app.main_window import MainWindow
from app.processing import live_pipeline
from app.processing.device_metrics import DeviceMetrics
from app.processing.live_pipeline import (
    PipelineConfig,
    clip_boundaries_with,
    clip_output_paths,
    clip_source_frame,
    is_match_fully_processed,
    load_manifest,
    merge_completed_clips,
    parse_processing_rate,
    pipeline_cpu_limit_percent,
    process_live_project,
    processed_ranges_ms,
    verify_clip_output,
    write_manifest,
)
from tests.detection_fixtures import sample_reference_frames, write_detection_file


@pytest.fixture
def templates_path(tmp_path: Path) -> Path:
    path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", path)
    return path


FAKE_TRACK_SCRIPT = textwrap.dedent(
    r"""
    import json
    import os
    import sys
    import time
    from pathlib import Path

    args = sys.argv[1:]
    if "--no_video" not in args:
        raise SystemExit("--no_video is required")
    if "--no_data_json" not in args:
        raise SystemExit("--no_data_json is required")
    paths = args[args.index("--video_path") + 1 : args.index("--fps")]
    sampling_fps = int(args[args.index("--fps") + 1])
    out_dir = Path(args[args.index("--output_dir") + 1])
    out_dir.mkdir(parents=True, exist_ok=True)
    invocation_dir = os.environ.get("FAKE_INVOCATION_DIR")
    if invocation_dir:
        invocations = Path(invocation_dir)
        invocations.mkdir(parents=True, exist_ok=True)
        payload = {"pid": os.getpid(), "paths": [Path(path).name for path in paths]}
        target = invocations / f"{os.getpid()}_{time.time_ns()}.json"
        target.write_text(json.dumps(payload), encoding="utf-8")
    log = Path(__file__).with_suffix(".log")
    hold_seconds = float(os.environ.get("FAKE_HOLD_SECONDS", "0") or "0")
    delays = json.loads(os.environ.get("FAKE_DELAYS", "{}") or "{}")
    model_load_seconds = float(os.environ.get("FAKE_MODEL_LOAD_SECONDS", "0") or "0")
    for index, path in enumerate(paths):
        with log.open("a", encoding="utf-8") as writer:
            writer.write(Path(path).name + "\n")
        stem = Path(path).stem
        if model_load_seconds > 0 and index == 0:
            time.sleep(model_load_seconds)
        print(f"__FOOTBALL_CLIP_START__ {time.monotonic():.6f} {stem}", flush=True)
        delay = float(delays.get(stem, 0) or 0)
        if delay > 0:
            time.sleep(delay)
        base = {
            "Coordinates": {},
            "Time": "00:00",
            "Keypoints": {},
            "Boundaries": [None, None, None, None],
        }
        raw = {
            "0": {**base, "marker": stem},
            "5": {**base, "marker": stem},
            "9": {**base, "marker": stem + "-overlap"},
        }
        raw_path = out_dir / f"{stem}_raw_coordinates.json"
        raw_path.write_text(json.dumps(raw), encoding="utf-8")
        (out_dir / f"{stem}_metadata.json").write_text(
            json.dumps({"fps": sampling_fps}), encoding="utf-8"
        )
        print(
            "Processing Frames:  50%|#####| 5/10 [00:01<00:01, 9.50it/s]",
            end="\r",
            flush=True,
        )
        print(f"Data saved to {raw_path}", flush=True)
        if hold_seconds > 0 and index == 0:
            time.sleep(hold_seconds)
    """
)


def make_match(tmp_path: Path, name: str = "match") -> Path:
    root = tmp_path / name
    videos = root / "input" / "videos"
    videos.mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    (videos / "match_first_half.mp4").write_bytes(b"source-one")
    (videos / "match_second_half.mp4").write_bytes(b"source-two")
    return root


def write_fake_script(tmp_path: Path) -> Path:
    script = tmp_path / "fake_track.py"
    script.write_text(FAKE_TRACK_SCRIPT, encoding="utf-8")
    return script


def fake_probe_duration(path: str | Path, ffprobe: str = "ffprobe") -> float:
    del ffprobe
    return 2.0 if Path(path).parent.name == "clips" else 4.0


def patch_live_probe(monkeypatch, native_fps: float = 30.0) -> None:
    monkeypatch.setattr("app.processing.live_pipeline.probe_duration", fake_probe_duration)
    monkeypatch.setattr(
        "app.processing.live_pipeline.probe_fps",
        lambda path, ffprobe="ffprobe": native_fps,
    )
    monkeypatch.setattr(
        "app.processing.live_pipeline.probe_start_time",
        lambda path, ffprobe="ffprobe": 0.0,
    )
    monkeypatch.setattr(
        "app.processing.live_pipeline.keyframe_times",
        lambda path, ffprobe="ffprobe": [0.0, 2.0, 4.0],
    )
    monkeypatch.setattr(
        "app.processing.live_pipeline.probe_video_size",
        lambda path, ffprobe="ffprobe": (1920, 1080),
    )
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 24.0)

    def fake_ffmpeg(command: list[object]) -> None:
        output = Path(str(command[-1]))
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_bytes(b"clip")

    monkeypatch.setattr("app.processing.live_pipeline._run_ffmpeg", fake_ffmpeg)


def make_config(tmp_path: Path) -> PipelineConfig:
    return PipelineConfig(
        repo_root=tmp_path,
        python_executable=Path(sys.executable),
        script_path=write_fake_script(tmp_path),
        clip_seconds=2.0,
        sampling_fps=30,
    )


def test_clip_boundaries_keyframe_and_fallback() -> None:
    assert clip_boundaries_with(5.0, [0.0, 2.5, 5.0], 2.0) == [0.0, 2.5, 5.0]
    assert clip_boundaries_with(6.0, [0.0, 2.0, 4.0, 6.0], 2.0) == [0.0, 2.0, 4.0, 6.0]
    assert clip_boundaries_with(5.0, [0.5, 2.5, 5.0], 2.0) == [0.5, 2.5, 5.0]
    assert clip_boundaries_with(5.0, [], 2.0) == [0.0, 2.0, 4.0, 5.0]
    assert clip_source_frame(0.0, 0.0, 30.0) == 1
    assert clip_source_frame(2.0, 0.0, 30.0) == 61
    assert clip_source_frame(2.0, 2.0, 30.0) == 1
    assert clip_source_frame(0.0, 0.5, 30.0) == 0


def test_effective_sampling_fps_never_exceeds_native() -> None:
    assert live_pipeline.effective_sampling_fps(25.0, 30) == 25
    assert live_pipeline.effective_sampling_fps(29.97, 30) == 29
    assert live_pipeline.effective_sampling_fps(60.0, 30) == 30
    assert live_pipeline.effective_sampling_fps(25.0, 15) == 15


def test_process_live_project_clamps_sampling_to_low_native_fps(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch, native_fps=25.0)
    config = make_config(tmp_path)
    result = process_live_project(root, active_half=1, config=config)
    assert result.ok
    manifest = load_manifest(root)
    for half_name in ("first_half", "second_half"):
        entry = manifest["halves"][half_name]
        assert entry["sampling_fps"] == 25
        assert all(clip["status"] == "completed" for clip in entry["clips"])
    metadata = json.loads(
        (root / "output" / "annotation" / "first_half" / "metadata.json").read_text(
            encoding="utf-8"
        )
    )
    assert metadata["sampling_fps"] == 25
    assert metadata["fps"] == 25


def test_parse_processing_rate_reads_tqdm_progress_lines() -> None:
    assert parse_processing_rate("Processing Frames:  10%|#| 10/100 [00:01<00:09, 9.50it/s]") == 9.5
    assert parse_processing_rate("Processing Frames: 50%|##| 10/20 [00:05<00:05, 2.00s/it]") == 0.5
    assert (
        parse_processing_rate("Processing Frames: 10%|#| 100/1000 [00:01<00:09, 1.20kit/s]")
        == 1200.0
    )
    assert parse_processing_rate("Processing Frames: 10%|#| ?it/s]") is None
    assert parse_processing_rate("Data saved to output.mp4") is None


def test_pipeline_cpu_limit_configuration(monkeypatch) -> None:
    monkeypatch.delenv("FOOTBALL_PIPELINE_CPU_LIMIT_PERCENT", raising=False)
    assert pipeline_cpu_limit_percent() == 75
    monkeypatch.setenv("FOOTBALL_PIPELINE_CPU_LIMIT_PERCENT", "35")
    assert pipeline_cpu_limit_percent() == 35
    monkeypatch.setenv("FOOTBALL_PIPELINE_CPU_LIMIT_PERCENT", "250")
    assert pipeline_cpu_limit_percent() == 100
    monkeypatch.setenv("FOOTBALL_PIPELINE_CPU_LIMIT_PERCENT", "0")
    assert pipeline_cpu_limit_percent() == 1
    monkeypatch.setenv("FOOTBALL_PIPELINE_CPU_LIMIT_PERCENT", "not-a-number")
    assert pipeline_cpu_limit_percent() == 75
    expected_priority = (
        int(getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)) if os.name == "nt" else 0
    )
    expected_flags = (
        expected_priority | int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if os.name == "nt"
        else 0
    )
    assert live_pipeline._background_priority_class() == expected_priority
    assert live_pipeline._background_creationflags() == expected_flags
    monkeypatch.delenv("FOOTBALL_PIPELINE_PLAYBACK_CPU_LIMIT_PERCENT", raising=False)
    assert live_pipeline.pipeline_playback_cpu_limit_percent() == 35
    monkeypatch.setenv("FOOTBALL_PIPELINE_PLAYBACK_CPU_LIMIT_PERCENT", "20")
    assert live_pipeline.pipeline_playback_cpu_limit_percent() == 20
    monkeypatch.setenv("FOOTBALL_PIPELINE_PLAYBACK_CPU_LIMIT_PERCENT", "400")
    assert live_pipeline.pipeline_playback_cpu_limit_percent() == 100
    monkeypatch.setenv("FOOTBALL_PIPELINE_PLAYBACK_CPU_LIMIT_PERCENT", "0")
    assert live_pipeline.pipeline_playback_cpu_limit_percent() == 1
    monkeypatch.setenv("FOOTBALL_PIPELINE_PLAYBACK_CPU_LIMIT_PERCENT", "bad")
    assert live_pipeline.pipeline_playback_cpu_limit_percent() == 35


def test_pipeline_worker_count_defaults_and_memory_cap(monkeypatch) -> None:
    monkeypatch.delenv("FOOTBALL_PIPELINE_WORKERS", raising=False)
    monkeypatch.setattr(live_pipeline.os, "cpu_count", lambda: 28)
    monkeypatch.setattr(live_pipeline, "_total_physical_memory_gb", lambda: 31.7)
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 24.0)
    assert live_pipeline.pipeline_worker_count() == 3
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 27.0)
    assert live_pipeline.pipeline_worker_count() == 3
    monkeypatch.setattr(live_pipeline, "_total_physical_memory_gb", lambda: 48.0)
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 40.0)
    assert live_pipeline.pipeline_worker_count() == 4
    monkeypatch.setattr(live_pipeline, "_total_physical_memory_gb", lambda: 31.7)
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 16.0)
    assert live_pipeline.pipeline_worker_count() == 2
    monkeypatch.setattr(live_pipeline, "_total_physical_memory_gb", lambda: 128.0)
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 100.0)
    assert live_pipeline.pipeline_worker_count() == 4
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: None)
    monkeypatch.setattr(live_pipeline, "_total_physical_memory_gb", lambda: None)
    assert live_pipeline.pipeline_worker_count() == 4
    monkeypatch.setattr(live_pipeline.os, "cpu_count", lambda: 4)
    monkeypatch.setattr(live_pipeline, "_total_physical_memory_gb", lambda: 32.0)
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 24.0)
    assert live_pipeline.pipeline_worker_count() == 1
    monkeypatch.setenv("FOOTBALL_PIPELINE_WORKERS", "6")
    assert live_pipeline.pipeline_worker_count() == 6
    monkeypatch.setenv("FOOTBALL_PIPELINE_WORKERS", "0")
    assert live_pipeline.pipeline_worker_count() == 1
    monkeypatch.setenv("FOOTBALL_PIPELINE_WORKERS", "999")
    assert live_pipeline.pipeline_worker_count() == live_pipeline.MAX_PIPELINE_WORKERS
    monkeypatch.setenv("FOOTBALL_PIPELINE_WORKERS", "invalid")
    assert live_pipeline.pipeline_worker_count() == 1
    phase = [(1, {"start_seconds": 0.0, "end_seconds": 30.0})] * 4
    prepared = {1: {"native_fps": 30.0}}
    monkeypatch.setattr(live_pipeline, "_total_physical_memory_gb", lambda: 31.7)
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 24.0)
    assert live_pipeline._phase_worker_limit(phase, prepared, {1: (1920, 1080)}, 4) == 3
    assert live_pipeline._phase_worker_limit(phase, prepared, {1: (3840, 2160)}, 4) == 1
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 16.0)
    assert live_pipeline._phase_worker_limit(phase, prepared, {1: (1920, 1080)}, 4) == 2
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: None)
    assert live_pipeline._phase_worker_limit(phase, prepared, {1: (1920, 1080)}, 4) == 3
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 27.0)
    assert live_pipeline._phase_worker_limit(phase, prepared, {1: (1920, 1080)}, 4) == 3
    long_phase = [(1, {"start_seconds": 0.0, "end_seconds": 35.3})] * 4
    assert live_pipeline._phase_worker_limit(long_phase, prepared, {1: (1920, 1080)}, 4) == 3
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 18.0)
    assert live_pipeline._phase_worker_limit(long_phase, prepared, {1: (1920, 1080)}, 4) == 2
    monkeypatch.setattr(live_pipeline, "_available_physical_memory_gb", lambda: 27.0)
    short_phase = [(1, {"start_seconds": 0.0, "end_seconds": 15.0})] * 4
    assert live_pipeline._phase_worker_limit(short_phase, prepared, {1: (1920, 1080)}, 4) == 4


def test_main_window_live_processing_playback_active_includes_navigation(
    qtbot, templates_path: Path
) -> None:
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    try:
        assert window._live_processing_playback_active() is False
        window._playing = True
        assert window._live_processing_playback_active() is True
        window._playing = False
        window._navigation_request_id = 7
        assert window._live_processing_playback_active() is True
        window._navigation_request_id = None
        window._pending_navigation = ("jump", 1000)
        assert window._live_processing_playback_active() is True
        window._pending_navigation = None
        assert window._live_processing_playback_active() is False
    finally:
        window.close()
        QApplication.processEvents()


def test_process_live_project_runs_parallel_workers_across_clip_shards(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    invocation_dir = tmp_path / "invocations"
    monkeypatch.setenv("FAKE_INVOCATION_DIR", str(invocation_dir))
    config = replace(make_config(tmp_path), workers=2)
    progress: list[str] = []
    result = process_live_project(
        root,
        active_half=1,
        config=config,
        on_progress=progress.append,
    )
    assert result.ok is True
    assert result.completed_clips == 4
    assert result.failed_clips == 0
    assert any("Using up to 2 parallel pipeline workers." in item for item in progress)
    records = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(invocation_dir.glob("*.json"))
    ]
    assert len(records) == 4
    assert all(len(record["paths"]) == 1 for record in records)
    names = {name for record in records for name in record["paths"]}
    assert names == {
        "first_half_000.mp4",
        "first_half_001.mp4",
        "second_half_000.mp4",
        "second_half_001.mp4",
    }
    manifest = load_manifest(root)
    assert all(
        clip["status"] == "completed"
        for half_name in ("first_half", "second_half")
        for clip in manifest["halves"][half_name]["clips"]
    )


def test_process_live_project_estimates_eta_after_first_clip_and_worker_rounds(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    monkeypatch.setenv("FAKE_MODEL_LOAD_SECONDS", "0.35")
    monkeypatch.setenv(
        "FAKE_DELAYS",
        json.dumps(
            {
                "first_half_000": 0.08,
                "first_half_001": 0.08,
                "second_half_000": 0.08,
                "second_half_001": 0.08,
            }
        ),
    )
    config = replace(make_config(tmp_path), workers=1)
    estimates: list[float] = []
    result = process_live_project(
        root,
        active_half=1,
        config=config,
        on_eta=estimates.append,
    )
    assert result.ok is True
    assert len(estimates) == 4
    assert estimates[0] > 0.0
    assert estimates[0] < 1.0
    assert estimates[-1] == 0.0
    assert estimates[0] > estimates[1] > estimates[2] > estimates[3]


def test_process_live_project_updates_eta_per_worker_round(tmp_path: Path, monkeypatch) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    monkeypatch.setenv(
        "FAKE_DELAYS",
        json.dumps(
            {
                "first_half_000": 0.12,
                "first_half_001": 0.12,
                "second_half_000": 0.12,
                "second_half_001": 0.12,
            }
        ),
    )
    config = replace(make_config(tmp_path), workers=2)
    estimates: list[float] = []
    result = process_live_project(
        root,
        active_half=1,
        config=config,
        on_eta=estimates.append,
    )
    assert result.ok is True
    assert len(estimates) == 3
    assert estimates[0] > 0.0
    assert estimates[-1] >= 0.0


def test_process_live_project_commits_clips_in_chronological_order(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    monkeypatch.setenv("FAKE_DELAYS", json.dumps({"first_half_000": 1.0}))
    config = replace(make_config(tmp_path), workers=2)
    progress: list[str] = []
    results: list[object] = []

    def run() -> None:
        results.append(
            process_live_project(
                root,
                active_half=1,
                config=config,
                on_progress=progress.append,
            )
        )

    worker = threading.Thread(target=run)
    worker.start()
    manifest_path = root / "output" / "processing" / "live_manifest.json"
    first_raw = root / "output" / "annotation" / "first_half" / "raw_coordinates.json"
    first_video = root / "input" / "videos" / "match_first_half.mp4"
    saw_ready = False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if manifest_path.is_file():
            manifest = load_manifest(root)
            clips = manifest.get("halves", {}).get("first_half", {}).get("clips", [])
            if len(clips) >= 2 and clips[1].get("status") == "ready":
                saw_ready = True
                assert clips[0].get("status") == "pending"
                assert not first_raw.exists()
                assert (
                    processed_ranges_ms(
                        root,
                        1,
                        duration_ms=4000,
                        video_path=first_video,
                    )
                    == []
                )
                break
        time.sleep(0.02)
    assert saw_ready
    worker.join(timeout=10.0)
    assert not worker.is_alive()
    assert results and results[0].ok is True
    manifest = load_manifest(root)
    assert [clip["status"] for clip in manifest["halves"]["first_half"]["clips"]] == [
        "completed",
        "completed",
    ]
    assert first_raw.is_file()
    complete_messages = [
        item
        for item in progress
        if "first_half_000.mp4 complete" in item or "first_half_001.mp4 complete" in item
    ]
    assert complete_messages[0].startswith("Half 1: first_half_000.mp4 complete")
    assert complete_messages[1].startswith("Half 1: first_half_001.mp4 complete")
    assert any(
        "first_half_001.mp4 processed; waiting for earlier clips." in item for item in progress
    )


def test_process_live_project_defers_heavy_work_while_playback_active(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    monkeypatch.setenv("FAKE_HOLD_SECONDS", "0.5")
    config = make_config(tmp_path)
    updates: list[tuple[int, str]] = []
    active = [True]
    result_box: list[object] = []
    priorities: list[int] = []
    percents: list[int] = []
    monkeypatch.setattr(
        live_pipeline,
        "_set_process_priority",
        lambda process, priority: priorities.append(priority),
    )
    original_set_percent = live_pipeline._CpuLimitJob.set_percent

    def record_set_percent(job, percent: int) -> None:
        percents.append(percent)
        original_set_percent(job, percent)

    monkeypatch.setattr(live_pipeline._CpuLimitJob, "set_percent", record_set_percent)

    def run() -> None:
        result_box.append(
            process_live_project(
                root,
                active_half=1,
                config=config,
                on_annotations_updated=lambda half, path: updates.append((half, path)),
                playback_active=lambda: active[0],
            )
        )

    worker = threading.Thread(target=run)
    worker.start()
    script_log = config.script_path.with_suffix(".log")
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        if script_log.is_file() and script_log.read_text(encoding="utf-8").strip():
            break
        time.sleep(0.02)
    time.sleep(0.15)
    assert updates == []
    assert not (root / "output" / "annotation" / "first_half" / "raw_coordinates.json").exists()
    assert worker.is_alive()
    active[0] = False
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline and not updates:
        time.sleep(0.02)
    assert updates
    assert (root / "output" / "annotation" / "first_half" / "raw_coordinates.json").is_file()
    worker.join(timeout=15)
    assert not worker.is_alive()
    result = result_box[0]
    assert result.ok is True
    assert result.completed_clips == 4
    assert live_pipeline.IDLE_PRIORITY_CLASS in priorities
    assert live_pipeline._background_priority_class() in priorities
    assert 35 in percents
    assert 75 in percents
    manifest = load_manifest(root)
    assert all(
        clip["status"] == "completed"
        for half_name in ("first_half", "second_half")
        for clip in manifest["halves"][half_name]["clips"]
    )


def test_processed_ranges_ms_uses_completed_manifest_clips_and_canonical_fallback(
    tmp_path: Path,
) -> None:
    root = make_match(tmp_path)
    first_video = root / "input" / "videos" / "match_first_half.mp4"
    manifest = {
        "version": 1,
        "halves": {
            "first_half": {
                "source_start": 0.5,
                "source_rel": "input/videos/match_first_half.mp4",
                "source_path": str(first_video),
                "clips": [
                    {"status": "completed", "start_seconds": 0.5, "end_seconds": 2.0},
                    {"status": "pending", "start_seconds": 2.0, "end_seconds": 4.5},
                    {"status": "completed", "start_seconds": 2.0, "end_seconds": 4.5},
                    {"status": "failed", "start_seconds": 4.5, "end_seconds": 6.0},
                ],
            }
        },
    }
    write_manifest(root, manifest)
    assert processed_ranges_ms(root, 1, duration_ms=10_000, video_path=first_video) == [
        (0, 1500),
        (1500, 4000),
    ]
    assert processed_ranges_ms(root, 2, duration_ms=10_000) == []
    other_video = root / "input" / "videos" / "match_second_half.mp4"
    assert processed_ranges_ms(root, 1, duration_ms=10_000, video_path=other_video) == []

    canonical_root = make_match(tmp_path, "canonical")
    canonical_video = canonical_root / "input" / "videos" / "match_first_half.mp4"
    annotation_dir = canonical_root / "output" / "annotation" / "first_half"
    annotation_dir.mkdir(parents=True)
    (annotation_dir / "raw_coordinates.json").write_text("{}", encoding="utf-8")
    (annotation_dir / "metadata.json").write_text("{}", encoding="utf-8")
    assert processed_ranges_ms(canonical_root, 1) == []
    assert processed_ranges_ms(canonical_root, 1, duration_ms=4000, video_path=canonical_video) == [
        (0, 4000)
    ]
    assert (
        processed_ranges_ms(
            canonical_root,
            1,
            duration_ms=4000,
            video_path=canonical_root / "input" / "videos" / "match_second_half.mp4",
        )
        == []
    )


def test_verify_clip_output_rejects_invalid_mapping(tmp_path: Path) -> None:
    root = make_match(tmp_path)
    half_info = {"native_fps": 30.0, "duration": 4.0}
    clip = {
        "stem": "first_half_000",
        "source_frame_start": 0,
        "start_seconds": 0.0,
        "end_seconds": 2.0,
    }
    paths = clip_output_paths(root, clip["stem"])
    paths["annotated"].parent.mkdir(parents=True, exist_ok=True)
    paths["metadata"].write_text(json.dumps({"fps": 30}), encoding="utf-8")
    paths["raw"].write_text(
        json.dumps(
            {
                "0": {"Coordinates": {}},
                "70": {"Coordinates": {}},
            }
        ),
        encoding="utf-8",
    )
    valid, reason, frames = verify_clip_output(root, half_info, clip)
    assert (valid, reason, frames) == (True, "", 2)
    paths["raw"].write_text(json.dumps({"200": {"Coordinates": {}}}), encoding="utf-8")
    valid, reason, frames = verify_clip_output(root, half_info, clip)
    assert valid is False
    assert frames == 0
    assert "outside" in reason
    paths["raw"].write_text(json.dumps({"0": []}), encoding="utf-8")
    valid, _reason, _frames = verify_clip_output(root, half_info, clip)
    assert valid is False
    paths["raw"].write_text(json.dumps({"0": {"Coordinates": {}}}), encoding="utf-8")
    paths["metadata"].write_text("{not json", encoding="utf-8")
    valid, _reason, _frames = verify_clip_output(root, half_info, clip)
    assert valid is False


def test_merge_completed_clips_maps_native_frames_and_later_clip_wins(tmp_path: Path) -> None:
    root = make_match(tmp_path)
    first_stem = "first_half_000"
    second_stem = "first_half_001"
    first_paths = clip_output_paths(root, first_stem)
    second_paths = clip_output_paths(root, second_stem)
    first_paths["annotated"].parent.mkdir(parents=True, exist_ok=True)
    for paths in (first_paths, second_paths):
        paths["annotated"].write_bytes(b"video")
        paths["metadata"].write_text(json.dumps({"fps": 30}), encoding="utf-8")
    first_paths["raw"].write_text(
        json.dumps(
            {
                "0": {"Coordinates": {}, "Time": "00:00", "marker": "first-0"},
                "5": {"Coordinates": {}, "Time": "00:00", "marker": "first-5"},
                "61": {"Coordinates": {}, "Time": "00:00", "marker": "first-overlap"},
            }
        ),
        encoding="utf-8",
    )
    second_paths["raw"].write_text(
        json.dumps(
            {
                "0": {"Coordinates": {}, "Time": "00:00", "marker": "second-61"},
                "9": {"Coordinates": {}, "Time": "00:00", "marker": "second-overlap"},
            }
        ),
        encoding="utf-8",
    )
    half_info = {
        "half": 1,
        "source_rel": "input/videos/match_first_half.mp4",
        "native_fps": 30.0,
        "sampling_fps": 30,
        "clips": [
            {
                "name": "first_half_000.mp4",
                "stem": first_stem,
                "start_seconds": 0.0,
                "end_seconds": 2.0,
                "source_frame_start": 0,
                "status": "completed",
            },
            {
                "name": "first_half_001.mp4",
                "stem": second_stem,
                "start_seconds": 2.0,
                "end_seconds": 4.0,
                "source_frame_start": 61,
                "status": "completed",
            },
        ],
    }
    total_frames, raw_path, metadata_path = merge_completed_clips(root, half_info)
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert total_frames == 4
    assert list(raw) == ["0", "5", "61", "70"]
    assert raw["0"]["marker"] == "first-0"
    assert raw["5"]["marker"] == "first-5"
    assert raw["61"]["marker"] == "second-61"
    assert raw["70"]["marker"] == "second-overlap"
    assert raw["70"]["Time"] == "00:02"
    assert metadata["frame_indexing"] == "native"
    assert metadata["half"] == "first_half"
    assert metadata["live_processing"] is True
    assert metadata["source_video"] == "match_first_half.mp4"
    assert [record["frames"] for record in metadata["clips"]] == [2, 2]
    assert [record["source_frame_start"] for record in metadata["clips"]] == [0, 61]
    assert metadata["clips"][1]["frame_skip"] == 1


def test_discover_project_videos_finds_both_halves(tmp_path: Path) -> None:
    root = make_match(tmp_path)
    videos = discover_project_videos(root)
    assert set(videos) == {1, 2}
    assert videos[1].name == "match_first_half.mp4"
    assert videos[2].name == "match_second_half.mp4"
    single = tmp_path / "single"
    (single / "input" / "videos").mkdir(parents=True)
    (single / "output").mkdir()
    only = single / "input" / "videos" / "clip.mp4"
    only.write_bytes(b"x")
    assert discover_project_videos(single) == {1: only}


def test_process_live_project_progressive_merge_checkpoint_and_resume(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    config = make_config(tmp_path)
    progress: list[str] = []
    updates: list[tuple[int, str]] = []
    rates: list[float] = []
    result = process_live_project(
        root,
        active_half=2,
        config=config,
        on_progress=progress.append,
        on_annotations_updated=lambda half, path: updates.append((half, path)),
        on_rate=rates.append,
    )
    assert result.ok is True
    assert result.completed_clips == 4
    assert result.reused_clips == 0
    assert result.failed_clips == 0
    assert updates[0][0] == 2 and updates[2][0] == 1
    assert rates and all(rate == 9.5 for rate in rates)
    assert any("Running reference pipeline on 4 clip(s)" in item for item in progress)
    manifest = load_manifest(root)
    assert manifest["version"] == 1
    assert set(manifest["halves"]) == {"first_half", "second_half"}
    first_clips = manifest["halves"]["first_half"]["clips"]
    assert [clip["status"] for clip in first_clips] == ["completed", "completed"]
    assert [clip["frames"] for clip in first_clips] == [3, 3]
    assert first_clips[0]["source_frame_start"] == 1
    assert first_clips[1]["source_frame_start"] == 61
    for half_name in ("first_half", "second_half"):
        raw = json.loads(
            (root / "output" / "annotation" / half_name / "raw_coordinates.json").read_text(
                encoding="utf-8"
            )
        )
        assert list(raw) == ["1", "6", "10", "61", "66", "70"]
        assert raw["70"]["marker"].endswith("-overlap")
        assert raw["1"]["marker"].endswith("_000")
        assert raw["61"]["marker"].endswith("_001")
    script_log = config.script_path.with_suffix(".log")
    assert len(script_log.read_text(encoding="utf-8").splitlines()) == 4
    clip_dirs = [
        root / "output" / "processing" / half_name / "clips"
        for half_name in ("first_half", "second_half")
    ]
    for clip_dir in clip_dirs:
        assert clip_dir.exists() is False
    for half_name in ("first_half", "second_half"):
        assert (root / "output" / "processing" / half_name).exists() is False
        for index in range(2):
            stem = f"{half_name}_{index:03d}"
            paths = clip_output_paths(root, stem)
            assert paths["annotated"].exists() is False
            assert paths["raw_data"].exists() is False
            assert paths["processed_data"].exists() is False
            assert paths["raw"].is_file()
            assert paths["metadata"].is_file()

    progress.clear()
    updates.clear()
    resume = process_live_project(
        root,
        active_half=1,
        config=config,
        on_progress=progress.append,
        on_annotations_updated=lambda half, path: updates.append((half, path)),
    )
    assert resume.ok is True
    assert resume.completed_clips == 0
    assert resume.reused_clips == 4
    assert all("Running reference pipeline" not in item for item in progress)
    assert len(script_log.read_text(encoding="utf-8").splitlines()) == 4
    assert {half for half, _path in updates} == {1, 2}

    clip_output_paths(root, "first_half_001")["raw"].unlink()
    progress.clear()
    repaired = process_live_project(
        root,
        active_half=1,
        config=config,
        on_progress=progress.append,
    )
    assert repaired.ok is True
    assert repaired.completed_clips == 1
    assert repaired.reused_clips == 3
    log_lines = script_log.read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 5
    assert log_lines[-1] == "first_half_001.mp4"
    manifest = load_manifest(root)
    assert all(clip["status"] == "completed" for clip in manifest["halves"]["first_half"]["clips"])
    raw = json.loads(
        (root / "output" / "annotation" / "first_half" / "raw_coordinates.json").read_text(
            encoding="utf-8"
        )
    )
    assert list(raw) == ["1", "6", "10", "61", "66", "70"]
    for clip_dir in clip_dirs:
        assert clip_dir.exists() is False
    assert clip_output_paths(root, "first_half_001")["annotated"].exists() is False


def test_process_live_project_resume_reuses_layout_and_cached_outputs(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    config = make_config(tmp_path)
    first = process_live_project(root, active_half=1, config=config)
    assert first.ok is True

    def unexpected(name: str):
        def fail(*_args, **_kwargs):
            raise AssertionError(f"{name} should not be called on unchanged resume")

        return fail

    for name in (
        "probe_duration",
        "probe_fps",
        "probe_start_time",
        "probe_video_size",
        "keyframe_times",
        "verify_clip_output",
        "merge_completed_clips",
    ):
        monkeypatch.setattr(live_pipeline, name, unexpected(name))
    updates: list[tuple[int, str]] = []
    second = process_live_project(
        root,
        active_half=1,
        config=config,
        on_annotations_updated=lambda half, path: updates.append((half, path)),
    )
    assert second.ok is True
    assert second.completed_clips == 0
    assert second.reused_clips == 4
    assert {half for half, _path in updates} == {1, 2}


def test_process_live_project_skips_prepare_for_cached_pending_clip_file(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    config = make_config(tmp_path)
    first = process_live_project(root, active_half=1, config=config)
    assert first.ok is True
    manifest = load_manifest(root)
    for clip in manifest["halves"]["first_half"]["clips"]:
        if clip["stem"] == "first_half_001":
            clip["status"] = "pending"
            clip["frames"] = 0
            clip["clip_prepared"] = True
            clip.pop("output_signature", None)
    write_manifest(root, manifest)
    for key in ("raw", "metadata"):
        clip_output_paths(root, "first_half_001")[key].unlink()
    clip_file = root / "output" / "processing" / "first_half" / "clips" / "first_half_001.mp4"
    clip_file.parent.mkdir(parents=True, exist_ok=True)
    clip_file.write_bytes(b"existing-ready-clip")

    def fail_prepare(*_args, **_kwargs):
        raise AssertionError("prepared clip should not be re-cut")

    monkeypatch.setattr(live_pipeline, "_prepare_clip_entry", fail_prepare)
    second = process_live_project(root, active_half=1, config=config)
    assert second.ok is True
    assert second.completed_clips == 1
    assert second.reused_clips == 3
    assert all(
        clip["status"] == "completed"
        for clip in load_manifest(root)["halves"]["first_half"]["clips"]
    )
    assert clip_file.exists() is False


def test_remove_clip_outputs_prunes_empty_processing_dirs(tmp_path: Path) -> None:
    root = make_match(tmp_path)
    paths = clip_output_paths(root, "first_half_000")
    paths["raw"].parent.mkdir(parents=True)
    paths["raw"].write_text("{}", encoding="utf-8")
    live_pipeline.remove_clip_outputs(root, "first_half_000")
    assert paths["raw"].parent.exists() is False
    assert (root / "output" / "processing").exists() is False


def test_process_live_project_removes_legacy_data_outputs_and_empty_dirs(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    config = make_config(tmp_path)
    first = process_live_project(root, active_half=1, config=config)
    assert first.ok is True
    for half_name in ("first_half", "second_half"):
        for index in range(2):
            stem = f"{half_name}_{index:03d}"
            paths = clip_output_paths(root, stem)
            paths["raw_data"].write_text("[]", encoding="utf-8")
            paths["processed_data"].write_text("[]", encoding="utf-8")
        clip_dir = root / "output" / "processing" / half_name / "clips"
        clip_dir.mkdir(parents=True, exist_ok=True)
    second = process_live_project(root, active_half=1, config=config)
    assert second.ok is True
    assert second.reused_clips == 4
    for half_name in ("first_half", "second_half"):
        assert (root / "output" / "processing" / half_name).exists() is False
        for index in range(2):
            stem = f"{half_name}_{index:03d}"
            paths = clip_output_paths(root, stem)
            assert paths["raw_data"].exists() is False
            assert paths["processed_data"].exists() is False
            assert paths["raw"].is_file()
            assert paths["metadata"].is_file()


def test_process_live_project_skips_deleted_processed_clips_without_remaking(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    config = make_config(tmp_path)
    first = process_live_project(root, active_half=1, config=config)
    assert first.ok is True
    assert first.completed_clips == 4
    clip_dirs = [
        root / "output" / "processing" / half_name / "clips"
        for half_name in ("first_half", "second_half")
    ]
    for clip_dir in clip_dirs:
        assert list(clip_dir.glob("*.mp4")) == []
        for clip_file in clip_dir.glob("*"):
            clip_file.unlink()

    ffmpeg_calls: list[list[object]] = []
    monkeypatch.setattr(
        "app.processing.live_pipeline._run_ffmpeg",
        lambda command: ffmpeg_calls.append(list(command)),
    )
    progress: list[str] = []
    second = process_live_project(
        root,
        active_half=1,
        config=config,
        on_progress=progress.append,
    )
    assert second.ok is True
    assert second.completed_clips == 0
    assert second.reused_clips == 4
    assert ffmpeg_calls == []
    for clip_dir in clip_dirs:
        assert list(clip_dir.glob("*.mp4")) == []


def test_process_live_project_skips_existing_pending_clip_files(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    config = make_config(tmp_path)
    first = process_live_project(root, active_half=1, config=config)
    assert first.ok is True
    first_clips = load_manifest(root)["halves"]["first_half"]["clips"]
    pending_clip = root / "output" / "processing" / "first_half" / "clips" / "first_half_001.mp4"
    pending_clip.parent.mkdir(parents=True, exist_ok=True)
    pending_clip.write_bytes(b"existing-clip")
    for clip in first_clips:
        if clip["stem"] == "first_half_001":
            clip["status"] = "pending"
    manifest = load_manifest(root)
    manifest["halves"]["first_half"]["clips"] = first_clips
    write_manifest(root, manifest)
    ffmpeg_calls: list[list[object]] = []
    monkeypatch.setattr(
        "app.processing.live_pipeline._run_ffmpeg",
        lambda command: ffmpeg_calls.append(list(command)),
    )
    second = process_live_project(root, active_half=1, config=config)
    assert second.ok is True
    assert ffmpeg_calls == []
    assert pending_clip.exists() is False
    assert second.completed_clips == 0
    assert second.reused_clips == 4
    assert all(
        clip["status"] == "completed"
        for clip in load_manifest(root)["halves"]["first_half"]["clips"]
    )
    assert len(config.script_path.with_suffix(".log").read_text(encoding="utf-8").splitlines()) == 4


def test_process_live_project_respects_existing_canonical_annotations(
    tmp_path: Path, monkeypatch
) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    config = make_config(tmp_path)
    existing_dir = root / "output" / "annotation" / "first_half"
    existing_dir.mkdir(parents=True)
    (existing_dir / "raw_coordinates.json").write_text("{}", encoding="utf-8")
    (existing_dir / "metadata.json").write_text("{}", encoding="utf-8")
    result = process_live_project(root, active_half=1, config=config)
    assert result.ok is True
    assert result.skipped_halves == ("first_half",)
    assert result.completed_clips == 2
    log_lines = config.script_path.with_suffix(".log").read_text(encoding="utf-8").splitlines()
    assert all("first_half" not in line for line in log_lines)
    assert "first_half" not in load_manifest(root)["halves"]


def test_process_live_project_cancel_checkpoints_and_resumes(tmp_path: Path, monkeypatch) -> None:
    root = make_match(tmp_path)
    patch_live_probe(monkeypatch)
    monkeypatch.setenv("FAKE_HOLD_SECONDS", "30")
    config = make_config(tmp_path)
    cancel_event = threading.Event()
    updates: list[tuple[int, str]] = []

    def cancel_after_first(half: int, raw_path: str) -> None:
        updates.append((half, raw_path))
        cancel_event.set()

    result = process_live_project(
        root,
        active_half=1,
        config=config,
        on_annotations_updated=cancel_after_first,
        cancel_event=cancel_event,
    )
    assert result.cancelled is True
    assert result.ok is False
    assert result.completed_clips == 1
    assert result.failed_clips == 0
    assert "checkpointed" in result.message
    assert len(updates) == 1 and updates[0][0] == 1
    manifest = load_manifest(root)
    first_clips = manifest["halves"]["first_half"]["clips"]
    assert [clip["status"] for clip in first_clips] == ["completed", "pending"]
    second_clips = manifest["halves"]["second_half"]["clips"]
    assert [clip["status"] for clip in second_clips] == ["pending", "pending"]
    first_raw = root / "output" / "annotation" / "first_half" / "raw_coordinates.json"
    raw = json.loads(first_raw.read_text(encoding="utf-8"))
    assert list(raw) == ["1", "6", "10"]
    assert not (root / "output" / "annotation" / "second_half" / "raw_coordinates.json").exists()
    script_log = config.script_path.with_suffix(".log")
    assert script_log.read_text(encoding="utf-8").splitlines() == ["first_half_000.mp4"]

    monkeypatch.delenv("FAKE_HOLD_SECONDS")
    progress: list[str] = []
    resume_updates: list[tuple[int, str]] = []
    resumed = process_live_project(
        root,
        active_half=1,
        config=config,
        on_progress=progress.append,
        on_annotations_updated=lambda half, path: resume_updates.append((half, path)),
    )
    assert resumed.ok is True
    assert resumed.cancelled is False
    assert resumed.completed_clips == 3
    assert resumed.reused_clips == 1
    assert resumed.failed_clips == 0
    assert any("1 completed, 1 pending" in item for item in progress)
    assert {half for half, _path in resume_updates} == {1, 2}
    assert len(script_log.read_text(encoding="utf-8").splitlines()) == 4
    manifest = load_manifest(root)
    assert all(
        clip["status"] == "completed"
        for half_name in ("first_half", "second_half")
        for clip in manifest["halves"][half_name]["clips"]
    )
    raw = json.loads(first_raw.read_text(encoding="utf-8"))
    assert list(raw) == ["1", "6", "10", "61", "66", "70"]
    second_raw = root / "output" / "annotation" / "second_half" / "raw_coordinates.json"
    assert list(json.loads(second_raw.read_text(encoding="utf-8"))) == [
        "1",
        "6",
        "10",
        "61",
        "66",
        "70",
    ]


def test_process_match_action_runs_in_background_and_reloads_detections(
    qtbot, monkeypatch, templates_path: Path, tmp_path: Path, synthetic_video: Path
) -> None:
    sample = DeviceMetrics(
        cpu_percent=37.0,
        cpu_temp_c=61.0,
        gpu_percent=88.0,
        gpu_temp_c=70.0,
        dram_used_gb=12.5,
        dram_total_gb=32.0,
        dram_percent=39.1,
    )
    monkeypatch.setattr(
        "app.processing.device_metrics.DeviceMetricsSampler.sample", lambda _s: sample
    )
    root = make_match(tmp_path)
    shutil.copy(synthetic_video, root / "input" / "videos" / "match_first_half.mp4")
    shutil.copy(synthetic_video, root / "input" / "videos" / "match_second_half.mp4")
    patch_live_probe(monkeypatch)
    config = make_config(tmp_path)
    monkeypatch.setenv("FOOTBALL_PIPELINE_REPO", str(config.repo_root))
    monkeypatch.setenv("FOOTBALL_PIPELINE_PYTHON", str(config.python_executable))
    monkeypatch.setenv("FOOTBALL_PIPELINE_SCRIPT", str(config.script_path))
    monkeypatch.setenv("FOOTBALL_LIVE_CLIP_SECONDS", "2")
    monkeypatch.setenv("FOOTBALL_PIPELINE_SAMPLE_FPS", "30")
    db_path = root / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True)
    EventService.open(db_path, project_name="Match")
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        qtbot.waitUntil(
            lambda: (
                window.event_service is not None
                and window._metadata is not None
                and window._metadata.path
                and Path(window._metadata.path).name == "match_first_half.mp4"
            ),
            timeout=5000,
        )
        assert window.process_match_action.isEnabled() is True
        assert window.process_match_action.text() == "Process Match"
        assert window.fps_limit_spin.value() == 30
        window.fps_limit_spin.setValue(15)
        assert window.start_live_processing() is True
        assert window.process_match_action.text() == "Cancel Processing"
        assert window.process_match_action.isEnabled() is True
        assert window.device_metrics_label.isVisible() is True
        expected_raw = root / "output" / "annotation" / "first_half" / "raw_coordinates.json"
        qtbot.waitUntil(
            lambda: (
                not window.live_processing_controller.is_running
                and window.detection_dataset is not None
                and Path(window.detection_dataset.source_path).resolve() == expected_raw.resolve()
            ),
            timeout=20000,
        )
        assert window.detection_index is not None
        assert "Live processing finished" in window.statusBar().currentMessage()
        assert window.device_metrics_label.isVisible() is False
        assert window.device_metrics_label.text() == ""
        assert window.process_match_action.text() == "Process Match"
        assert window.process_match_action.isEnabled() is False
        assert window.start_live_processing() is False
        manifest_file = root / "output" / "processing" / "live_manifest.json"
        assert manifest_file.is_file()
        manifest = load_manifest(root)
        assert manifest["halves"]["first_half"]["sampling_fps"] == 15
        assert manifest["halves"]["second_half"]["sampling_fps"] == 15
        duration_ms = window.timeline_widget.duration_ms
        assert duration_ms > 0
        assert window.timeline_widget.processed_ranges_ms == ((0, duration_ms),)
    finally:
        window.close()
        QApplication.processEvents()


def test_project_open_loads_processed_ranges_into_timeline(
    qtbot, templates_path: Path, tmp_path: Path, synthetic_video: Path
) -> None:
    root = make_match(tmp_path)
    first_video = root / "input" / "videos" / "match_first_half.mp4"
    shutil.copy(synthetic_video, first_video)
    write_manifest(
        root,
        {
            "version": 1,
            "halves": {
                "first_half": {
                    "source_start": 0.0,
                    "source_rel": "input/videos/match_first_half.mp4",
                    "source_path": str(first_video),
                    "clips": [
                        {
                            "status": "completed",
                            "start_seconds": 0.0,
                            "end_seconds": 0.75,
                        },
                        {
                            "status": "pending",
                            "start_seconds": 0.75,
                            "end_seconds": 1.5,
                        },
                    ],
                }
            },
        },
    )
    db_path = root / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True)
    EventService.open(db_path, project_name="Match")
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        qtbot.waitUntil(
            lambda: (
                window._metadata is not None
                and Path(window._metadata.path).resolve() == first_video.resolve()
                and window._current_presentation is not None
                and window.timeline_widget.duration_ms > 0
            ),
            timeout=5000,
        )
        assert window.timeline_widget.processed_ranges_ms == ((0, 750),)
    finally:
        window.close()
        QApplication.processEvents()


def test_live_annotations_defer_detection_reload_while_playing(
    qtbot, templates_path: Path, tmp_path: Path, synthetic_video: Path
) -> None:
    root = make_match(tmp_path)
    first_video = root / "input" / "videos" / "match_first_half.mp4"
    shutil.copy(synthetic_video, first_video)
    db_path = root / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True)
    EventService.open(db_path, project_name="Match")
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        qtbot.waitUntil(
            lambda: (
                window._metadata is not None
                and Path(window._metadata.path).resolve() == first_video.resolve()
                and window._current_presentation is not None
            ),
            timeout=5000,
        )
        raw_path, _metadata_path = write_detection_file(
            root / "output" / "annotation" / "first_half",
            sample_reference_frames(),
        )
        window._live_processing_project_path = window._active_project_path
        window._playing = True
        window._on_live_annotations_updated(1, str(raw_path))
        assert window._pending_live_detection_path == str(raw_path)
        assert window.detection_dataset is None
        window._on_playback_state_changed(False)
        qtbot.waitUntil(
            lambda: (
                window.detection_dataset is not None
                and Path(window.detection_dataset.source_path).resolve() == raw_path.resolve()
            ),
            timeout=5000,
        )
        assert window._pending_live_detection_path is None
    finally:
        window.close()
        QApplication.processEvents()


def test_live_annotations_update_coalesces_while_detection_load_in_flight(
    qtbot, monkeypatch, templates_path: Path, tmp_path: Path, synthetic_video: Path
) -> None:
    root = make_match(tmp_path)
    first_video = root / "input" / "videos" / "match_first_half.mp4"
    shutil.copy(synthetic_video, first_video)
    db_path = root / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True)
    EventService.open(db_path, project_name="Match")
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    raw_one, _ = write_detection_file(
        root / "output" / "annotation" / "one", sample_reference_frames()
    )
    raw_two, _ = write_detection_file(
        root / "output" / "annotation" / "two", sample_reference_frames()
    )
    real_loader = detection_controller_module.load_reference_detections
    started = threading.Event()
    release = threading.Event()
    calls: list[str] = []

    def slow_first_loader(path, **kwargs):
        calls.append(str(path))
        if len(calls) == 1:
            started.set()
            release.wait(5)
        return real_loader(path, **kwargs)

    monkeypatch.setattr(detection_controller_module, "load_reference_detections", slow_first_loader)
    try:
        window.open_project_path(db_path)
        qtbot.waitUntil(
            lambda: (
                window._metadata is not None
                and Path(window._metadata.path).resolve() == first_video.resolve()
            ),
            timeout=5000,
        )
        window._live_processing_project_path = window._active_project_path
        window._on_live_annotations_updated(1, str(raw_one))
        qtbot.waitUntil(started.is_set, timeout=5000)
        assert window.detection_controller.is_loading is True
        window._on_live_annotations_updated(1, str(raw_two))
        assert window._pending_live_detection_path == str(raw_two)
        assert calls == [str(raw_one)]
        release.set()
        qtbot.waitUntil(
            lambda: (
                window.detection_dataset is not None
                and Path(window.detection_dataset.source_path).resolve() == raw_two.resolve()
            ),
            timeout=10000,
        )
        assert calls == [str(raw_one), str(raw_two)]
        assert window._pending_live_detection_path is None
        assert window.detection_controller.is_loading is False
    finally:
        release.set()
        window.close()
        QApplication.processEvents()


def test_process_match_action_cancels_and_resumes_checkpoint(
    qtbot,
    monkeypatch,
    templates_path: Path,
    tmp_path: Path,
    synthetic_video: Path,
) -> None:
    sample = DeviceMetrics(
        cpu_percent=42.0,
        cpu_temp_c=61.0,
        gpu_percent=88.0,
        gpu_temp_c=70.0,
        gpu_memory_used_mb=8192.0,
        gpu_memory_total_mb=16384.0,
        dram_used_gb=12.5,
        dram_total_gb=32.0,
        dram_percent=39.1,
    )
    monkeypatch.setattr(
        "app.processing.device_metrics.DeviceMetricsSampler.sample", lambda _s: sample
    )
    root = make_match(tmp_path)
    shutil.copy(synthetic_video, root / "input" / "videos" / "match_first_half.mp4")
    shutil.copy(synthetic_video, root / "input" / "videos" / "match_second_half.mp4")
    patch_live_probe(monkeypatch)
    config = make_config(tmp_path)
    monkeypatch.setenv("FOOTBALL_PIPELINE_REPO", str(config.repo_root))
    monkeypatch.setenv("FOOTBALL_PIPELINE_PYTHON", str(config.python_executable))
    monkeypatch.setenv("FOOTBALL_PIPELINE_SCRIPT", str(config.script_path))
    monkeypatch.setenv("FOOTBALL_LIVE_CLIP_SECONDS", "2")
    monkeypatch.setenv("FOOTBALL_PIPELINE_SAMPLE_FPS", "30")
    monkeypatch.setenv("FOOTBALL_PIPELINE_WORKERS", "1")
    monkeypatch.setenv("FAKE_HOLD_SECONDS", "30")
    db_path = root / "data" / "project.sqlite"
    db_path.parent.mkdir(parents=True)
    EventService.open(db_path, project_name="Match")
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    manifest_file = root / "output" / "processing" / "live_manifest.json"
    try:
        window.open_project_path(db_path)
        qtbot.waitUntil(
            lambda: (
                window._metadata is not None
                and Path(window._metadata.path).name == "match_first_half.mp4"
            ),
            timeout=5000,
        )
        assert window.start_live_processing() is True
        assert window.process_match_action.text() == "Cancel Processing"
        assert window.device_metrics_label.isVisible() is True
        qtbot.waitUntil(
            lambda: (
                "CPU 42% 61°C" in window.device_metrics_label.text()
                and "GPU 88% 70°C VRAM 8.0/16.0 GB (50%)" in window.device_metrics_label.text()
                and "DRAM 12.5/32.0 GB (39%)" in window.device_metrics_label.text()
                and "FPS 10" in window.device_metrics_label.text()
            ),
            timeout=5000,
        )
        window.metric_actions["gpu"].setChecked(False)
        qtbot.waitUntil(
            lambda: (
                "GPU" not in window.device_metrics_label.text()
                and "VRAM" not in window.device_metrics_label.text()
                and "CPU 42% 61°C" in window.device_metrics_label.text()
                and "FPS 10" in window.device_metrics_label.text()
            ),
            timeout=2000,
        )
        window.metric_actions["gpu"].setChecked(True)
        qtbot.waitUntil(
            lambda: "GPU 88% 70°C VRAM 8.0/16.0 GB (50%)" in window.device_metrics_label.text(),
            timeout=2000,
        )
        qtbot.waitUntil(
            lambda: (
                manifest_file.is_file()
                and load_manifest(root)["halves"]["first_half"]["clips"][0]["status"] == "completed"
            ),
            timeout=10000,
        )
        window.process_match_action.trigger()
        qtbot.waitUntil(
            lambda: (
                not window.live_processing_controller.is_running
                and "checkpointed" in window.statusBar().currentMessage()
            ),
            timeout=10000,
        )
        assert window.device_metrics_label.isVisible() is False
        assert window.device_metrics_label.text() == ""
        assert window.process_match_action.text() == "Process Match"
        assert window.process_match_action.isEnabled() is True
        manifest = load_manifest(root)
        assert [clip["status"] for clip in manifest["halves"]["first_half"]["clips"]] == [
            "completed",
            "pending",
        ]

        monkeypatch.delenv("FAKE_HOLD_SECONDS")
        expected_raw = root / "output" / "annotation" / "first_half" / "raw_coordinates.json"
        window.process_match_action.trigger()
        assert window.process_match_action.text() == "Cancel Processing"
        qtbot.waitUntil(
            lambda: (
                not window.live_processing_controller.is_running
                and window.detection_dataset is not None
                and Path(window.detection_dataset.source_path).resolve() == expected_raw.resolve()
                and "Live processing finished" in window.statusBar().currentMessage()
            ),
            timeout=20000,
        )
        assert window.process_match_action.text() == "Process Match"
        assert window.process_match_action.isEnabled() is False
        manifest = load_manifest(root)
        assert all(
            clip["status"] == "completed"
            for half_name in ("first_half", "second_half")
            for clip in manifest["halves"][half_name]["clips"]
        )
    finally:
        window.close()
        QApplication.processEvents()


def test_is_match_fully_processed_checks_manifest_and_canonical_fallbacks(tmp_path: Path) -> None:
    root = make_match(tmp_path, "manifest_complete")
    first = root / "input" / "videos" / "match_first_half.mp4"
    second = root / "input" / "videos" / "match_second_half.mp4"

    def half_entry(video: Path, statuses: tuple[str, ...], sampling_fps: int = 30) -> dict:
        return {
            "source_video": video.name,
            "source_rel": f"input/videos/{video.name}",
            "fingerprint": live_pipeline.source_fingerprint(video),
            "native_fps": 30.0,
            "source_start": 0.0,
            "sampling_fps": sampling_fps,
            "clip_seconds": 30.0,
            "pipeline_mode": live_pipeline.PIPELINE_MODE,
            "clips": [{"status": status} for status in statuses],
        }

    assert is_match_fully_processed(root) is False
    write_manifest(
        root,
        {
            "version": 1,
            "halves": {
                "first_half": half_entry(first, ("completed", "completed")),
                "second_half": half_entry(second, ("completed", "pending")),
            },
        },
    )
    assert is_match_fully_processed(root, sampling_fps=30, clip_seconds=30.0) is False
    write_manifest(
        root,
        {
            "version": 1,
            "halves": {
                "first_half": half_entry(first, ("completed", "completed")),
                "second_half": half_entry(second, ("completed", "completed")),
            },
        },
    )
    assert is_match_fully_processed(root, sampling_fps=30, clip_seconds=30.0) is True
    assert is_match_fully_processed(root, sampling_fps=15, clip_seconds=30.0) is False
    assert is_match_fully_processed(root, sampling_fps=30, clip_seconds=15.0) is False
    second.write_bytes(b"changed-source")
    assert is_match_fully_processed(root, sampling_fps=30, clip_seconds=30.0) is False

    canonical_root = make_match(tmp_path, "canonical_complete")
    write_detection_file(
        canonical_root / "output" / "annotation" / "first_half", sample_reference_frames()
    )
    assert is_match_fully_processed(canonical_root) is False
    write_detection_file(
        canonical_root / "output" / "annotation" / "second_half", sample_reference_frames()
    )
    assert is_match_fully_processed(canonical_root, sampling_fps=30, clip_seconds=30.0) is True


def test_process_match_action_requires_structured_project(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "flat.sqlite"
    EventService.open(db_path, project_name="Flat")
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        qtbot.waitUntil(lambda: window.event_service is not None, timeout=5000)
        assert window.process_match_action.isEnabled() is False
        assert window.start_live_processing() is False
        assert "structured match folder" in window.statusBar().currentMessage()
    finally:
        window.close()
        QApplication.processEvents()
