from __future__ import annotations

import sys
from pathlib import Path

from app.core.paths import APP_ROOT
from app.processing import live_pipeline
from app.processing.live_pipeline import PipelineConfig, default_pipeline_python

WEIGHT_FILES = (
    "detector_medium.pt",
    "detector_medium.onnx",
    "keypoints_main.pth",
    "osnet_x0_25_msmt17.pt",
)


def test_pipeline_defaults_live_inside_project(monkeypatch) -> None:
    for name in (
        "FOOTBALL_PIPELINE_REPO",
        "FOOTBALL_PIPELINE_PYTHON",
        "FOOTBALL_PIPELINE_SCRIPT",
        "FOOTBALL_LIVE_CLIP_SECONDS",
        "FOOTBALL_PIPELINE_SAMPLE_FPS",
        "FOOTBALL_PIPELINE_WORKERS",
    ):
        monkeypatch.delenv(name, raising=False)
    config = PipelineConfig.from_environment()
    assert live_pipeline.DEFAULT_PIPELINE_REPO == APP_ROOT / "src" / "pipeline"
    assert config.repo_root == APP_ROOT / "src" / "pipeline"
    assert config.script_path == APP_ROOT / "src" / "pipeline" / "run_pipeline.py"
    assert config.script_path.is_file()
    assert (APP_ROOT / "src" / "pipeline" / "__init__.py").is_file()
    assert (APP_ROOT / "src" / "pipeline" / "postprocessing" / "processor.py").is_file()
    assert config.python_executable.is_file()
    assert config.python_executable in {Path(sys.executable), default_pipeline_python()}
    assert (config.repo_root / "pyproject.toml").is_file()
    assert (config.repo_root / "uv.lock").is_file()
    weights_dir = APP_ROOT / "src" / "pipeline" / "weights"
    for filename in WEIGHT_FILES:
        assert (weights_dir / filename).is_file()
