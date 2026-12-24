from __future__ import annotations

import runpy
import sys
import time
from pathlib import Path

MARKER = "__FOOTBALL_CLIP_START__"


def _pipeline_src_dir(script_path: Path) -> Path:
    for candidate in (script_path.parent, *script_path.parents):
        if (candidate / "pipeline" / "__init__.py").is_file():
            return candidate
    return script_path.parent


def _install_timing_hooks(script_path: Path) -> None:
    repo_src = _pipeline_src_dir(script_path)
    if repo_src.is_dir() and str(repo_src) not in sys.path:
        sys.path.insert(0, str(repo_src))
    try:
        import pipeline.video_io as video_io
    except Exception:
        return
    original_read_video = getattr(video_io, "read_video", None)
    if original_read_video is None:
        return

    def timed_read_video(path, fps=24, *args, **kwargs):
        try:
            stem = Path(str(path)).stem
            print(f"{MARKER} {time.monotonic():.6f} {stem}", flush=True)
        except Exception:
            pass
        return original_read_video(path, fps, *args, **kwargs)

    video_io.read_video = timed_read_video


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("usage: pipeline_launcher.py <script> [args...]")
    script_path = Path(sys.argv[1]).resolve()
    script_args = sys.argv[2:]
    _install_timing_hooks(script_path)
    sys.argv = [str(script_path), *script_args]
    runpy.run_path(str(script_path), run_name="__main__")


if __name__ == "__main__":
    main()
