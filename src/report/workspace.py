"""Resolve the external match workspace selected with ``--root``.

The repository holds only code. Every match lives in its own folder, anywhere
on disk, with this layout::

    <match folder>/
        input/          # you put the recordings, event CSV and shot.json here
        output/         # every generated result, including output/report/

The match folder is chosen, in order, by:

1. ``--root <folder>`` on the command line;
2. the ``FOOTBALL_ROOT`` environment variable;
3. the ``root`` key of the repository's ``templates/config.json``.

``templates/config.json`` is the "set it once" option::

    {
      "root": "E:/football/match-2026-11-28"
    }

(The same file is the template copied into each match's ``input/config.json``;
only the repository copy's ``root`` is used for discovery, the copy's key is
ignored.) A relative ``root`` there is resolved against the repository root.
With one of
these configured, no script needs ``--root`` and every relative path argument
(``--input_dir``, ``--output_dir``, ``--events`` ...) is resolved against the
match folder, never against the current directory. Code, model weights and
templates stay in the repository and are resolved from ``__file__`` as before.

The root is also exported as ``FOOTBALL_ROOT`` for the Python sub-processes a
script spawns, so they see the same workspace even when they are invoked
without an explicit ``--root``.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterable, Optional, Union

ENV_VAR = "FOOTBALL_ROOT"
REPO_ROOT = Path(__file__).resolve().parents[2]
REPO_CONFIG = REPO_ROOT / "templates" / "config.json"
CONFIG_CANDIDATES = (
    Path("data") / "config.json",
    Path("config.json"),
    Path("input") / "config.json",
)

MISSING_ROOT_MESSAGE = (
    "No match workspace configured.\n"
    "Pass --root <match folder>, set FOOTBALL_ROOT, or put the folder in the "
    "\"root\" key of <repo>/templates/config.json. The folder contains input/ "
    "and output/ (output/ is created when missing). Example:\n"
    "  uv run scripts/<script>.py --root /path/to/match"
)

_ROOT: Optional[Path] = None


def set_root(path: Union[str, Path]) -> Path:
    """Use ``path`` as the match workspace and pass it on to child processes."""
    global _ROOT
    root = Path(path).expanduser()
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    else:
        root = root.resolve()
    if not root.exists():
        raise SystemExit(f"Match folder does not exist: {root}")
    if not root.is_dir():
        raise SystemExit(f"Match folder is not a directory: {root}")
    _ROOT = root
    os.environ[ENV_VAR] = str(root)
    return root


def _config_file_root() -> Optional[Path]:
    """The workspace configured in the repository's ``templates/config.json``.

    An absent file, or a blank ``root``, means "not configured". A relative
    ``root`` is resolved against the repository root. The copy of this file in
    a match's ``input/`` folder is the match config and is never read for the
    root, so a copied ``root`` key is harmless.
    """
    if not REPO_CONFIG.is_file():
        return None
    try:
        data = json.loads(REPO_CONFIG.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot read {REPO_CONFIG}: {exc}") from None
    if not isinstance(data, dict):
        raise SystemExit(
            f"{REPO_CONFIG} must be a JSON object with a \"root\" key."
        )
    value = data.get("root")
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if not isinstance(value, str):
        raise SystemExit(
            f"{REPO_CONFIG}: \"root\" must be a string, got {value!r}."
        )
    candidate = Path(value.strip()).expanduser()
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    return candidate


def _inherited_root() -> Optional[Path]:
    """The root from ``FOOTBALL_ROOT`` or ``config.json``, if one is set."""
    inherited = os.environ.get(ENV_VAR)
    if inherited:
        return set_root(inherited)
    configured = _config_file_root()
    return set_root(configured) if configured is not None else None


def is_configured() -> bool:
    """Whether a root is set here, inherited, or configured in ``config.json``."""
    return (
        _ROOT is not None
        or bool(os.environ.get(ENV_VAR))
        or _config_file_root() is not None
    )


def root() -> Path:
    """The match workspace; fail with instructions when it is not configured."""
    if _ROOT is not None:
        return _ROOT
    inherited = _inherited_root()
    if inherited is None:
        raise SystemExit(MISSING_ROOT_MESSAGE)
    return inherited


def configure(root_arg: Optional[Union[str, Path]] = None) -> Path:
    """Use an explicit ``--root`` when given, else the inherited/configured one."""
    if root_arg is not None:
        return set_root(root_arg)
    return root()


def path(*parts: str) -> Path:
    """A path inside the match workspace: ``path("output", "match_stats")``."""
    return root().joinpath(*parts)


def config_path() -> Path:
    """The match config: data/config.json, config.json, or input/config.json."""
    match_root = root()
    for relative in CONFIG_CANDIDATES:
        candidate = match_root / relative
        if candidate.is_file():
            return candidate
    structured = (match_root / "input").is_dir() and (match_root / "output").is_dir()
    if structured or (match_root / "data").is_dir():
        return match_root / CONFIG_CANDIDATES[0]
    return match_root / CONFIG_CANDIDATES[1]


def resolve(value: Union[str, Path]) -> Path:
    """Resolve a CLI/config path: absolute stays, relative is root-relative."""
    candidate = Path(value).expanduser()
    return candidate if candidate.is_absolute() else (root() / candidate)


def set_root_from_argv(argv: Optional[Iterable[str]] = None) -> Optional[Path]:
    """Set the root from ``--root`` in ``argv`` before config modules import.

    Scripts that read ``input/config.json`` at import time call this first, so
    the config file is located in the right workspace. Spawned sub-processes
    inherit ``FOOTBALL_ROOT`` from their parent and need no flag.
    """
    arguments = list(sys.argv[1:] if argv is None else argv)
    for index, argument in enumerate(arguments):
        if argument == "--root":
            if index + 1 < len(arguments):
                return set_root(arguments[index + 1])
            return None
        if argument.startswith("--root="):
            return set_root(argument.split("=", 1)[1])
    return _inherited_root()
