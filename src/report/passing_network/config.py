"""Pitch tile grid, xThreat training settings and team names.

They come from the match workspace's single config file,
``<root>/input/config.json`` (``root`` is the folder passed with ``--root``)::

    {
      "language": 1,
      "xthreat": {
        "pitch_tiles": {"x": 8, "y": 6},
        "epochs": 3
      },
      "team_names": {
        "1": "Home team",
        "2": "Away team"
      }
    }

The file is read when this module is imported, so ``PitchData`` (which builds
its tile graph from ``PitchMeta``) always sees the configured grid. ``epochs``
is the default value-iteration count used by ``xThreat.fit``/``fit_weighted``
and by ``build_xthreat.py``; ``--epochs`` on the CLI still overrides it.

``team_names`` maps the CSV ``team`` values (``"1"`` and ``"2"``) to the names
shown in figure titles and used in output file names. When a team has no
configured name, ``team_label`` falls back to ``Team <id>`` and ``team_slug``
to ``team<id>``, which is the pre-name behaviour.

``report.match_time`` is the free-form match date/time printed on the report
cover above the score (``match_time()`` returns it, empty when unset).

The top-level ``language`` key sets the language of everything the report
pipeline writes: the report text, the big section headings the LaTeX template
adds, and the titles/labels inside every regenerated figure. It is ``0`` for
English and ``1`` for Chinese (``"english"``/``"chinese"`` are accepted too),
and ``language()`` returns ``"en"`` or ``"zh"``. Figures and the report are
built in one language per run, so switching the key means re-running
``scripts/generate_passing_network.py`` before the report scripts.

Missing keys (or a missing file/section) fall back to the defaults below.
"""

import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Union

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import workspace  # noqa: E402 - the shared root resolver lives beside this package

# When no root is configured yet (for example while printing --help), fall
# back to a relative path so importing this module does not fail; any real run
# resolves the workspace before this module is imported.
CONFIG_PATH = (
    workspace.config_path()
    if workspace.is_configured()
    else Path("data") / "config.json"
)

DEFAULT_PITCH_X = 8
DEFAULT_PITCH_Y = 6
DEFAULT_EPOCHS = 3
DEFAULT_TEAM_NAMES: Dict[str, str] = {}
# Language codes and their config spellings: 0 = English, 1 = Chinese.
LANGUAGE_EN = "en"
LANGUAGE_ZH = "zh"
DEFAULT_LANGUAGE = LANGUAGE_ZH

# Characters Windows does not allow in a file name; whitespace becomes "_".
_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def load_config(path: Union[str, Path] = CONFIG_PATH) -> Dict[str, Any]:
    """Read the JSON config; an absent file means "use the defaults"."""
    path = Path(path)
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON object: {path}")
    return data


_SECTION_CACHE: Dict[Any, Dict[str, Any]] = {}


def _config_cache_key(path: Path) -> Optional[tuple[str, int, int]]:
    try:
        stat = path.stat()
    except OSError:
        return None
    return (str(path.resolve()), int(stat.st_mtime_ns), int(stat.st_size))


def load_section(
    path: Union[str, Path] = CONFIG_PATH, name: str = "xthreat"
) -> Dict[str, Any]:
    """The section named ``name`` from the shared config file."""
    config_path = Path(path)
    key = _config_cache_key(config_path)
    if key is None:
        data = load_config(config_path)
    else:
        data = _SECTION_CACHE.get(key)
        if data is None:
            data = load_config(config_path)
            _SECTION_CACHE[key] = data
    section = data.get(name, {})
    if not isinstance(section, dict):
        raise ValueError(f"Config {path}: '{name}' must be a JSON object.")
    return section


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"xThreat config: {name} must be an integer, got {value!r}."
        )
    if value <= 0:
        raise ValueError(f"xThreat config: {name} must be greater than 0.")
    return value


_config = load_section()
_tiles = _config.get("pitch_tiles", {})
if not isinstance(_tiles, dict):
    raise ValueError("xThreat config: 'pitch_tiles' must be a JSON object.")


class PitchMeta:
    """Pitch tile grid: ``x`` tiles along the pitch, ``y`` tiles across it.

    Tiles partition the model's normalized 0-100 coordinate frame, so one tile
    is ``100 / x`` by ``100 / y`` units (13.1 m x 11.3 m for the default 8 x 6
    on a 105 x 68 m pitch).
    """

    x = _positive_int(_tiles.get("x", DEFAULT_PITCH_X), "pitch_tiles.x")
    y = _positive_int(_tiles.get("y", DEFAULT_PITCH_Y), "pitch_tiles.y")
    x_length = 100 / x
    y_length = 100 / y


EPOCHS = _positive_int(_config.get("epochs", DEFAULT_EPOCHS), "epochs")


def _parse_team_names(section: Dict[str, Any]) -> Dict[str, str]:
    """Validate the ``team_names`` section: team id -> non-empty name."""
    names: Dict[str, str] = {}
    for key, value in section.items():
        team_id = str(key).strip()
        if not team_id:
            continue
        if isinstance(value, bool) or not isinstance(value, str) or not value.strip():
            continue
        names[team_id] = value.strip()
    return names


TEAM_NAMES = _parse_team_names(load_section(name="team_names"))


def _parse_language(value: Any) -> str:
    """The ``language`` key as a code: 0/english -> ``en``, 1/chinese -> ``zh``."""
    if value is None:
        return DEFAULT_LANGUAGE
    if isinstance(value, bool):
        raise ValueError(
            f"config: language must be 0 (english) or 1 (chinese), got {value!r}."
        )
    if isinstance(value, int):
        if value == 0:
            return LANGUAGE_EN
        if value == 1:
            return LANGUAGE_ZH
    elif isinstance(value, str):
        text = value.strip().lower()
        if text in ("0", "en", "eng", "english"):
            return LANGUAGE_EN
        if text in ("1", "zh", "chi", "chinese", "中文"):
            return LANGUAGE_ZH
    raise ValueError(
        f"config: language must be 0 (english) or 1 (chinese), got {value!r}."
    )


LANGUAGE = _parse_language(load_config().get("language"))


def language() -> str:
    """The configured report/figure language: ``"en"`` or ``"zh"``."""
    return LANGUAGE


def match_time() -> str:
    """``report.match_time``: the match date/time printed on the report cover.

    A free-form string such as ``"2026-11-27 19:35"``; it is shown above the
    score. An empty value leaves the report to print an em dash.
    """
    value = load_section(name="report").get("match_time", "")
    if value is None:
        return ""
    if isinstance(value, bool) or not isinstance(value, str):
        raise ValueError(
            f"report config: match_time must be a string, got {value!r}."
        )
    return value.strip()


def report_focus_teams() -> list[str]:
    """Team ids the report covers: both teams unless ``report.focus_team`` is set.

    ``focus_team`` may be one team id ("1" / "2") or a list of ids; an absent
    or empty value keeps the default two-team report. ``FOOTBALL_REPORT_FOCUS_TEAM``
    (comma-separated team ids or "both") overrides the config value.
    """
    override = os.environ.get("FOOTBALL_REPORT_FOCUS_TEAM")
    if override is not None and override.strip():
        text = override.strip().lower()
        if text in ("both", "all"):
            return ["1", "2"]
        ids = [item.strip() for item in text.split(",") if item.strip()]
        unknown = [item for item in ids if item not in ("1", "2")]
        if not ids or unknown:
            raise ValueError(
                "FOOTBALL_REPORT_FOCUS_TEAM must use team ids 1/2 or 'both', "
                f"got {override!r}."
            )
        seen: list[str] = []
        for item in ids:
            if item not in seen:
                seen.append(item)
        return seen
    value = load_section(name="report").get("focus_team")
    if value is None or value == "" or value == []:
        return ["1", "2"]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        ids = [str(value)]
    elif isinstance(value, str):
        ids = [value]
    elif isinstance(value, list):
        ids = [str(item) for item in value]
    else:
        raise ValueError(
            f"report config: focus_team must be a team id or list, got {value!r}."
        )
    ids = [item.strip() for item in ids if item.strip()]
    unknown = [item for item in ids if item not in ("1", "2")]
    if not ids or unknown:
        raise ValueError(
            f"report config: focus_team must use team ids 1/2, got {value!r}."
        )
    seen: list[str] = []
    for item in ids:
        if item not in seen:
            seen.append(item)
    return seen


def report_min_actions() -> int:
    """Minimum outgoing passes + dribbles for a player's report-table row.

    ``report.min_actions`` (default 0, keeping every player); a player whose
    passes plus dribbles are below it is left out of the report tables.
    """
    value = load_section(name="report").get("min_actions", 0)
    if value is None or value == "":
        return 0
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(
            f"report config: min_actions must be a number, got {value!r}."
        )
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(
            f"report config: min_actions must be a number, got {value!r}."
        ) from exc
    if number < 0:
        raise ValueError(
            f"report config: min_actions must be >= 0, got {value!r}."
        )
    return int(number)


def match_split() -> Optional[float]:
    """Raw event-clock minute where a second match starts, or ``None``.

    ``report.match_split`` marks a combined multi-match CSV: the xG race draws
    a boundary line there and restarts the second match's clock from 00:00.
    """
    value = load_section(name="report").get("match_split")
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"report config: match_split must be a number, got {value!r}."
        )
    split = float(value)
    if split <= 0.0:
        raise ValueError(
            f"report config: match_split must be > 0, got {value!r}."
        )
    return split


def team_label(team_id: Any) -> str:
    """Display name for a team id: the configured name, else ``Team <id>``."""
    name = TEAM_NAMES.get(str(team_id))
    return name if name else f"Team {team_id}"


def team_slug(team_id: Any) -> str:
    """File-name label for a team id: path-safe name, else ``team<id>``."""
    name = TEAM_NAMES.get(str(team_id))
    if not name:
        return f"team{team_id}"
    slug = _UNSAFE_FILENAME_CHARS.sub("_", name)
    slug = re.sub(r"\s+", "_", slug).strip(" ._")
    return slug or f"team{team_id}"
