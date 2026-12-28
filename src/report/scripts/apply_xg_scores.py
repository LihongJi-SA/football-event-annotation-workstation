"""Score the shots in shot.json and write the xG values into a new event CSV column.

One command for the whole scoring step. Every open-play shot in the ``shot.json`` written by
``scripts/extract_shot_clips.py`` is scored with the XGBoost model in ``src/xg-inference/``: the
file is read with that bundle's input contract (coordinate entries built from ``shot`` /
``goalkeeper`` / ``defenders`` / ``teammates``, or raw shot records with ``location`` +
``shot_freeze_frame``), the features are derived here and the model scores them in one run. The
result is matched to the event CSV on time and team: the matched row's ``xg`` value becomes the
xG. The xG is written to its own ``xg`` column (appended when the CSV does not have one); the
existing ``score`` column is left untouched, since it records the shot outcome (1 goal / 0 no
goal), not an expectation. The model scores open-play shots only, so ``penalty`` rows are never
scored; they always get :data:`PENALTY_XG` (0.75). A shot that is missing from ``shot.json``, or
whose entry has no coordinates filled in yet, keeps its original xG value and is reported.

The feature construction and attacking-direction handling are the ones documented in
``src/xg-inference/docs/input_format.md``. To score a JSON file — or a single shot — to a
standalone CSV/JSON report, use the bundle's own CLI, ``src/xg-inference/xg_predict.py``.

Usage (``--root`` is the match folder that contains input/ and output/):
    uv run scripts/apply_xg_scores.py --root /path/to/match
    uv run scripts/apply_xg_scores.py --root /path/to/match --shots input/shots/shot.json \
        --events input/events/match.csv -o output/match-with-xg.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
BUNDLE = REPO_ROOT / "xg_inference"
if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import workspace  # noqa: E402 - shared workspace resolver

try:
    from xg_model import (  # noqa: E402  (the model lives in the self-contained bundle)
        FRAME_FEATURES,
        PITCH_LENGTH,
        PITCH_WIDTH,
        XGModel,
        as_bool,
        build_shot_record,
        check_pitch_bounds,
        normalize_freeze_frame,
    )
except ImportError as exc:  # numpy/xgboost missing from the interpreter
    raise SystemExit(
        f"cannot import the xG model ({exc}); run with `uv run scripts/apply_xg_scores.py`"
    ) from None

DEFAULT_PREPROCESSOR = BUNDLE / "model" / "xG_preprocessor.json"

# ---------------------------------------------------------------------------
# Event CSV side
# ---------------------------------------------------------------------------

# Event CSV team ids map onto the shot.json team names.
TEAM_NAMES = {"1": "team1", "2": "team2"}
# The xG model scores open-play shots only, so penalties are given this fixed xG instead.
PENALTY_XG = "0.75"
# Event CSV column holding the xG. The outcome column (``score``) is never written to.
XG_COLUMN = "xg"

# ---------------------------------------------------------------------------
# Scoring side: the shot.json contract from src/xg-inference/docs/input_format.md
# ---------------------------------------------------------------------------

# Same column order as model/xG_model_features.md and examples/sample_features.csv.
COLUMNS = [
    "shot_body_part",
    "play_pattern",
    "shot_technique",
    "shot_first_time",
    "under_pressure",
    "shot_distance",
    "shot_angle",
    *FRAME_FEATURES,
]

BODY_PARTS = ["Head", "Left Foot", "Other", "Right Foot"]
PLAY_PATTERNS = [
    "From Corner",
    "From Counter",
    "From Free Kick",
    "From Goal Kick",
    "From Keeper",
    "From Kick Off",
    "From Throw In",
    "Other",
    "Regular Play",
]
TECHNIQUES = [
    "Backheel",
    "Diving Header",
    "Half Volley",
    "Lob",
    "Normal",
    "Overhead Kick",
    "Volley",
]

TEAM_DIRECTION = {"team1": "left", "team2": "right"}

BATCH_FIELDS = {
    "time",
    "shot_id",
    "team",
    # The shot's 1/0 outcome, carried in shot.json for training/evaluation; not a model input.
    "score",
    "attacking_direction",
    "shot",
    "goalkeeper",
    "gk",
    "defenders",
    "defender",
    "teammates",
    "teammate",
    "shot_body_part",
    "play_pattern",
    "shot_technique",
    "shot_first_time",
    "under_pressure",
}


@dataclass(frozen=True)
class ScoringDefaults:
    """Feature defaults for shot.json fields an entry leaves out.

    A shot.json entry overrides any of them with its own field; the values are the ones the
    scorer has always used.
    """

    body_part: str = "Right Foot"
    play_pattern: str = "Regular Play"
    technique: str = "Normal"
    first_time: bool = False
    under_pressure: bool = False
    attacking_direction: str = "auto"


# ---------------------------------------------------------------------------
# File input parsing
# ---------------------------------------------------------------------------


def _alias(entry: dict[str, Any], primary: str, alias: str) -> Any:
    if primary in entry and alias in entry:
        raise ValueError(f"use either {primary!r} or {alias!r}, not both")
    if primary in entry:
        return entry[primary]
    return entry.get(alias)


def _coordinate(value: Any, field: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{field} must be a pair [x, y], got {value!r}")
    result: list[float] = []
    for axis, item in zip(("x", "y"), value):
        if isinstance(item, bool) or not isinstance(item, (int, float)):
            raise ValueError(f"{field} {axis} must be a number, got {item!r}")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"{field} {axis} must be finite, got {item!r}")
        result.append(number)
    return result


def _coordinate_list(value: Any, field: str) -> list[list[float]]:
    if value is None:
        return []
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{field} must be a list of [x, y] pairs, got {value!r}")
    if len(value) == 2 and all(
        isinstance(item, (int, float)) and not isinstance(item, bool) for item in value
    ):
        return [_coordinate(value, field)]
    return [
        _coordinate(item, f"{field}[{index}]")
        for index, item in enumerate(value, start=1)
    ]


def _choice(value: Any, allowed: Sequence[str], field: str, default: str) -> str:
    if value is None or (isinstance(value, str) and not value.strip()):
        return default
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{field} must be one of {list(allowed)}, got {value!r}")
    return value


def _boolean(value: Any, field: str, default: bool) -> bool:
    if value is None:
        return default
    try:
        return as_bool(value, field)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc


def load_batch(path: Path) -> list[Any]:
    """Read a JSON array, an object with ``shots``, or JSONL (one shot per line)."""
    if str(path) == "-":
        text = sys.stdin.read()
    else:
        text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("batch input is empty")

    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        entries: list[Any] = []
        for line_number, line in enumerate(text.splitlines(), start=1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON on line {line_number}: {exc.msg}"
                ) from exc
        data = entries

    if isinstance(data, dict):
        if "shots" in data:
            data = data["shots"]
        elif any(key in data for key in ("shot", "location", "shot_freeze_frame")) or (
            all(name in data for name in FRAME_FEATURES)
        ):
            data = [data]
        else:
            raise ValueError(
                "JSON object must contain a 'shots' array or be a single shot object"
            )
    if not isinstance(data, list):
        raise ValueError("batch input must be a JSON array, JSONL, or an object with 'shots'")
    if not data:
        raise ValueError("batch input contains no shots")
    return data


# ---------------------------------------------------------------------------
# Feature construction
# ---------------------------------------------------------------------------


def resolve_attacking_direction(
    direction: str,
    shot: Sequence[float],
    goalkeeper: Sequence[float] | None,
) -> tuple[str, str]:
    """Return ``(direction, source)``, resolving ``auto`` from the coordinates."""
    if direction not in ("auto", "right", "left"):
        raise ValueError(f"attacking direction must be auto/right/left, got {direction!r}")
    if direction != "auto":
        return direction, "explicit"

    midpoint = PITCH_LENGTH / 2.0
    if goalkeeper is not None:
        # The goalkeeper defends the goal being attacked, so their x position
        # identifies the target end.
        direction = "right" if goalkeeper[0] > midpoint else "left"
        return direction, "inferred from goalkeeper x"

    # No goalkeeper: a shot in the left half almost always attacks the left
    # goal (and vice versa).  Set attacking_direction when that is not the case.
    direction = "right" if shot[0] > midpoint else "left"
    return direction, "inferred from shot x"


def normalize_xy(
    xy: Sequence[float],
    direction: str,
    label: str,
) -> list[float]:
    """Validate one coordinate and rotate it into right-attacking space."""
    check_pitch_bounds(xy, label)
    x, y = float(xy[0]), float(xy[1])
    if direction == "right":
        return [x, y]
    return [PITCH_LENGTH - x, PITCH_WIDTH - y]


def _player(xy: Sequence[float], *, teammate: bool, goalkeeper: bool) -> dict[str, Any]:
    return {
        "player_pos": [float(xy[0]), float(xy[1])],
        "is_teammate": teammate,
        "is_goalkeeper": goalkeeper,
    }


def build_feature_row(
    *,
    shot: Sequence[float],
    goalkeeper: Sequence[float] | None,
    defenders: Sequence[Sequence[float]],
    teammates: Sequence[Sequence[float]],
    body_part: str,
    play_pattern: str,
    technique: str,
    first_time: bool,
    under_pressure: bool,
    direction: str,
) -> dict[str, Any]:
    """Derive the eight numeric features and return one model row."""
    location = normalize_xy(shot, direction, "shot location")
    frames: list[dict[str, Any]] = []

    if goalkeeper is not None:
        frames.append(
            _player(
                normalize_xy(goalkeeper, direction, "goalkeeper location"),
                teammate=False,
                goalkeeper=True,
            )
        )
    for index, defender in enumerate(defenders, start=1):
        frames.append(
            _player(
                normalize_xy(defender, direction, f"defender {index} location"),
                teammate=False,
                goalkeeper=False,
            )
        )
    for index, teammate in enumerate(teammates, start=1):
        frames.append(
            _player(
                normalize_xy(teammate, direction, f"teammate {index} location"),
                teammate=True,
                goalkeeper=False,
            )
        )

    row = {
        "location": location,
        "shot_freeze_frame": frames,
        "shot_body_part": body_part,
        "play_pattern": play_pattern,
        "shot_technique": technique,
        "shot_first_time": bool(first_time),
        "under_pressure": bool(under_pressure),
    }
    record = build_shot_record(row)
    return {column: record[column] for column in COLUMNS}


def _entry_direction(
    entry: dict[str, Any],
    default_direction: str,
    *,
    strict_team: bool = True,
) -> str:
    explicit = entry.get("attacking_direction")
    if explicit is not None:
        if not isinstance(explicit, str):
            raise ValueError(f"attacking_direction must be auto/right/left, got {explicit!r}")
        explicit = explicit.strip().lower()
        if explicit not in ("auto", "right", "left"):
            raise ValueError(f"attacking_direction must be auto/right/left, got {explicit!r}")

    team = entry.get("team")
    if team is not None:
        team_key = team.strip().lower() if isinstance(team, str) else None
        if team_key in TEAM_DIRECTION:
            team_direction = TEAM_DIRECTION[team_key]
            if explicit in (None, "auto"):
                explicit = team_direction
            elif explicit != team_direction:
                raise ValueError(
                    f"team {team_key!r} implies attacking_direction {team_direction!r}, "
                    f"but {explicit!r} was given"
                )
        elif strict_team:
            raise ValueError(f"team must be 'team1' or 'team2', got {team!r}")
        # Lenient mode (raw shot records): a non-team1/team2 'team' field is
        # ordinary metadata and does not describe the attacking direction.

    return default_direction if explicit is None else explicit


def _apply_record_defaults(
    entry: dict[str, Any], defaults: ScoringDefaults
) -> dict[str, Any]:
    """Fill omitted categorical/boolean fields in a raw shot record."""
    record_input = dict(entry)
    for name, default in (
        ("shot_body_part", defaults.body_part),
        ("play_pattern", defaults.play_pattern),
        ("shot_technique", defaults.technique),
        ("shot_first_time", defaults.first_time),
        ("under_pressure", defaults.under_pressure),
    ):
        value = record_input.get(name)
        if (
            value is None
            or (isinstance(value, float) and math.isnan(value))
            or (isinstance(value, str) and not value.strip())
        ):
            record_input[name] = default
    return record_input


def _rotate_record(entry: dict[str, Any]) -> dict[str, Any]:
    """Rotate a raw shot record 180 degrees into right-attacking coordinates."""
    location = entry.get("location")
    frame = entry.get("shot_freeze_frame")
    if location is None and frame is None:
        raise ValueError(
            "cannot rotate a shot record with attacking_direction 'left' "
            "without 'location' or 'shot_freeze_frame'"
        )

    rotated = dict(entry)
    if location is not None:
        rotated["location"] = normalize_xy(
            _coordinate(location, "location"), "left", "location"
        )
    if frame is not None:
        players: list[dict[str, Any]] = []
        for index, player in enumerate(normalize_freeze_frame(frame), start=1):
            if not isinstance(player, dict):
                raise ValueError(
                    f"shot_freeze_frame[{index}] must be an object, got {player!r}"
                )
            key = next(
                (name for name in ("player_pos", "location") if player.get(name) is not None),
                None,
            )
            if key is None:
                raise ValueError(
                    f"shot_freeze_frame[{index}] has no 'player_pos' or 'location'"
                )
            copy = dict(player)
            copy[key] = normalize_xy(
                _coordinate(player[key], f"shot_freeze_frame[{index}].{key}"),
                "left",
                f"shot_freeze_frame[{index}].{key}",
            )
            players.append(copy)
        rotated["shot_freeze_frame"] = players
    return rotated


def _build_record_row(
    entry: dict[str, Any],
    defaults: ScoringDefaults,
) -> tuple[dict[str, Any], str, str]:
    """Build a row from a raw shot record (``location``/``shot_freeze_frame``)."""
    direction_spec = _entry_direction(entry, defaults.attacking_direction, strict_team=False)
    if direction_spec == "left":
        record_input = _rotate_record(entry)
        direction, source = "left", "rotated to right-attacking"
    else:
        record_input = entry
        direction = "right"
        source = (
            "raw record"
            if direction_spec == "right"
            else "raw record (assumed right-attacking)"
        )

    record = build_shot_record(_apply_record_defaults(record_input, defaults))
    row = {column: record[column] for column in COLUMNS}

    shot_time = _alias(entry, "time", "shot_id")
    if shot_time is not None:
        row["time"] = str(shot_time)
    return row, direction, source


def _build_coordinate_row(
    entry: dict[str, Any],
    defaults: ScoringDefaults,
) -> tuple[dict[str, Any], str, str]:
    """Build a row from a coordinate entry (``shot``/``goalkeeper``/...)."""
    unknown = sorted(set(entry) - BATCH_FIELDS)
    if unknown:
        raise ValueError(f"unknown field(s): {', '.join(unknown)}")

    if "shot" not in entry:
        raise ValueError("missing 'shot' coordinate")
    shot = _coordinate(entry["shot"], "shot")
    goalkeeper_raw = _alias(entry, "goalkeeper", "gk")
    goalkeeper = (
        None if goalkeeper_raw is None else _coordinate(goalkeeper_raw, "goalkeeper")
    )
    defenders = _coordinate_list(_alias(entry, "defenders", "defender"), "defenders")
    teammates = _coordinate_list(_alias(entry, "teammates", "teammate"), "teammates")

    direction_spec = _entry_direction(entry, defaults.attacking_direction)
    direction, source = resolve_attacking_direction(direction_spec, shot, goalkeeper)

    row = build_feature_row(
        shot=shot,
        goalkeeper=goalkeeper,
        defenders=defenders,
        teammates=teammates,
        body_part=_choice(
            entry.get("shot_body_part"), BODY_PARTS, "shot_body_part", defaults.body_part
        ),
        play_pattern=_choice(
            entry.get("play_pattern"),
            PLAY_PATTERNS,
            "play_pattern",
            defaults.play_pattern,
        ),
        technique=_choice(
            entry.get("shot_technique"), TECHNIQUES, "shot_technique", defaults.technique
        ),
        first_time=_boolean(entry.get("shot_first_time"), "shot_first_time", defaults.first_time),
        under_pressure=_boolean(
            entry.get("under_pressure"), "under_pressure", defaults.under_pressure
        ),
        direction=direction,
    )

    shot_time = _alias(entry, "time", "shot_id")
    if shot_time is not None:
        row["time"] = str(shot_time)
    return row, direction, source


def build_entry_row(
    entry: Any,
    defaults: ScoringDefaults,
) -> tuple[dict[str, Any], str, str]:
    """Build one row from a batch entry.  Returns ``(row, direction, source)``.

    An entry is either a coordinate entry (``shot`` + optional players) or a
    raw shot record (``location``/``shot_freeze_frame`` or precomputed
    features, like the rows in raw shot records).
    """
    if not isinstance(entry, dict):
        raise ValueError(f"shot entry must be a JSON object, got {type(entry).__name__}")

    shot_field = entry.get("shot")
    has_coordinates = isinstance(shot_field, (list, tuple))
    has_geometry = (
        entry.get("location") is not None or entry.get("shot_freeze_frame") is not None
    )
    if has_coordinates and has_geometry:
        raise ValueError(
            "ambiguous shot entry: use 'shot' (coordinate format) or "
            "'location'/'shot_freeze_frame' (shot record), not both"
        )
    if has_coordinates:
        return _build_coordinate_row(entry, defaults)

    if not has_geometry and not all(name in entry for name in FRAME_FEATURES):
        raise ValueError(
            "shot entry needs 'shot' [x, y], or 'location' + 'shot_freeze_frame', "
            "or all precomputed freeze-frame features"
        )
    return _build_record_row(entry, defaults)


def build_rows(
    entries: Sequence[Any], defaults: ScoringDefaults
) -> list[dict[str, Any]]:
    """Build the model row for every shot.json entry the model can use.

    An entry the model cannot use — typically blank coordinates in a fresh skeleton — is
    reported on stderr and skipped, so a partially filled shot.json still scores.  Each
    returned item holds ``entry`` (the original JSON object) and ``row`` (the feature row).
    """
    built: list[dict[str, Any]] = []
    for index, entry in enumerate(entries, start=1):
        shot_time = entry.get("time", entry.get("shot_id")) if isinstance(entry, dict) else None
        label = f"shot {index}" + (f" [{shot_time}]" if shot_time is not None else "")
        try:
            row, _direction, _source = build_entry_row(entry, defaults)
        except ValueError as exc:
            print(f"warning: skipping {label}: {exc}", file=sys.stderr)
            continue
        built.append({"entry": entry, "row": row})
    return built


def entry_time(entry: Any) -> str | None:
    """Return the shot's ``time`` (or ``shot_id``) as text, if present."""
    if not isinstance(entry, dict):
        return None
    value = entry.get("time", entry.get("shot_id"))
    return None if value is None else str(value)


def entry_team(entry: Any) -> str | None:
    """Return the shot's ``team`` as text, if present."""
    if not isinstance(entry, dict):
        return None
    value = entry.get("team")
    return None if value is None else str(value)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def resolve(path: str) -> Path:
    return workspace.resolve(path)


def find_events_file(events_dir: Path) -> Path:
    """The single event CSV in ``events_dir``."""
    files = sorted(p for p in events_dir.iterdir() if p.is_file() and p.suffix.lower() == ".csv")
    if len(files) == 1:
        return files[0]
    if not files:
        raise SystemExit(f"no event CSV found in {events_dir}")
    listed = ", ".join(p.name for p in files)
    raise SystemExit(f"expected exactly one event CSV in {events_dir}, found {len(files)}: {listed}")


def clock_pair(value: str) -> tuple[int, int] | None:
    """Parse a match clock written as ``MM.SS``, ``MM:SS``, or bare ``MM`` into (minutes, seconds).

    The feed drops trailing zeros from the seconds field, so ``25.2`` is 25:20 while
    ``25.02`` is 25:02: a one-digit seconds field is tens of seconds.
    """
    value = (value or "").strip()
    separator = ":" if ":" in value else "."
    if separator in value:
        minutes, _, seconds = value.partition(separator)
    else:
        minutes, seconds = value, "0"
    if not minutes.isdigit() or not seconds.isdigit() or len(seconds) > 2:
        return None
    seconds_number = int(seconds.ljust(2, "0"))
    if seconds_number >= 60:
        return None
    return int(minutes), seconds_number


def team_name(value: str) -> str:
    value = (value or "").strip().lower()
    return TEAM_NAMES.get(value, value)


def xg_column(fieldnames) -> str:
    """Header of the xG column: the existing ``xg`` header (any case) if there is one, else ``xg``.

    The caller appends the returned name to ``fieldnames`` when it is not already a column, so the
    xG lands in a new column and the ``score`` outcome column is left as written.
    """
    for name in fieldnames or ():
        if (name or "").strip().lower() == XG_COLUMN:
            return name
    return XG_COLUMN


def shot_key(entry: dict) -> tuple[tuple[int, int] | None, str]:
    """Match key shared by shot.json entries and event CSV rows: (clock, team)."""
    return (
        clock_pair(entry_time(entry) or ""),
        team_name(entry_team(entry) or ""),
    )


def label(key: tuple[tuple[int, int] | None, str]) -> str:
    (minutes, seconds), team = key
    clock = f"{minutes}:{seconds:02d}" if minutes is not None else "?"
    return f"{clock} {team}"


def score_shots(
    shots_path: Path,
    defaults: ScoringDefaults = ScoringDefaults(),
    preprocessor: Path = DEFAULT_PREPROCESSOR,
    model_path: Path | None = None,
) -> tuple[dict[tuple, float], list[tuple]]:
    """Score every shot in ``shot.json``.

    Returns ``((clock, team) -> xG, unscored keys)``; an unscored entry is one the model could
    not use, typically because its coordinates have not been filled in yet.  Features and
    attacking-direction handling follow ``src/xg-inference/docs/input_format.md``; entries that
    cannot be built are reported on stderr and skipped.
    """
    try:
        entries = load_batch(shots_path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot score {shots_path}: {exc}") from None

    built = build_rows(entries, defaults)
    if not built:
        raise SystemExit(f"cannot score {shots_path}: no valid shots to process")

    if not preprocessor.exists():
        raise SystemExit(f"preprocessor not found: {preprocessor}")
    try:
        model = XGModel.load(preprocessor, model_path)
    except Exception as exc:  # noqa: BLE001 - surfaced to the CLI user
        raise SystemExit(f"cannot load the xG model: {exc}") from None
    probabilities, _warnings = model.predict_batch_with_warnings(
        [item["row"] for item in built]
    )

    scores = {
        shot_key(item["entry"]): float(probability)
        for item, probability in zip(built, probabilities)
    }
    unscored = [
        shot_key(entry)
        for entry in entries
        if isinstance(entry, dict) and shot_key(entry) not in scores
    ]
    return scores, unscored


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", default=None,
        help="match workspace containing input/ and output/ "
        "(default: FOOTBALL_ROOT or the root key of <repo>/templates/config.json)",
    )
    parser.add_argument(
        "--shots",
        default="input/shots/shot.json",
        help="shot.json with the shot coordinates and features (default: <root>/input/shots/shot.json)",
    )
    parser.add_argument("--events", help="event CSV (default: the only CSV in <root>/input/events)")
    parser.add_argument("--output", "-o", help="output CSV (default: <root>/output/<events_stem>-with-xg.csv)")
    args = parser.parse_args()
    workspace.configure(args.root)

    shots_path = resolve(args.shots)
    if not shots_path.exists():
        raise SystemExit(f"shot file not found: {shots_path}")
    events_path = resolve(args.events) if args.events else find_events_file(resolve("input/events"))

    scores, unscored = score_shots(shots_path)

    with open(events_path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = reader.fieldnames
        rows = list(reader)
    if not fieldnames:
        raise SystemExit(f"{events_path} has no header row")

    column = xg_column(fieldnames)
    if column not in fieldnames:
        fieldnames = list(fieldnames) + [column]
    used: set[tuple] = set()
    replaced, penalties, unchanged = 0, 0, []
    for row in rows:
        event = (row.get("event") or "").strip().lower()
        if event == "penalty":
            row[column] = PENALTY_XG
            penalties += 1
            continue
        if event != "shot":
            continue
        key = (clock_pair(row.get("time", "")), team_name(row.get("team", "")))
        if key in scores:
            row[column] = f"{scores[key]:.6f}"
            used.add(key)
            replaced += 1
        else:
            unchanged.append((row.get("time", "").strip(), team_name(row.get("team", ""))))

    output_path = (
        resolve(args.output)
        if args.output
        else workspace.path("output", f"{events_path.stem}-with-xg.csv")
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    unused = [key for key in scores if key not in used]
    print(f"scored {len(scores)} shot(s) from {shots_path}")
    print(
        f"wrote xG for {replaced} shot row(s) into column '{column}'; "
        f"set {penalties} penalty xG(s) to {PENALTY_XG}"
    )
    if unscored:
        print("shot.json entries the model could not score (coordinates missing?):")
        for key in unscored:
            print(f"  {label(key)}")
    if unchanged:
        print("event shot rows without an xG value, xG left as written:")
        for time, team in unchanged:
            print(f"  {time} {team}")
    if unused:
        print("scored shots not matched to a shot event row:")
        for key in unused:
            print(f"  {label(key)}")
    print(f"written: {output_path}")


if __name__ == "__main__":
    main()
