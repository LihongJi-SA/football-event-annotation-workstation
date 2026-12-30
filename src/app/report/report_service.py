from __future__ import annotations

import csv
import importlib.util
import json
import math
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.annotation.event_model import EventRecord
from app.annotation.schema import EventSchema, load_event_schema
from app.core.paths import APP_ROOT
from app.database.repositories import list_events
from app.detection.project_assets import (
    ProjectAssetError,
    find_project_database,
    is_structured_project_root,
    project_events_csv_path,
    sanitize_project_filename,
)
from app.export.shot_json import (
    ShotJsonError,
    build_shot_json_document,
    parse_shot_json_file,
    parse_shot_json_text,
)
from app.project_config import save_project_config, team_names_from_config
from app.video.time_mapping import format_clock, format_legacy_clock, parse_clock

REPORT_STACK_DIR = APP_ROOT / "src" / "report"
REPORT_GENERATE_SCRIPT = REPORT_STACK_DIR / "scripts" / "generate_passing_network.py"
REPORT_XG_MODEL_DIR = REPORT_STACK_DIR / "xg_inference" / "model"
REPORT_XG_MODEL_FILES = ("xG_preprocessor.json", "xG_xgb.json")
REPORT_CONFIG_CANDIDATES = (
    ("data", "config.json"),
    ("config.json",),
    ("input", "config.json"),
)
REPORT_REQUIRED_MODULES = (
    ("numpy", "numpy"),
    ("matplotlib", "matplotlib"),
    ("mplsoccer", "mplsoccer"),
    ("networkx", "networkx"),
    ("xgboost", "xgboost"),
    ("sklearn", "scikit-learn"),
)
REPORT_TEX_NAME = "report.tex"
REPORT_PDF_NAME = "report.pdf"
REPORT_ZIP_NAME = "report_overleaf.zip"
REPORT_OUTPUT_DIRNAME = "output"
REPORT_SUBDIR = "report"
DEFAULT_REPORT_PROJECT_ROOT = Path(r"E:\cc_data\C组")
NOMINAL_MATCH_END = 100.0
_CSV_SHOT_CATEGORICAL_FIELDS = ("shot_body_part", "play_pattern", "shot_technique")

STATUS_OK = "ok"
STATUS_MISSING = "missing"
STATUS_INVALID = "invalid"


class ReportInputError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ReportPreparation:
    config_updated: bool
    shots_generated: bool
    shot_count: int
    messages: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RequirementItem:
    key: str
    label: str
    status: str
    path: str
    detail: str = ""
    required: bool = True

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK


@dataclass(frozen=True, slots=True)
class ReportCommand:
    name: str
    command: tuple[str, ...]
    cwd: str | None = None


@dataclass(frozen=True, slots=True)
class ReportPlan:
    project_root: Path | None
    events_csv: Path | None
    shots_path: Path
    config_path: Path | None
    report_dir: Path
    tex_path: Path
    pdf_path: Path
    zip_path: Path
    items: tuple[RequirementItem, ...]
    xelatex_path: str | None
    focus_teams: tuple[str, ...] = ("1", "2")
    team_names: tuple[tuple[str, str], ...] = ()

    @property
    def blocking_items(self) -> tuple[RequirementItem, ...]:
        return tuple(item for item in self.items if item.required and item.status != STATUS_OK)

    @property
    def ready(self) -> bool:
        return (
            self.project_root is not None
            and self.events_csv is not None
            and not self.blocking_items
        )

    @property
    def team_report_dir(self) -> Path:
        return self.report_dir

    @property
    def report_output_dir(self) -> Path:
        return self.report_dir.parent


@lru_cache(maxsize=1)
def _report_schema() -> EventSchema:
    return load_event_schema()


def _item(
    key: str,
    label: str,
    status: str,
    path: str | Path,
    detail: str = "",
    *,
    required: bool = True,
) -> RequirementItem:
    return RequirementItem(
        key=key,
        label=label,
        status=status,
        path=str(path),
        detail=detail,
        required=required,
    )


def _focus_teams(config: dict) -> tuple[list[str], list[str]]:
    report = config.get("report")
    if not isinstance(report, dict):
        return ["1", "2"], []
    value = report.get("focus_team")
    if value is None or value == "" or value == []:
        return ["1", "2"], []
    if isinstance(value, bool):
        return ["1", "2"], ["report.focus_team must use team ids 1/2"]
    if isinstance(value, (int, float)):
        ids = [str(int(value))]
    elif isinstance(value, str):
        ids = [value]
    elif isinstance(value, list):
        ids = [str(entry) for entry in value]
    else:
        return ["1", "2"], ["report.focus_team must use team ids 1/2"]
    cleaned = [entry.strip() for entry in ids if entry.strip()]
    if not cleaned or any(entry not in ("1", "2") for entry in cleaned):
        return ["1", "2"], ["report.focus_team must use team ids 1/2"]
    seen: list[str] = []
    for entry in cleaned:
        if entry not in seen:
            seen.append(entry)
    return seen, []


def _lineup_role_text(role: Any) -> str:
    if isinstance(role, dict):
        role = role.get("role")
    if isinstance(role, str):
        return role.strip()
    return ""


def _target_period_is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    if isinstance(value, (list, dict)):
        return len(value) == 0
    return False


def _config_target_period_is_empty(config: dict) -> bool:
    network = config.get("passing_network")
    if network is None:
        return True
    if not isinstance(network, dict):
        return False
    return _target_period_is_empty(network.get("target_period"))


def _focus_selection(focus_teams: Sequence[str] | None) -> tuple[list[str], list[str]] | None:
    if focus_teams is None:
        return None
    cleaned = [str(entry).strip() for entry in focus_teams if str(entry).strip()]
    if not cleaned or any(entry not in ("1", "2") for entry in cleaned):
        return ["1", "2"], ["Report team selection must use team ids 1/2"]
    seen: list[str] = []
    for entry in cleaned:
        if entry not in seen:
            seen.append(entry)
    return seen, []


def _config_problems(config: dict, focus_teams: Sequence[str] | None = None) -> list[str]:
    problems: list[str] = []
    network = config.get("passing_network")
    if network is not None and not isinstance(network, dict):
        problems.append("passing_network must be a JSON object")
    override = _focus_selection(focus_teams)
    if override is None:
        teams, focus_problems = _focus_teams(config)
    else:
        teams, focus_problems = override
    problems.extend(focus_problems)
    formation = config.get("formation")
    formation = formation if isinstance(formation, dict) else {}
    for team in teams:
        lineup = formation.get(team)
        valid = isinstance(lineup, dict) and any(
            not str(player).startswith("_") and bool(_lineup_role_text(role))
            for player, role in lineup.items()
        )
        if not valid:
            problems.append(f"formation lineup for team {team} is empty")
    return problems


def _find_config(root: Path, structured: bool) -> tuple[Path | None, Path]:
    for parts in REPORT_CONFIG_CANDIDATES:
        candidate = root.joinpath(*parts)
        if candidate.is_file():
            return candidate, candidate
    if structured or (root / "data").is_dir():
        return None, root / "data" / "config.json"
    return None, root / "config.json"


def _find_events_csv(root: Path, structured: bool) -> tuple[Path | None, Path, str]:
    canonical = project_events_csv_path(root, root.name)
    events_dir = root / "input" / "events"
    candidates: list[Path] = []
    if structured or events_dir.is_dir():
        if events_dir.is_dir():
            candidates = sorted(
                (
                    path
                    for path in events_dir.iterdir()
                    if path.is_file() and path.suffix.lower() == ".csv"
                ),
                key=lambda path: (path.stat().st_mtime_ns, path.name),
                reverse=True,
            )
    if not candidates and not structured:
        candidates = sorted(
            (path for path in root.iterdir() if path.is_file() and path.suffix.lower() == ".csv"),
            key=lambda path: (path.stat().st_mtime_ns, path.name),
            reverse=True,
        )
    if not candidates:
        expected = events_dir / "*.csv" if structured or events_dir.is_dir() else canonical
        return None, expected, "Expected a recorded events CSV"
    chosen = canonical if canonical in candidates else candidates[0]
    detail = ""
    if len(candidates) > 1:
        detail = f"{len(candidates)} CSV files found; using {chosen.name}"
    return chosen, chosen, detail


def read_events_csv(events_csv: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    try:
        with Path(events_csv).open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ReportInputError("Event CSV has no header row")
            for raw in reader:
                row = {
                    str(key).strip(): value.strip() if isinstance(value, str) else ""
                    for key, value in raw.items()
                    if key is not None
                }
                if any(row.values()):
                    rows.append(row)
    except (OSError, UnicodeDecodeError, csv.Error) as exc:
        raise ReportInputError(f"Cannot read Event CSV: {exc}") from exc
    return rows


def _normalized_event_type(row: dict[str, str]) -> str:
    value = (row.get("event") or "").strip().lower()
    if value == "sub":
        return "substitution"
    return value


def _row_team(row: dict[str, str]) -> int | None:
    raw = (row.get("team") or "").strip()
    if raw not in ("1", "2"):
        return None
    return int(raw)


def _row_clock(row: dict[str, str]) -> tuple[int, str] | None:
    raw = (row.get("time") or "").strip()
    if not raw:
        return None
    try:
        time_ms = parse_clock(raw)
    except ValueError:
        return None
    if time_ms < 0:
        return None
    return time_ms, format_clock(time_ms)


def _period_value_from_ms(time_ms: int) -> float:
    return float(format_legacy_clock(time_ms))


def _substitution_periods_from_rows(
    rows: Sequence[dict[str, str]],
) -> dict[str, tuple[float, ...]]:
    values: dict[str, list[float]] = {"1": [], "2": []}
    for row in rows:
        if _normalized_event_type(row) != "substitution":
            continue
        team = _row_team(row)
        clock = _row_clock(row)
        if team is None or clock is None:
            continue
        values[str(team)].append(_period_value_from_ms(clock[0]))
    return {team: tuple(sorted(set(items))) for team, items in values.items()}


def _substitution_periods_from_events(
    events: Sequence[EventRecord],
) -> dict[str, tuple[float, ...]]:
    values: dict[str, list[float]] = {"1": [], "2": []}
    for event in events:
        event_type = str(event.event_type or "").strip().lower()
        if event_type not in ("substitution", "sub"):
            continue
        if event.team not in (1, 2):
            continue
        if event.match_time_ms is None or event.match_time_ms < 0:
            continue
        values[str(event.team)].append(_period_value_from_ms(event.match_time_ms))
    return {team: tuple(sorted(set(items))) for team, items in values.items()}


def _max_event_period(rows: Sequence[dict[str, str]]) -> float:
    maximum = 0.0
    for row in rows:
        clock = _row_clock(row)
        if clock is None:
            continue
        value = _period_value_from_ms(clock[0])
        if value > maximum:
            maximum = value
    return maximum


def _match_period_end(
    rows: Sequence[dict[str, str]],
    substitution_periods: dict[str, Sequence[float]],
) -> float:
    maximum = _max_event_period(rows)
    end = NOMINAL_MATCH_END if maximum <= NOMINAL_MATCH_END else float(math.ceil(maximum))
    max_node = max(
        (float(value) for values in substitution_periods.values() for value in values),
        default=0.0,
    )
    if max_node >= end:
        end = float(math.ceil(max_node) + 1.0)
    return end


def derive_target_period(
    substitution_periods: dict[str, Sequence[float]],
    match_end: float,
) -> list[dict[str, dict[str, float]]]:
    end = float(match_end)
    entries: list[dict[str, dict[str, float]]] = []
    for team in ("1", "2"):
        raw_nodes = substitution_periods.get(team, ())
        nodes = sorted({float(node) for node in raw_nodes if 0.0 < float(node) < end})
        starts = [0.0, *nodes]
        stops = [*nodes, end]
        for start, stop in zip(starts, stops, strict=True):
            if stop > start:
                entries.append({f"team{team}": {"start": start, "end": stop}})
    return entries


def _target_period_derivation_note(rows: Sequence[dict[str, str]]) -> str:
    count = sum(1 for row in rows if _normalized_event_type(row) == "substitution")
    if count:
        return (
            f"passing_network.target_period will be derived from {count} substitution "
            "event(s) (project DB fallback)"
        )
    return (
        "passing_network.target_period will be derived from substitution events "
        "(full-match window if none exist)"
    )


def _load_database_events(root: Path) -> list[EventRecord]:
    try:
        database_path = find_project_database(root)
    except ProjectAssetError:
        return []
    if database_path is None or not database_path.is_file():
        return []
    try:
        uri = f"{database_path.resolve().as_uri()}?mode=ro"
        connection = sqlite3.connect(uri, uri=True, timeout=5.0)
    except sqlite3.Error:
        return []
    connection.row_factory = sqlite3.Row
    try:
        row = connection.execute("SELECT id FROM projects ORDER BY id ASC LIMIT 1").fetchone()
        if row is None:
            return []
        return list_events(connection, int(row["id"]))
    except sqlite3.Error:
        return []
    finally:
        connection.close()


def _database_shot_entries(
    events: Sequence[EventRecord],
    schema: EventSchema,
) -> dict[tuple[str, int], dict[str, Any]]:
    entries: dict[tuple[str, int], dict[str, Any]] = {}
    for event in events:
        if str(event.event_type or "").strip().lower() != "shot":
            continue
        if event.team not in (1, 2):
            continue
        if event.match_time_ms is None or event.match_time_ms < 0:
            continue
        try:
            document = build_shot_json_document([event], schema)
        except ShotJsonError:
            continue
        shots = document.get("shots")
        if not isinstance(shots, list) or len(shots) != 1:
            continue
        entries[(format_clock(event.match_time_ms), int(event.team))] = shots[0]
    return entries


def _csv_number(value: str, label: str) -> int | float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ReportInputError(f"{label} must be a number, got {value!r}") from exc
    if not math.isfinite(number):
        raise ReportInputError(f"{label} must be finite, got {value!r}")
    if number.is_integer():
        return int(number)
    return number


def _csv_shot_pair(row: dict[str, str]) -> list[int | float]:
    raw_x = (row.get("from_x") or "").strip()
    raw_y = (row.get("from_y") or "").strip()
    if not raw_x or not raw_y:
        return []
    return [
        _csv_number(raw_x, "Shot from_x"),
        _csv_number(raw_y, "Shot from_y"),
    ]


def _csv_score(row: dict[str, str]) -> int | None:
    raw = (row.get("score") or "").strip()
    if not raw:
        return None
    value = _csv_number(raw, "Shot score")
    if value not in (0, 1):
        raise ReportInputError(f"Shot score must be 0 or 1, got {raw!r}")
    return int(value)


def _schema_choice_default(schema: EventSchema, name: str) -> str:
    field = schema.fields_by_name.get(name)
    default = getattr(field, "default", None)
    return default if isinstance(default, str) else ""


def _csv_shot_entry(
    row: dict[str, str],
    clock_text: str,
    team: int,
    schema: EventSchema,
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "time": clock_text,
        "team": f"team{team}",
        "score": _csv_score(row),
        "shot": _csv_shot_pair(row),
        "goalkeeper": [],
        "defenders": [],
    }
    for name in _CSV_SHOT_CATEGORICAL_FIELDS:
        entry[name] = _schema_choice_default(schema, name)
    entry["shot_first_time"] = None
    entry["under_pressure"] = None
    return entry


def _csv_shot_records(
    rows: Sequence[dict[str, str]],
    schema: EventSchema,
) -> tuple[int, list[tuple[int, int, int, dict[str, Any]]]]:
    row_count = 0
    records: list[tuple[int, int, int, dict[str, Any]]] = []
    for index, row in enumerate(rows):
        if _normalized_event_type(row) != "shot":
            continue
        row_count += 1
        clock = _row_clock(row)
        if clock is None:
            raise ReportInputError(f"Shot event row {index + 1} has an invalid or missing time")
        team = _row_team(row)
        if team is None:
            raise ReportInputError(f"Shot event row {index + 1} has an invalid or missing team")
        entry = _csv_shot_entry(row, clock[1], team, schema)
        records.append((clock[0], team, index, entry))
    return row_count, records


def _validate_shot_document(document: dict[str, Any], schema: EventSchema) -> None:
    try:
        payload = json.dumps(document, ensure_ascii=False, allow_nan=False)
        parsed = parse_shot_json_text(payload, schema)
    except TypeError as exc:
        raise ReportInputError(f"Cannot serialize shot.json: {exc}") from exc
    except ValueError as exc:
        raise ReportInputError(str(exc)) from exc
    if not parsed.entries:
        raise ReportInputError("Shot events produced no shot.json entries")
    if not any(entry.shot_coordinates is not None for entry in parsed.entries):
        raise ReportInputError("Shot events have no usable pitch coordinates for shot.json")


def _build_csv_shot_document(
    rows: Sequence[dict[str, str]],
    schema: EventSchema,
    database_entries: dict[tuple[str, int], dict[str, Any]] | None = None,
) -> tuple[int, dict[str, Any]]:
    row_count, records = _csv_shot_records(rows, schema)
    if not records:
        raise ReportInputError("No shot events found in Event CSV")
    database_entries = database_entries or {}
    ordered = sorted(records, key=lambda item: (item[0], item[1], item[2]))
    entries = [
        database_entries.get((format_clock(time_ms), team), entry)
        for time_ms, team, _index, entry in ordered
    ]
    document = {"shots": entries}
    _validate_shot_document(document, schema)
    return row_count, document


def _inspect_shot_file(path: Path, schema: EventSchema) -> tuple[int | None, str]:
    if not path.is_file():
        return None, "Expected input/shots/shot.json"
    try:
        parsed = parse_shot_json_file(path, schema)
    except ShotJsonError as exc:
        return None, str(exc)
    if not parsed.entries:
        return None, "shot.json contains no shots"
    if not any(entry.shot_coordinates is not None for entry in parsed.entries):
        return None, "shot.json has no shot coordinates"
    return len(parsed.entries), ""


def _write_shot_document(path: Path, document: dict[str, Any]) -> None:
    try:
        text = json.dumps(document, ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ReportInputError(f"Cannot serialize shot.json: {exc}") from exc
    payload = (text + "\n").replace("\n", "\r\n").encode("utf-8")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle, temp_name = tempfile.mkstemp(dir=str(path.parent), prefix=path.name, suffix=".tmp")
    except OSError as exc:
        raise ReportInputError(f"Cannot write {path}: {exc}") from exc
    temp_path = Path(temp_name)
    try:
        with os.fdopen(handle, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    except OSError as exc:
        raise ReportInputError(f"Cannot write {path}: {exc}") from exc
    finally:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass


def prepare_report_inputs(plan: ReportPlan) -> ReportPreparation:
    root = plan.project_root
    if root is None or plan.config_path is None or plan.events_csv is None:
        raise ReportInputError("Report inputs are missing; resolve the required items first")
    if not plan.config_path.is_file():
        raise ReportInputError(f"Config file not found: {plan.config_path}")
    if not plan.events_csv.is_file():
        raise ReportInputError(f"Event CSV not found: {plan.events_csv}")
    try:
        raw_config = json.loads(plan.config_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError) as exc:
        raise ReportInputError(f"Cannot read config {plan.config_path}: {exc}") from exc
    if not isinstance(raw_config, dict):
        raise ReportInputError(f"Config must be a JSON object: {plan.config_path}")
    config: dict[str, Any] = raw_config
    rows = read_events_csv(plan.events_csv)
    messages: list[str] = []
    config_updated = False
    database_events: list[EventRecord] | None = None

    def database_event_list() -> list[EventRecord]:
        nonlocal database_events
        if database_events is None:
            database_events = _load_database_events(root)
        return database_events

    network = config.get("passing_network")
    if network is not None and not isinstance(network, dict):
        raise ReportInputError("Config passing_network must be a JSON object")
    network_dict: dict[str, Any] = network if isinstance(network, dict) else {}
    if _target_period_is_empty(network_dict.get("target_period")):
        substitution_periods = _substitution_periods_from_rows(rows)
        source = "substitution events"
        if not any(substitution_periods.values()):
            database_periods = _substitution_periods_from_events(database_event_list())
            if any(database_periods.values()):
                substitution_periods = database_periods
                source = "substitution events (project database)"
        match_end = _match_period_end(rows, substitution_periods)
        derived = derive_target_period(substitution_periods, match_end)
        network_dict["target_period"] = derived
        config["passing_network"] = network_dict
        try:
            save_project_config(plan.config_path, config)
        except OSError as exc:
            raise ReportInputError(f"Cannot update config {plan.config_path}: {exc}") from exc
        config_updated = True
        team1_nodes = len(
            [node for node in substitution_periods.get("1", ()) if 0.0 < node < match_end]
        )
        team2_nodes = len(
            [node for node in substitution_periods.get("2", ()) if 0.0 < node < match_end]
        )
        messages.append(
            f"Derived passing_network.target_period from {source}: "
            f"team1 {team1_nodes} node(s), team2 {team2_nodes} node(s), "
            f"match end {match_end:.2f}"
        )

    schema = _report_schema()
    existing_count, existing_error = _inspect_shot_file(plan.shots_path, schema)
    shots_generated = False
    if existing_count is not None:
        shot_count = existing_count
    else:
        database_entries = _database_shot_entries(database_event_list(), schema)
        try:
            _, document = _build_csv_shot_document(rows, schema, database_entries)
        except ReportInputError as exc:
            raise ReportInputError(f"Cannot generate shot.json: {exc}") from exc
        existed = plan.shots_path.is_file()
        _write_shot_document(plan.shots_path, document)
        shots_generated = True
        shot_count = len(document["shots"])
        message = f"Generated {plan.shots_path} from {shot_count} shot event(s)"
        if existed:
            message += f" (replaced invalid file: {existing_error})"
        messages.append(message)
    return ReportPreparation(
        config_updated=config_updated,
        shots_generated=shots_generated,
        shot_count=shot_count,
        messages=tuple(messages),
    )


def _module_available(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def scan_report_plan(
    project_root: str | Path | None,
    xelatex_path: str | None = None,
    focus_teams: Sequence[str] | None = None,
) -> ReportPlan:
    root = Path(project_root).resolve() if project_root is not None else None
    selected_focus = _focus_selection(focus_teams)
    base_report_dir = (root or Path()) / REPORT_OUTPUT_DIRNAME / REPORT_SUBDIR
    shots_path = (root or Path()) / "input" / "shots" / "shot.json"
    if root is None or not root.is_dir():
        detail = "Open a project folder first" if root is None else "Folder does not exist"
        items = (_item("project", "Project folder", STATUS_MISSING, root or "", detail),)
        focus_values = tuple(selected_focus[0]) if selected_focus is not None else ("1", "2")
        _round_text, home, away = _resolve_team_names("", team_names_from_config({}))
        report_dir = report_target_dir(base_report_dir, focus_values, home, away)
        return ReportPlan(
            project_root=None,
            events_csv=None,
            shots_path=shots_path,
            config_path=None,
            report_dir=report_dir,
            tex_path=report_dir / REPORT_TEX_NAME,
            pdf_path=report_dir / REPORT_PDF_NAME,
            zip_path=report_dir / REPORT_ZIP_NAME,
            items=items,
            xelatex_path=None,
            focus_teams=focus_values,
        )

    structured = is_structured_project_root(root)
    items: list[RequirementItem] = []
    items.append(_item("project", "Project folder", STATUS_OK, root, required=False))

    config_path, expected_config = _find_config(root, structured)
    config_data: dict[str, Any] | None = None
    config_problems: list[str] = []
    if config_path is None:
        config_item = _item(
            "config",
            "Config file",
            STATUS_MISSING,
            expected_config,
            "Expected data/config.json, config.json, or input/config.json",
        )
    else:
        try:
            parsed = json.loads(config_path.read_text(encoding="utf-8-sig"))
            if not isinstance(parsed, dict):
                config_problems.append("Config must be a JSON object")
            else:
                config_data = parsed
        except (OSError, ValueError) as exc:
            config_problems.append(str(exc))
        if config_data is not None:
            config_problems.extend(_config_problems(config_data, focus_teams))
        config_item = _item(
            "config",
            "Config file",
            STATUS_INVALID if config_problems else STATUS_OK,
            config_path,
            "; ".join(config_problems),
        )

    events_csv, expected_events, events_detail = _find_events_csv(root, structured)
    csv_rows: list[dict[str, str]] = []
    if events_csv is None:
        events_item = _item(
            "events_csv",
            "Event CSV",
            STATUS_MISSING,
            expected_events,
            events_detail,
        )
    elif events_csv.stat().st_size == 0:
        events_item = _item(
            "events_csv",
            "Event CSV",
            STATUS_INVALID,
            events_csv,
            "Event CSV is empty",
        )
        events_csv = None
    else:
        try:
            csv_rows = read_events_csv(events_csv)
        except ReportInputError as exc:
            events_item = _item(
                "events_csv",
                "Event CSV",
                STATUS_INVALID,
                events_csv,
                str(exc),
            )
            events_csv = None
        else:
            events_item = _item(
                "events_csv",
                "Event CSV",
                STATUS_OK,
                events_csv,
                events_detail,
            )

    if (
        config_path is not None
        and config_data is not None
        and not config_problems
        and _config_target_period_is_empty(config_data)
    ):
        config_item = _item(
            "config",
            "Config file",
            STATUS_OK,
            config_path,
            _target_period_derivation_note(csv_rows),
        )
    items.append(config_item)
    items.append(events_item)

    schema = _report_schema()
    shot_row_count = (
        sum(1 for row in csv_rows if _normalized_event_type(row) == "shot")
        if events_csv is not None
        else 0
    )
    preview_document: dict[str, Any] | None = None
    preview_error = ""
    if events_csv is not None and shot_row_count:
        try:
            _, preview_document = _build_csv_shot_document(csv_rows, schema)
        except ReportInputError as exc:
            preview_error = str(exc)
    existing_count, existing_error = _inspect_shot_file(shots_path, schema)
    if existing_count is not None:
        shot_status = STATUS_OK
        shot_detail = ""
    elif shot_row_count and preview_error:
        shot_status = STATUS_INVALID
        shot_detail = f"Cannot generate shot.json from shot events: {preview_error}"
    elif preview_document is not None:
        shot_status = STATUS_OK
        shot_detail = f"Will generate from {shot_row_count} shot event(s)"
        if shots_path.is_file() and existing_error:
            shot_detail += f"; existing file will be replaced ({existing_error})"
    elif shots_path.is_file():
        shot_status = STATUS_INVALID
        shot_detail = existing_error
    else:
        shot_status = STATUS_MISSING
        if events_csv is None:
            shot_detail = "Expected input/shots/shot.json (no Event CSV to generate from)"
        else:
            shot_detail = "No shot events found in Event CSV to generate input/shots/shot.json"
    items.append(
        _item(
            "shot_json",
            "Shot file",
            shot_status,
            shots_path,
            shot_detail,
        )
    )

    generator_ok = REPORT_GENERATE_SCRIPT.is_file()
    items.append(
        _item(
            "generator",
            "Report generator script",
            STATUS_OK if generator_ok else STATUS_MISSING,
            REPORT_GENERATE_SCRIPT,
            "Bundled with the application",
        )
    )
    for filename in REPORT_XG_MODEL_FILES:
        path = REPORT_XG_MODEL_DIR / filename
        items.append(
            _item(
                f"xg_model:{filename}",
                f"xG model ({filename})",
                STATUS_OK if path.is_file() else STATUS_MISSING,
                path,
                "Bundled with the application",
            )
        )
    for module, package in REPORT_REQUIRED_MODULES:
        available = _module_available(module)
        items.append(
            _item(
                f"module:{package}",
                f"Python package: {package}",
                STATUS_OK if available else STATUS_MISSING,
                package,
                "" if available else "Run uv sync to install report dependencies",
            )
        )

    resolved_xelatex = xelatex_path if xelatex_path is not None else shutil.which("xelatex")
    resolved_xelatex = resolved_xelatex or None
    items.append(
        _item(
            "xelatex",
            "XeLaTeX (PDF compiler)",
            STATUS_OK if resolved_xelatex else STATUS_MISSING,
            resolved_xelatex or "xelatex",
            "" if resolved_xelatex else "PDF is skipped when XeLaTeX is unavailable",
            required=False,
        )
    )

    if selected_focus is not None:
        focus_values = tuple(selected_focus[0])
    elif config_data is not None:
        focus_values = tuple(_focus_teams(config_data)[0])
    else:
        focus_values = ("1", "2")

    team_labels = team_names_from_config(config_data or {})
    _round_text, home, away = _resolve_team_names(root.name, team_labels)
    report_dir = report_target_dir(base_report_dir, focus_values, home, away)
    return ReportPlan(
        project_root=root,
        events_csv=events_csv,
        shots_path=shots_path,
        config_path=config_path,
        report_dir=report_dir,
        tex_path=report_dir / REPORT_TEX_NAME,
        pdf_path=report_dir / REPORT_PDF_NAME,
        zip_path=report_dir / REPORT_ZIP_NAME,
        items=tuple(items),
        xelatex_path=resolved_xelatex,
        focus_teams=focus_values,
        team_names=(("1", team_labels["1"]), ("2", team_labels["2"])),
    )


def blocking_summary(plan: ReportPlan) -> str:
    blocked = plan.blocking_items
    if not blocked:
        return ""
    lines = [f"Missing or invalid required items ({len(blocked)}):"]
    for item in blocked:
        prefix = "Missing" if item.status == STATUS_MISSING else "Invalid"
        entry = f"  • [{prefix}] {item.label}: {item.path}"
        if item.detail:
            entry += f" — {item.detail}"
        lines.append(entry)
    return "\n".join(lines)


def plan_summary(plan: ReportPlan) -> str:
    optional = tuple(item for item in plan.items if not item.required and item.status != STATUS_OK)
    lines: list[str] = []
    if plan.blocking_items:
        lines.append(blocking_summary(plan))
    else:
        lines.append("All required files and tools are present. Ready to generate the report.")
    for item in optional:
        lines.append(f"  • Optional: {item.label} not found — {item.detail}")
    return "\n".join(lines)


def _folder_match_parts(root_name: str) -> tuple[str, str, str]:
    parts = [part.strip() for part in re.split(r"[-－]", root_name) if part.strip()]
    match = re.search(r"第\s*\d+\s*轮", root_name)
    round_text = match.group(0) if match else ""
    home = ""
    away = ""
    if match is not None:
        if len(parts) >= 3 and parts[0].replace(" ", "") == round_text.replace(" ", ""):
            home, away = parts[1], parts[2]
    elif len(parts) >= 3:
        round_text, home, away = parts[0], parts[1], parts[2]
    elif parts:
        round_text = parts[0]
    return round_text, home, away


def _resolve_team_names(root_name: str, team_names: dict[str, str]) -> tuple[str, str, str]:
    round_text, folder_home, folder_away = _folder_match_parts(root_name)
    home = team_names.get("1") or ""
    away = team_names.get("2") or ""
    if (not home or home == "Team 1") and folder_home:
        home = folder_home
    if (not away or away == "Team 2") and folder_away:
        away = folder_away
    return round_text, home or "主队", away or "客队"


def _resolved_team_labels(plan: ReportPlan) -> tuple[str, str, str]:
    root_name = plan.project_root.name if plan.project_root is not None else ""
    return _resolve_team_names(root_name, dict(plan.team_names))


def plan_for_focus_teams(plan: ReportPlan, focus_teams: Sequence[str]) -> ReportPlan:
    values = tuple(str(team).strip() for team in focus_teams if str(team).strip())
    root = plan.project_root
    base_report_dir = (root or Path()) / REPORT_OUTPUT_DIRNAME / REPORT_SUBDIR
    root_name = root.name if root is not None else ""
    _round_text, home, away = _resolve_team_names(root_name, dict(plan.team_names))
    report_dir = report_target_dir(base_report_dir, values, home, away)
    return ReportPlan(
        project_root=plan.project_root,
        events_csv=plan.events_csv,
        shots_path=plan.shots_path,
        config_path=plan.config_path,
        report_dir=report_dir,
        tex_path=report_dir / REPORT_TEX_NAME,
        pdf_path=report_dir / REPORT_PDF_NAME,
        zip_path=report_dir / REPORT_ZIP_NAME,
        items=plan.items,
        xelatex_path=plan.xelatex_path,
        focus_teams=values,
        team_names=plan.team_names,
    )


def report_target_dir(
    base_report_dir: Path,
    focus_teams: Sequence[str],
    home: str,
    away: str,
) -> Path:
    if len(focus_teams) == 1:
        team_id = focus_teams[0]
        if team_id == "1":
            return base_report_dir / sanitize_project_filename(home)
        if team_id == "2":
            return base_report_dir / sanitize_project_filename(away)
    return base_report_dir / sanitize_project_filename(f"{home}-{away}")


def report_named_path(plan: ReportPlan, suffix: str) -> Path:
    return plan.report_output_dir / f"{report_output_stem(plan)}{suffix}"


def report_output_stem(plan: ReportPlan) -> str:
    round_text, home, away = _resolved_team_labels(plan)
    if len(plan.focus_teams) == 1:
        focus_name = home if plan.focus_teams[0] == "1" else away
        focus_text = f"{focus_name}报告"
    else:
        focus_text = "两队报告"
    pieces = [piece for piece in (round_text, home, away, focus_text) if piece.strip()]
    return sanitize_project_filename("-".join(pieces))


def _atomic_copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temp_path = target.with_name(f"{target.name}.tmp")
    try:
        shutil.copyfile(source, temp_path)
        os.replace(temp_path, target)
    except OSError:
        try:
            temp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


_LEGACY_REPORT_ROOT_FILES = (
    "report.tex",
    "report.pdf",
    "report.aux",
    "report.log",
    "report.out",
    "report.toc",
    "report_overleaf.zip",
    "latexmkrc",
)


def _cleanup_legacy_report_root(plan: ReportPlan, report_root: Path) -> None:
    if plan.report_dir.resolve() == report_root.resolve():
        return
    legacy_names = set(_LEGACY_REPORT_ROOT_FILES)
    try:
        entries = list(report_root.iterdir())
    except OSError:
        return
    for child in entries:
        try:
            if child.is_file() and (child.name in legacy_names or child.name.startswith("report.")):
                child.unlink()
            elif child.is_dir() and child.name == "figs":
                shutil.rmtree(child)
        except OSError:
            continue


def _remove_stale_materials_reports(plan: ReportPlan, keep: Path) -> None:
    stem = report_output_stem(plan)
    keep_resolved = keep.resolve()
    for suffix in (".pdf", ".tex"):
        candidate = plan.report_dir / f"{stem}{suffix}"
        if candidate.resolve() == keep_resolved:
            continue
        if candidate.is_file():
            try:
                candidate.unlink()
            except OSError:
                pass


def copy_named_report(plan: ReportPlan) -> Path | None:
    if plan.project_root is None or not plan.report_dir.is_dir():
        return None
    report_root = plan.report_output_dir
    if plan.pdf_path.is_file():
        source, suffix = plan.pdf_path, ".pdf"
    elif plan.tex_path.is_file():
        source, suffix = plan.tex_path, ".tex"
    else:
        return None
    report_root.mkdir(parents=True, exist_ok=True)
    named_target = report_named_path(plan, suffix)
    if named_target.resolve() != source.resolve():
        if suffix == ".pdf":
            os.replace(source, named_target)
        else:
            _atomic_copy_file(source, named_target)
    _remove_stale_materials_reports(plan, named_target)
    _cleanup_legacy_report_root(plan, report_root)
    return named_target


def report_commands(
    plan: ReportPlan,
    python_executable: str | None = None,
) -> list[ReportCommand]:
    if plan.project_root is None or plan.events_csv is None:
        raise ValueError("Report inputs are missing; resolve the required items first")
    python = python_executable or sys.executable
    root = plan.project_root
    out_dir = root / "output" / "passing_network"
    stats_dir = root / "output" / "match_stats"
    commands = [
        ReportCommand(
            "Generating xG, passing network, figures, and LaTeX report",
            (
                python,
                str(REPORT_GENERATE_SCRIPT),
                "--root",
                str(root),
                "--events",
                str(plan.events_csv),
                "--shots",
                str(plan.shots_path),
                "--out-dir",
                str(out_dir),
                "--match-stats-dir",
                str(stats_dir),
                "--report-dir",
                str(plan.report_dir),
            ),
            str(REPORT_STACK_DIR),
        )
    ]
    if plan.xelatex_path:
        for pass_number in (1, 2):
            commands.append(
                ReportCommand(
                    f"Compiling PDF with XeLaTeX (pass {pass_number}/2)",
                    (
                        plan.xelatex_path,
                        "-interaction=nonstopmode",
                        "-halt-on-error",
                        REPORT_TEX_NAME,
                    ),
                    str(plan.report_dir),
                )
            )
    return commands
