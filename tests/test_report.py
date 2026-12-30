from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.annotation.schema import load_event_schema
from app.core.paths import CONFIG_DIR
from app.export.shot_json import parse_shot_json_file
from app.main_window import MainWindow
from app.report.report_service import (
    DEFAULT_REPORT_PROJECT_ROOT,
    REPORT_GENERATE_SCRIPT,
    REPORT_STACK_DIR,
    STATUS_INVALID,
    STATUS_MISSING,
    STATUS_OK,
    ReportCommand,
    copy_named_report,
    plan_for_focus_teams,
    plan_summary,
    prepare_report_inputs,
    report_commands,
    report_output_stem,
    scan_report_plan,
)
from app.ui.report_dialog import ReportDialog, ReportRunThread

DEFAULT_CSV_HEADER = "half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\n"
DEFAULT_EVENTS_CSV = (
    DEFAULT_CSV_HEADER
    + "1,12.19,1,9,90.0,34.0,,,,shot,0\n"
    + "1,13.05,1,9,50.0,34.0,10,80.0,34.0,pass,1\n"
    + "1,13.06,2,7,50.0,34.0,8,60.0,40.0,pass,1\n"
)
DEFAULT_SHOTS_JSON = json.dumps(
    {
        "shots": [
            {
                "time": "12:19",
                "team": "team1",
                "score": 0,
                "shot": [90.0, 34.0],
                "goalkeeper": [],
                "defenders": [],
                "shot_body_part": "",
                "play_pattern": "",
                "shot_technique": "",
                "shot_first_time": None,
                "under_pressure": None,
            }
        ]
    }
)


def write_config(root: Path, config: dict | None = None) -> Path:
    payload = config
    if payload is None:
        payload = {
            "team_names": {"1": "Home", "2": "Away"},
            "language": 1,
            "passing_network": {
                "target_period": [
                    {"team1": {"start": 0.0, "end": 100.0}},
                    {"team2": {"start": 0.0, "end": 100.0}},
                ]
            },
            "report": {"focus_team": []},
            "formation": {
                "1": {"1": "GK", "4": "CB", "9": "CF"},
                "2": {"1": "GK", "5": "CB", "10": "CF"},
            },
        }
    path = root / "data" / "config.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def write_events_csv(
    root: Path, name: str = "match-event-data.csv", text: str | None = None
) -> Path:
    path = root / "input" / "events" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        text if text is not None else DEFAULT_EVENTS_CSV,
        encoding="utf-8",
    )
    return path


def write_shot_json(root: Path, content: str = DEFAULT_SHOTS_JSON) -> Path:
    path = root / "input" / "shots" / "shot.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def make_structured_project(root: Path, *, complete: bool = True) -> Path:
    for relative in ("input", "output", "data"):
        (root / relative).mkdir(parents=True, exist_ok=True)
    if complete:
        write_config(root)
        write_events_csv(root)
        write_shot_json(root)
    return root


def items_by_key(plan):
    return {item.key: item for item in plan.items}


def test_scan_report_plan_without_project_lists_missing_project_folder() -> None:
    plan = scan_report_plan(None, xelatex_path="")
    assert plan.ready is False
    assert plan.project_root is None
    assert plan.events_csv is None
    items = items_by_key(plan)
    assert items["project"].status == STATUS_MISSING
    assert "Project folder" in plan_summary(plan)
    assert "Open a project folder first" in plan_summary(plan)
    with pytest.raises(ValueError):
        report_commands(plan)


def test_scan_report_plan_lists_missing_config_events_and_shots(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match", complete=False)
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is False
    items = items_by_key(plan)
    assert items["config"].status == STATUS_MISSING
    assert Path(items["config"].path) == root / "data" / "config.json"
    assert items["events_csv"].status == STATUS_MISSING
    assert items["shot_json"].status == STATUS_MISSING
    assert Path(items["shot_json"].path) == root / "input" / "shots" / "shot.json"
    assert items["project"].status == STATUS_OK
    assert plan.blocking_items
    summary = plan_summary(plan)
    assert "Missing or invalid required items (3):" in summary
    assert "[Missing] Config file:" in summary
    assert "[Missing] Event CSV:" in summary
    assert "[Missing] Shot file:" in summary


def test_scan_report_plan_ready_structured_project_and_optional_xelatex(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match")
    csv_path = root / "input" / "events" / "match-event-data.csv"
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    assert plan.blocking_items == ()
    assert plan.events_csv == csv_path.resolve()
    assert plan.config_path == (root / "data" / "config.json").resolve()
    assert plan.report_dir == root.resolve() / "output" / "report" / "Home-Away"
    assert plan.report_output_dir == root.resolve() / "output" / "report"
    assert plan.tex_path == plan.report_dir / "report.tex"
    assert plan.pdf_path == plan.report_dir / "report.pdf"
    assert plan.zip_path == plan.report_dir / "report_overleaf.zip"
    assert plan.xelatex_path is None
    items = items_by_key(plan)
    assert items["xelatex"].status == STATUS_MISSING
    assert items["xelatex"].required is False
    assert items["generator"].status == STATUS_OK
    assert Path(items["generator"].path) == REPORT_GENERATE_SCRIPT
    summary = plan_summary(plan)
    assert "All required files and tools are present." in summary
    assert "Optional: XeLaTeX (PDF compiler) not found" in summary

    commands = report_commands(plan, python_executable="python-test")
    assert len(commands) == 1
    command = commands[0]
    assert command.command[0] == "python-test"
    assert command.command[1] == str(REPORT_GENERATE_SCRIPT)
    assert command.cwd == str(REPORT_STACK_DIR)
    arguments = list(command.command)
    assert arguments[arguments.index("--root") + 1] == str(root.resolve())
    assert arguments[arguments.index("--events") + 1] == str(plan.events_csv)
    assert arguments[arguments.index("--shots") + 1] == str(plan.shots_path.resolve())
    assert arguments[arguments.index("--out-dir") + 1] == str(
        root.resolve() / "output" / "passing_network"
    )
    assert arguments[arguments.index("--match-stats-dir") + 1] == str(
        root.resolve() / "output" / "match_stats"
    )
    assert arguments[arguments.index("--report-dir") + 1] == str(plan.report_dir)


def test_scan_report_plan_with_xelatex_adds_two_compile_commands(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match")
    plan = scan_report_plan(root, xelatex_path="xelatex-test")
    assert plan.ready is True
    assert plan.xelatex_path == "xelatex-test"
    items = items_by_key(plan)
    assert items["xelatex"].status == STATUS_OK
    assert "Optional:" not in plan_summary(plan)
    commands = report_commands(plan, python_executable="python-test")
    assert len(commands) == 3
    assert commands[1].command == (
        "xelatex-test",
        "-interaction=nonstopmode",
        "-halt-on-error",
        "report.tex",
    )
    assert commands[1].cwd == str(plan.report_dir)
    assert commands[2].command == commands[1].command
    assert commands[2].cwd == str(plan.report_dir)
    assert "XeLaTeX" in commands[1].name
    assert "pass 1/2" in commands[1].name
    assert "pass 2/2" in commands[2].name


def test_scan_report_plan_reports_invalid_config_and_empty_csv(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match")
    write_config(
        root,
        {
            "passing_network": {"target_period": []},
            "report": {"focus_team": ["3"]},
            "formation": {"1": {}},
        },
    )
    write_events_csv(root, text="")
    write_shot_json(root, "{not-json")
    plan = scan_report_plan(root, xelatex_path="xelatex-test")
    assert plan.ready is False
    assert plan.events_csv is None
    items = items_by_key(plan)
    assert items["config"].status == STATUS_INVALID
    assert "target_period is empty" not in items["config"].detail
    assert "focus_team" in items["config"].detail
    assert "formation lineup for team 1 is empty" in items["config"].detail
    assert items["events_csv"].status == STATUS_INVALID
    assert "Event CSV is empty" in items["events_csv"].detail
    assert items["shot_json"].status == STATUS_INVALID
    assert "invalid JSON" in items["shot_json"].detail
    assert "[Invalid] Config file:" in plan_summary(plan)


def test_scan_report_plan_missing_formation_only_for_focus_teams(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match")
    write_config(
        root,
        {
            "passing_network": {"target_period": [[0, 45]]},
            "report": {"focus_team": "1"},
            "formation": {"1": {"1": "GK"}},
        },
    )
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    assert items_by_key(plan)["config"].status == STATUS_OK

    write_config(
        root,
        {
            "passing_network": {"target_period": [[0, 45]]},
            "report": {"focus_team": 2},
            "formation": {"1": {"1": "GK"}},
        },
    )
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is False
    assert "formation lineup for team 2 is empty" in items_by_key(plan)["config"].detail


def test_scan_report_plan_accepts_root_and_input_fallback_config(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match")
    (root / "data" / "config.json").unlink()
    input_config = root / "input" / "config.json"
    input_config.write_text(
        json.dumps(
            {
                "passing_network": {"target_period": [[0, 45]]},
                "formation": {"1": {"1": "GK"}, "2": {"1": "GK"}},
            }
        ),
        encoding="utf-8",
    )
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    assert plan.config_path == input_config.resolve()
    input_config.unlink()
    root_config = root / "config.json"
    root_config.write_text(
        json.dumps(
            {
                "passing_network": {"target_period": [[0, 45]]},
                "formation": {"1": {"1": "GK"}, "2": {"1": "GK"}},
            }
        ),
        encoding="utf-8",
    )
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    assert plan.config_path == root_config.resolve()


def test_scan_report_plan_flat_project_discovers_csv(tmp_path: Path) -> None:
    root = tmp_path / "flat"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            {
                "passing_network": {"target_period": [[0, 45]]},
                "formation": {"1": {"1": "GK"}, "2": {"1": "GK"}},
            }
        ),
        encoding="utf-8",
    )
    csv_path = root / "my-events-autosave.csv"
    csv_path.write_text(
        DEFAULT_CSV_HEADER + "1,12.19,1,9,90.0,34.0,,,,shot,0\n",
        encoding="utf-8",
    )
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    assert plan.events_csv == csv_path.resolve()
    assert plan.config_path == (root / "config.json").resolve()
    item = items_by_key(plan)["shot_json"]
    assert item.status == STATUS_OK
    assert "Will generate from 1 shot event" in item.detail


def test_scan_report_plan_prefers_single_existing_events_csv(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match")
    canonical = write_events_csv(root, "match-event-data.csv")
    second = write_events_csv(root, "other.csv")
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    assert plan.events_csv in (canonical.resolve(), second.resolve())
    items = items_by_key(plan)
    assert "2 CSV files found" in items["events_csv"].detail


def test_scan_report_plan_reports_missing_bundled_resources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_structured_project(tmp_path / "match")
    monkeypatch.setattr("app.report.report_service.REPORT_GENERATE_SCRIPT", tmp_path / "gone.py")
    monkeypatch.setattr("app.report.report_service.REPORT_XG_MODEL_DIR", tmp_path / "no_model")
    monkeypatch.setattr(
        "app.report.report_service._module_available", lambda module: module != "xgboost"
    )
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is False
    items = items_by_key(plan)
    assert items["generator"].status == STATUS_MISSING
    assert items["xg_model:xG_preprocessor.json"].status == STATUS_MISSING
    assert items["xg_model:xG_xgb.json"].status == STATUS_MISSING
    assert items["module:xgboost"].status == STATUS_MISSING
    assert items["module:scikit-learn"].status == STATUS_OK


def test_scan_and_prepare_derive_target_period_and_generate_shot_json(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match", complete=False)
    config_path = write_config(
        root,
        {
            "team_names": {"1": "Home", "2": "Away"},
            "passing_network": {"target_period": [], "keep": True},
            "report": {"focus_team": []},
            "formation": {
                "1": {
                    "1": {"role": "GK", "status": "starter"},
                    "9": {"role": "CF", "status": "starter"},
                },
                "2": {
                    "1": {"role": "GK", "status": "starter"},
                    "10": {"role": "CF", "status": "starter"},
                },
            },
        },
    )
    lines = [
        DEFAULT_CSV_HEADER.strip(),
        "1,12.19,1,9,90.0,34.0,,,,shot,0",
        "1,13.05,1,9,50.0,34.0,10,80.0,34.0,pass,1",
        "1,13.06,2,7,50.0,34.0,8,60.0,40.0,pass,1",
        ",".join(["1", "22", "1", "15", "", "", "33", "", "", "substitution", ""]),
        ",".join(["2", "45", "1", "77", "", "", "47", "", "", "substitution", ""]),
        ",".join(["2", "65.2", "1", "12", "", "", "6", "", "", "substitution", ""]),
        ",".join(["2", "68.05", "2", "70", "", "", "9", "", "", "substitution", ""]),
        ",".join(["2", "81", "2", "19", "", "", "22", "", "", "substitution", ""]),
        ",".join(["2", "81", "2", "26", "", "", "77", "", "", "substitution", ""]),
    ]
    write_events_csv(root, text="\n".join(lines) + "\n")

    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    items = items_by_key(plan)
    assert items["config"].status == STATUS_OK
    assert "derived from 6 substitution event(s)" in items["config"].detail
    assert items["shot_json"].status == STATUS_OK
    assert "Will generate from 1 shot event" in items["shot_json"].detail

    preparation = prepare_report_inputs(plan)
    assert preparation.config_updated is True
    assert preparation.shots_generated is True
    assert preparation.shot_count == 1
    assert any("Derived passing_network.target_period" in line for line in preparation.messages)
    assert any("Generated" in line for line in preparation.messages)

    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    network = saved_config["passing_network"]
    assert network["keep"] is True
    assert network["target_period"] == [
        {"team1": {"start": 0.0, "end": 22.0}},
        {"team1": {"start": 22.0, "end": 45.0}},
        {"team1": {"start": 45.0, "end": 65.2}},
        {"team1": {"start": 65.2, "end": 100.0}},
        {"team2": {"start": 0.0, "end": 68.05}},
        {"team2": {"start": 68.05, "end": 81.0}},
        {"team2": {"start": 81.0, "end": 100.0}},
    ]
    assert saved_config["team_names"] == {"1": "Home", "2": "Away"}
    assert saved_config["formation"]["1"]["1"]["role"] == "GK"

    schema = load_event_schema()
    parsed = parse_shot_json_file(plan.shots_path, schema)
    assert len(parsed.entries) == 1
    entry = parsed.entries[0]
    assert entry.time == "12:19"
    assert entry.team == 1
    assert entry.shot_coordinates == (90.0, 34.0)
    assert list((root / "data").glob("*.tmp")) == []
    assert list((root / "input" / "shots").glob("*.tmp")) == []

    second = prepare_report_inputs(plan)
    assert second.config_updated is False
    assert second.shots_generated is False
    assert second.shot_count == 1
    assert second.messages == ()


def test_prepare_report_inputs_generates_shot_json_enriched_from_database(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match")
    write_shot_json(root, '{"shots": []}')
    service = EventService.open(
        root / "data" / "project.sqlite",
        project_name="DB Match",
    )
    service.create_event(
        EventRecord(
            half=1,
            match_time_ms=739_000,
            event_type="shot",
            team=1,
            from_player=9,
            from_x=90.0,
            from_y=34.0,
            score=1,
            extra={
                "goalkeeper_x": 95.0,
                "goalkeeper_y": 34.0,
                "defenders": [[85.0, 30.0], [86.0, 40.0]],
                "shot_body_part": "Right Foot",
                "play_pattern": "Regular Play",
                "shot_technique": "Normal",
                "shot_first_time": True,
                "under_pressure": False,
            },
        )
    )
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    shot_item = items_by_key(plan)["shot_json"]
    assert shot_item.status == STATUS_OK
    assert "Will generate from 1 shot event" in shot_item.detail
    assert "existing file will be replaced" in shot_item.detail

    preparation = prepare_report_inputs(plan)
    assert preparation.shots_generated is True
    parsed = parse_shot_json_file(plan.shots_path, load_event_schema())
    entry = parsed.entries[0]
    assert entry.time == "12:19"
    assert entry.team == 1
    assert entry.shot_coordinates == (90.0, 34.0)
    assert entry.goalkeeper_coordinates == (95.0, 34.0)
    assert entry.defenders == ((85.0, 30.0), (86.0, 40.0))
    assert entry.shot_body_part == "Right Foot"
    assert entry.play_pattern == "Regular Play"
    assert entry.shot_technique == "Normal"
    assert entry.shot_first_time is True
    assert entry.under_pressure is False


def test_prepare_report_inputs_preserves_valid_existing_inputs(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match")
    shot_path = root / "input" / "shots" / "shot.json"
    config_path = root / "data" / "config.json"
    original_shot = shot_path.read_bytes()
    original_config = config_path.read_bytes()
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    preparation = prepare_report_inputs(plan)
    assert preparation.config_updated is False
    assert preparation.shots_generated is False
    assert preparation.shot_count == 1
    assert shot_path.read_bytes() == original_shot
    assert config_path.read_bytes() == original_config


def test_prepare_report_inputs_uses_full_match_period_without_substitutions(
    tmp_path: Path,
) -> None:
    root = make_structured_project(tmp_path / "match", complete=False)
    config_path = write_config(
        root,
        {
            "passing_network": {"target_period": []},
            "report": {"focus_team": []},
            "formation": {"1": {"1": "GK"}, "2": {"1": "GK"}},
        },
    )
    write_events_csv(root)
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is True
    assert "full-match window if none exist" in items_by_key(plan)["config"].detail
    preparation = prepare_report_inputs(plan)
    assert preparation.config_updated is True
    assert preparation.shots_generated is True
    saved_config = json.loads(config_path.read_text(encoding="utf-8"))
    assert saved_config["passing_network"]["target_period"] == [
        {"team1": {"start": 0.0, "end": 100.0}},
        {"team2": {"start": 0.0, "end": 100.0}},
    ]


def test_scan_report_plan_blocks_shot_events_without_coordinates(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match", complete=False)
    write_config(root)
    write_events_csv(
        root,
        text=DEFAULT_CSV_HEADER
        + ",".join(["1", "12.19", "1", "9", "", "", "", "", "", "shot", "0"])
        + "\n",
    )
    plan = scan_report_plan(root, xelatex_path="")
    assert plan.ready is False
    shot_item = items_by_key(plan)["shot_json"]
    assert shot_item.status == STATUS_INVALID
    assert "Cannot generate shot.json from shot events" in shot_item.detail
    assert "no usable pitch coordinates" in shot_item.detail


def test_report_run_thread_executes_commands_and_reports_output(tmp_path: Path, qtbot) -> None:
    root = make_structured_project(tmp_path / "match")
    base_plan = scan_report_plan(root, xelatex_path="")
    plan = replace(base_plan, xelatex_path="xelatex-test")
    code = (
        "import pathlib, sys; "
        "p = pathlib.Path(sys.argv[1]); p.mkdir(parents=True, exist_ok=True); "
        "(p / 'report.tex').write_text('tex', encoding='utf-8'); "
        "(p / 'report.pdf').write_bytes(b'%PDF'); "
        "print('step output line')"
    )
    script = (
        ReportCommand("Fake report step", (sys.executable, "-c", code, str(plan.report_dir))),
        ReportCommand("Fake compile step", (sys.executable, "-c", "print('compile line')")),
    )
    thread = ReportRunThread(plan, python_executable="python-test")
    thread._commands = list(script)
    lines: list[str] = []
    stages: list[str] = []
    progress: list[int] = []
    thread.outputLine.connect(lines.append)
    thread.stageChanged.connect(stages.append)
    thread.progressChanged.connect(progress.append)
    thread.start()
    with qtbot.waitSignal(thread.runFinished, timeout=15000) as blocker:
        pass
    named_pdf = plan.report_output_dir / "match-Home-Away-两队报告.pdf"
    assert blocker.args[0] is True
    assert "Report generated:" in blocker.args[1]
    assert str(named_pdf) in blocker.args[1]
    assert stages == ["Preparing report inputs", "Fake report step", "Fake compile step"]
    assert progress[0] == 0
    assert progress[-1] == 100
    assert progress == sorted(progress)
    assert len(progress) > 2
    assert any(line.strip().startswith("$ ") for line in lines)
    assert "step output line" in lines
    assert "compile line" in lines
    assert plan.tex_path.is_file()
    assert not plan.pdf_path.exists()
    assert named_pdf.is_file()
    assert plan.report_dir == root.resolve() / "output" / "report" / "Home-Away"
    assert plan.report_output_dir == root.resolve() / "output" / "report"
    assert not (plan.report_output_dir / "report.pdf").exists()
    assert not (plan.report_output_dir / "Home").exists()
    assert not (plan.report_output_dir / "Away").exists()


def test_report_run_thread_progress_increases_continuously_from_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qtbot
) -> None:
    units: dict[str, float] = {}
    monkeypatch.setattr("app.ui.report_dialog._REPORT_COMMAND_UNITS", units)
    root = make_structured_project(tmp_path / "match")
    plan = scan_report_plan(root, xelatex_path="")
    lines = [
        "import pathlib, sys",
        "p = pathlib.Path(sys.argv[1]); p.mkdir(parents=True, exist_ok=True); "
        "(p / 'report.tex').write_text('tex', encoding='utf-8')",
        "print('== xG scoring (apply_xg_scores.py) ==', flush=True)",
    ]
    lines.extend(f"print('output line {index}', flush=True)" for index in range(30))
    lines.append("print('== match report (.tex, figs/ and Overleaf zip) ==', flush=True)")
    lines.extend(f"print('more line {index}', flush=True)" for index in range(15))
    code = "\n".join(lines)
    thread = ReportRunThread(plan, python_executable="python-test")
    thread._commands = [
        ReportCommand(
            "Generating report",
            (sys.executable, "-c", code, str(plan.report_dir)),
        )
    ]
    progress: list[int] = []
    thread.progressChanged.connect(progress.append)
    thread.start()
    with qtbot.waitSignal(thread.runFinished, timeout=15000) as blocker:
        pass
    assert blocker.args[0] is True
    assert progress[0] == 0
    assert progress[-1] == 100
    assert progress == sorted(progress)
    assert len(set(progress)) >= 15
    assert any(0 < value < 100 for value in progress)
    assert units["Generating report"] > 40


def test_report_run_thread_reports_failed_exit_code(tmp_path: Path, qtbot) -> None:
    root = make_structured_project(tmp_path / "match")
    plan = scan_report_plan(root, xelatex_path="")
    thread = ReportRunThread(plan)
    thread._commands = [
        ReportCommand(
            "Failing step",
            (sys.executable, "-c", "import sys; print('bad news'); sys.exit(3)"),
        )
    ]
    lines: list[str] = []
    thread.outputLine.connect(lines.append)
    thread.start()
    with qtbot.waitSignal(thread.runFinished, timeout=15000) as blocker:
        pass
    assert blocker.args[0] is False
    assert "Failing step failed with exit code 3" in blocker.args[1]
    assert "bad news" in lines


def test_report_dialog_shows_missing_files_and_disables_generate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qtbot
) -> None:
    monkeypatch.setattr("app.report.report_service.shutil.which", lambda name: None)
    root = make_structured_project(tmp_path / "match", complete=False)
    dialog = ReportDialog(root)
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.isVisible() is True
    assert dialog.windowTitle() == "Match Report"
    assert str(root) in dialog.project_folder_edit.text()
    table = dialog.requirements_table
    labels = [table.item(row, 0).text() for row in range(table.rowCount())]
    statuses = {
        table.item(row, 0).text(): table.item(row, 1).text() for row in range(table.rowCount())
    }
    details = {
        table.item(row, 0).text(): table.item(row, 2).text() for row in range(table.rowCount())
    }
    assert "Config file" in labels
    assert "Event CSV" in labels
    assert "Shot file" in labels
    assert "XeLaTeX (PDF compiler)" not in labels
    assert not any(label.startswith("Python package:") for label in labels)
    assert "Report generator script" not in labels
    assert statuses["Config file"] == "Missing"
    assert statuses["Event CSV"] == "Missing"
    assert statuses["Shot file"] == "Missing"
    assert str(root / "data" / "config.json") in details["Config file"]
    log_text = dialog.log_view.toPlainText()
    assert "Missing or invalid required items (3):" in log_text
    assert "[Missing] Config file:" in log_text
    assert "XeLaTeX" not in log_text
    assert not hasattr(dialog, "summary_label")
    for column in range(table.columnCount()):
        assert table.columnWidth(column) >= table.sizeHintForColumn(column)
    assert dialog.generate_button.isEnabled() is False
    assert dialog.open_pdf_button.isEnabled() is False
    assert dialog.open_folder_button.isEnabled() is False
    dialog.close()
    QApplication.processEvents()


def test_report_dialog_refreshes_after_files_appear_and_runs_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qtbot
) -> None:
    monkeypatch.setattr("app.report.report_service.shutil.which", lambda name: None)
    root = make_structured_project(tmp_path / "match", complete=False)
    dialog = ReportDialog(root)
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.plan is not None and dialog.plan.ready is False
    assert dialog.generate_button.isEnabled() is False
    assert "Missing or invalid required items (3):" in dialog.log_view.toPlainText()
    write_config(root)
    write_events_csv(root)
    write_shot_json(root)
    dialog.refresh_button.click()
    assert dialog.plan is not None and dialog.plan.ready is True
    assert dialog.log_view.toPlainText() == ""
    assert dialog.generate_button.isEnabled() is True

    code = (
        "import pathlib, sys; "
        "p = pathlib.Path(sys.argv[1]); p.mkdir(parents=True, exist_ok=True); "
        "(p / 'report.tex').write_text('tex', encoding='utf-8'); "
        "print('generated tex')"
    )
    commands = [
        ReportCommand(
            "Fake report step",
            (sys.executable, "-c", code, str(dialog.plan.report_dir)),
        )
    ]
    monkeypatch.setattr(
        "app.ui.report_dialog.report_commands",
        lambda plan, python_executable=None: list(commands),
    )
    dialog.start_generation()
    qtbot.waitUntil(lambda: dialog._thread is None, timeout=15000)
    QApplication.processEvents()
    assert "generated tex" in dialog.log_view.toPlainText()
    assert "Report generated:" in dialog.status_label.text()
    assert "PDF skipped: XeLaTeX not found" in dialog.status_label.text()
    assert dialog.plan is not None and dialog.plan.ready is True
    assert dialog.plan.tex_path.is_file()
    assert dialog.generate_button.isEnabled() is True
    dialog.close()
    QApplication.processEvents()


def test_report_dialog_without_project_or_not_ready_does_not_start(qtbot) -> None:
    dialog = ReportDialog(None)
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.plan is None
    assert dialog.project_root == DEFAULT_REPORT_PROJECT_ROOT
    assert dialog.project_folder_edit.text() == str(DEFAULT_REPORT_PROJECT_ROOT)
    assert dialog.requirements_table.isVisible() is False
    assert dialog.requirements_table.rowCount() == 0
    assert dialog.generate_button.isEnabled() is False
    dialog.start_generation()
    assert dialog._thread is None
    assert "Select or browse a project folder" in dialog.status_label.text()
    dialog.close()
    QApplication.processEvents()


def test_report_dialog_browses_project_folder_independently(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qtbot
) -> None:
    monkeypatch.setattr("app.report.report_service.shutil.which", lambda name: None)
    root = make_structured_project(tmp_path / "match")
    dialog = ReportDialog(None)
    qtbot.addWidget(dialog)
    dialog.show()
    assert dialog.plan is None
    assert dialog.requirements_table.isVisible() is False
    assert dialog.generate_button.isEnabled() is False
    monkeypatch.setattr(
        "app.ui.report_dialog.QFileDialog.getExistingDirectory",
        lambda *args, **kwargs: str(root),
    )
    dialog.browse_button.click()
    QApplication.processEvents()
    assert dialog.project_root == root
    assert dialog.project_folder_edit.text() == str(root)
    assert dialog.plan is not None and dialog.plan.ready is True
    assert dialog.requirements_table.isVisible() is True
    assert dialog.generate_button.isEnabled() is True
    dialog.project_folder_edit.setText(str(tmp_path / "missing"))
    dialog.project_folder_edit.editingFinished.emit()
    QApplication.processEvents()
    assert dialog.generate_button.isEnabled() is False
    assert "Folder does not exist" in dialog.log_view.toPlainText()
    dialog.close()
    QApplication.processEvents()


def test_report_dialog_team_selection_limits_required_lineups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qtbot
) -> None:
    monkeypatch.setattr("app.report.report_service.shutil.which", lambda name: None)
    root = make_structured_project(tmp_path / "match", complete=False)
    write_config(
        root,
        {
            "team_names": {"1": "Home", "2": "Away"},
            "language": 1,
            "passing_network": {"target_period": [[0, 100]]},
            "report": {"focus_team": []},
            "formation": {"1": {"1": "GK", "9": "CF"}},
        },
    )
    write_events_csv(root)
    write_shot_json(root)
    dialog = ReportDialog(root)
    qtbot.addWidget(dialog)
    assert dialog.team_actions["both"].text() == "Both teams"
    assert dialog.team_actions["1"].text() == "Home"
    assert dialog.team_actions["2"].text() == "Away"
    assert dialog.team_actions["both"].isChecked() is True
    assert dialog.team_actions["1"].isChecked() is False
    assert dialog.team_actions["2"].isChecked() is False
    assert dialog.team_button.text() == "Both teams"
    assert dialog.selected_targets == ("both",)
    assert dialog.plan is not None and dialog.plan.ready is False
    assert "formation lineup for team 2 is empty" in items_by_key(dialog.plan)["config"].detail
    dialog.team_actions["both"].setChecked(False)
    QApplication.processEvents()
    assert dialog.selected_targets == ("both",)
    assert dialog.team_actions["both"].isChecked() is True
    dialog.team_actions["1"].setChecked(True)
    QApplication.processEvents()
    assert dialog.selected_targets == ("both", "1")
    assert dialog.plan is not None and dialog.plan.ready is False
    assert [plan.focus_teams for plan in dialog.plans] == [("1", "2"), ("1",)]
    dialog.team_actions["both"].setChecked(False)
    QApplication.processEvents()
    assert dialog.selected_targets == ("1",)
    assert dialog.plan is not None and dialog.plan.ready is True
    assert dialog.plan.focus_teams == ("1",)
    assert dialog.team_button.text() == "Home"
    assert dialog.generate_button.isEnabled() is True
    assert [plan.focus_teams for plan in dialog.plans] == [("1",)]
    dialog.team_actions["1"].setChecked(False)
    QApplication.processEvents()
    assert dialog.selected_targets == ("1",)
    assert dialog.team_actions["1"].isChecked() is True
    dialog.team_actions["2"].setChecked(True)
    QApplication.processEvents()
    assert dialog.selected_targets == ("1", "2")
    assert dialog.plan is not None and dialog.plan.ready is False
    assert dialog.plan.focus_teams == ("1", "2")
    assert dialog.team_button.text() == "Home, Away"
    assert [plan.focus_teams for plan in dialog.plans] == [("1",), ("2",)]
    assert [plan.report_dir.name for plan in dialog.plans] == ["Home", "Away"]
    dialog.team_actions["both"].setChecked(True)
    QApplication.processEvents()
    assert dialog.selected_targets == ("both", "1", "2")
    assert dialog.team_button.text() == "Both teams, Home, Away"
    assert [plan.focus_teams for plan in dialog.plans] == [("1", "2"), ("1",), ("2",)]
    assert [plan.report_dir.name for plan in dialog.plans] == ["Home-Away", "Home", "Away"]
    dialog.set_selected_targets(("2",))
    QApplication.processEvents()
    assert dialog.selected_targets == ("2",)
    assert dialog.plan is not None and dialog.plan.focus_teams == ("2",)
    assert dialog.plan.ready is False
    assert dialog.team_button.text() == "Away"
    dialog.close()
    QApplication.processEvents()


def test_report_run_thread_generates_all_selected_reports_in_one_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, qtbot
) -> None:
    root = make_structured_project(tmp_path / "match")
    base_plan = scan_report_plan(root, xelatex_path="")
    plans = [
        base_plan,
        plan_for_focus_teams(base_plan, ("1",)),
        plan_for_focus_teams(base_plan, ("2",)),
    ]
    code = (
        "import os, pathlib, sys; "
        "p = pathlib.Path(sys.argv[1]); p.mkdir(parents=True, exist_ok=True); "
        "(p / 'report.tex').write_text(os.environ.get('FOOTBALL_REPORT_FOCUS_TEAM', ''), "
        "encoding='utf-8'); "
        "print('focus=' + os.environ.get('FOOTBALL_REPORT_FOCUS_TEAM', ''))"
    )
    monkeypatch.setattr(
        "app.ui.report_dialog.report_commands",
        lambda plan, python_executable=None: [
            ReportCommand("Fake report step", (sys.executable, "-c", code, str(plan.report_dir)))
        ],
    )
    thread = ReportRunThread(plans, python_executable="python-test")
    lines: list[str] = []
    progress: list[int] = []
    thread.outputLine.connect(lines.append)
    thread.progressChanged.connect(progress.append)
    thread.start()
    with qtbot.waitSignal(thread.runFinished, timeout=15000) as blocker:
        pass
    assert blocker.args[0] is True
    output_dir = root.resolve() / "output" / "report"
    assert sorted(path.name for path in output_dir.iterdir()) == sorted(
        [
            "Home-Away",
            "Home",
            "Away",
            "match-Home-Away-两队报告.tex",
            "match-Home-Away-Home报告.tex",
            "match-Home-Away-Away报告.tex",
        ]
    )
    assert (output_dir / "Home-Away" / "report.tex").read_text(encoding="utf-8") == "1,2"
    assert (output_dir / "Home" / "report.tex").read_text(encoding="utf-8") == "1"
    assert (output_dir / "Away" / "report.tex").read_text(encoding="utf-8") == "2"
    assert any("focus=1,2" in line for line in lines)
    assert any("focus=1" in line for line in lines)
    assert any("focus=2" in line for line in lines)
    assert progress[0] == 0
    assert progress[-1] == 100
    for stem in ("两队报告", "Home报告", "Away报告"):
        assert f"match-Home-Away-{stem}.tex" in blocker.args[1]


def test_report_output_stem_uses_round_home_away_and_selection(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "第10轮-宜宾-德阳")
    write_config(
        root,
        {
            "team_names": {"1": "宜宾", "2": "德阳"},
            "language": 1,
            "passing_network": {"target_period": [[0, 100]]},
            "report": {"focus_team": []},
            "formation": {"1": {"1": "GK"}, "2": {"1": "GK"}},
        },
    )
    both = scan_report_plan(root, focus_teams=("1", "2"))
    assert report_output_stem(both) == "第10轮-宜宾-德阳-两队报告"
    assert both.report_dir == root.resolve() / "output" / "report" / "宜宾-德阳"
    assert both.report_output_dir == root.resolve() / "output" / "report"
    team1 = scan_report_plan(root, focus_teams=("1",))
    assert report_output_stem(team1) == "第10轮-宜宾-德阳-宜宾报告"
    assert team1.report_dir == root.resolve() / "output" / "report" / "宜宾"
    assert team1.pdf_path == team1.report_dir / "report.pdf"
    team2 = scan_report_plan(root, focus_teams=("2",))
    assert report_output_stem(team2) == "第10轮-宜宾-德阳-德阳报告"
    assert team2.report_dir == root.resolve() / "output" / "report" / "德阳"
    assert report_output_stem(scan_report_plan(None)) == "主队-客队-两队报告"
    team1_commands = report_commands(team1, python_executable="python-test")
    args = list(team1_commands[0].command)
    assert args[args.index("--report-dir") + 1] == str(team1.report_dir)
    assert report_commands(
        scan_report_plan(root, focus_teams=("1",), xelatex_path="xelatex-test"),
        python_executable="python-test",
    )[1].cwd == str(team1.report_dir)


def test_copy_named_report_uses_selected_team_filename(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "第10轮-宜宾-德阳")
    write_config(
        root,
        {
            "team_names": {"1": "宜宾", "2": "德阳"},
            "language": 1,
            "passing_network": {"target_period": [[0, 100]]},
            "report": {"focus_team": []},
            "formation": {"1": {"1": "GK"}, "2": {"1": "GK"}},
        },
    )
    plan = scan_report_plan(root, focus_teams=("2",))
    output_dir = root.resolve() / "output" / "report"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "report.pdf").write_bytes(b"stale-root")
    (output_dir / "report.tex").write_text("stale-root", encoding="utf-8")
    (output_dir / "report_overleaf.zip").write_bytes(b"stale-root")
    (output_dir / "latexmkrc").write_text("stale-root", encoding="utf-8")
    (output_dir / "figs").mkdir()
    (output_dir / "figs" / "stale.png").write_bytes(b"stale-root")
    plan.report_dir.mkdir(parents=True, exist_ok=True)
    plan.pdf_path.write_bytes(b"%PDF-fake")
    plan.tex_path.write_text("tex", encoding="utf-8")
    named = copy_named_report(plan)
    team_dir = output_dir / "德阳"
    expected = output_dir / "第10轮-宜宾-德阳-德阳报告.pdf"
    assert named == expected
    assert named.read_bytes() == b"%PDF-fake"
    assert not plan.pdf_path.exists()
    assert (team_dir / "report.tex").is_file()
    assert not (output_dir / "report.pdf").exists()
    assert sorted(path.name for path in output_dir.iterdir()) == ["德阳", expected.name]
    assert list(team_dir.glob("*.tmp")) == []
    assert list(plan.report_dir.glob("*.tmp")) == []


def test_report_config_focus_team_env_override(tmp_path: Path) -> None:
    root = make_structured_project(tmp_path / "match")
    write_config(
        root,
        {
            "passing_network": {"target_period": [[0, 100]]},
            "report": {"focus_team": "2"},
            "formation": {"1": {"1": "GK"}, "2": {"1": "GK"}},
        },
    )
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(REPORT_STACK_DIR / 'passing_network')!r}); "
        "import config; print(json.dumps(config.report_focus_teams()))"
    )
    for value, expected in (
        ("1", ["1"]),
        ("2", ["2"]),
        ("1,2", ["1", "2"]),
        ("both", ["1", "2"]),
    ):
        environment = {
            **os.environ,
            "FOOTBALL_ROOT": str(root.resolve()),
            "FOOTBALL_REPORT_FOCUS_TEAM": value,
        }
        completed = subprocess.run(
            [sys.executable, "-c", code],
            cwd=str(tmp_path),
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
        assert json.loads(completed.stdout.strip().splitlines()[-1]) == expected
    environment = {k: v for k, v in os.environ.items() if k != "FOOTBALL_REPORT_FOCUS_TEAM"}
    environment["FOOTBALL_ROOT"] = str(root.resolve())
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(tmp_path),
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(completed.stdout.strip().splitlines()[-1]) == ["2"]


def test_main_window_report_action_opens_report_dialog(
    qtbot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.report.report_service.shutil.which", lambda name: None)
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        assert window.report_action.text() == "Match Report..."
        assert window.report_action.isEnabled() is True
        standalone = window.open_report_dialog()
        assert standalone is not None
        assert standalone.isVisible() is True
        assert standalone.project_root == DEFAULT_REPORT_PROJECT_ROOT
        assert standalone.plan is None
        assert standalone.requirements_table.isVisible() is False
        assert standalone.generate_button.isEnabled() is False
        standalone.close()
        qtbot.waitUntil(lambda: window.report_dialog is None, timeout=5000)
        window.new_project_path(tmp_path / "report_gui.sqlite", project_name="Report GUI")
        qtbot.waitUntil(
            lambda: window.event_runner.pending_count() == 0 and window.event_service is not None,
            timeout=5000,
        )
        assert window.report_action.isEnabled() is True
        window.report_action.trigger()
        QApplication.processEvents()
        dialog = window.report_dialog
        assert dialog is not None
        assert dialog.isVisible() is True
        assert dialog.project_root is not None
        table = dialog.requirements_table
        statuses = [table.item(row, 1).text() for row in range(table.rowCount())]
        assert "Missing" in statuses
        assert "Missing or invalid required items" in dialog.log_view.toPlainText()
        dialog.close()
        qtbot.waitUntil(lambda: window.report_dialog is None, timeout=5000)
    finally:
        window.close()
        QApplication.processEvents()
