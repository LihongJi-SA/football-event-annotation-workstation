from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPORT_SRC = Path(__file__).resolve().parents[1] / "src" / "report"
PASSING_NETWORK_DIR = REPORT_SRC / "passing_network"
SCRIPTS_DIR = REPORT_SRC / "scripts"
if str(REPORT_SRC) not in sys.path:
    sys.path.insert(0, str(REPORT_SRC))
if str(PASSING_NETWORK_DIR) not in sys.path:
    sys.path.insert(0, str(PASSING_NETWORK_DIR))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import csv_adapter  # noqa: E402
import match_analysis  # noqa: E402
import passing_model  # noqa: E402
import xt_accumulation  # noqa: E402
from data_type import DribbleEvent, EventData, PassEvent  # noqa: E402

CROSS_CSV = """half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score
1,9.00,2,9,100.0,10.0,,,,cross,0
1,10.00,2,9,100.0,10.0,,90.0,30.0,cross,0
1,12.00,2,9,100.0,10.0,10,10.0,34.0,cross,1
1,14.00,1,7,20.0,40.0,8,40.0,30.0,pass,1
1,15.00,1,8,40.0,30.0,,,,shot,0
"""


def write_csv(tmp_path: Path) -> Path:
    path = tmp_path / "match-event-data.csv"
    path.write_text(CROSS_CSV, encoding="utf-8")
    return path


def test_located_crosses_are_treated_as_passes(tmp_path: Path) -> None:
    csv_path = write_csv(tmp_path)
    events = csv_adapter.load_event_data(csv_path)
    assert [(p.origin_player, p.destination_player) for p in events.passes] == [
        ("9", ""),
        ("9", "10"),
        ("7", "8"),
    ]
    assert events.skipped_passes == 1

    xthreat = csv_adapter.load_xthreat_events(csv_path)
    assert len(xthreat.passes) == 3
    assert xthreat.skipped_passes == 1

    analysis = match_analysis._parse_events(csv_path)
    assert [(a.kind, a.player) for a in analysis.actions] == [
        ("pass", "9"),
        ("pass", "9"),
        ("pass", "7"),
    ]
    shot = analysis.shots[0]
    assert [a.kind for a in shot.path] == ["pass"]
    assert shot.assist is not None
    assert shot.assist.player == "7"


def test_cross_without_recipient_feeds_outgoing_player_data() -> None:
    events = EventData(
        team_ids=["1"],
        passes=[
            PassEvent(
                origin_player="10",
                destination_player="",
                team_id="1",
                origin_pos_x=20.0,
                origin_pos_y=30.0,
                destination_pos_x=80.0,
                destination_pos_y=30.0,
            )
        ],
    )
    network = passing_model.TeamPassingNetwork(events, "1")
    assert network.players == ["10"]
    rows = xt_accumulation.accumulate(events, np.zeros(48))
    by_player = {entry.player: entry for entry in rows}
    assert by_player["10"].passed == 1
    assert by_player["10"].received == 0


def test_progression_vector_averages_only_successful_actions() -> None:
    events = EventData(
        team_ids=["1", "2"],
        passes=[
            PassEvent(
                origin_player="7",
                destination_player="8",
                team_id="1",
                origin_pos_x=20.0,
                origin_pos_y=30.0,
                destination_pos_x=40.0,
                destination_pos_y=30.0,
                successful=True,
            ),
            PassEvent(
                origin_player="7",
                destination_player="8",
                team_id="1",
                origin_pos_x=50.0,
                origin_pos_y=30.0,
                destination_pos_x=40.0,
                destination_pos_y=30.0,
                successful=True,
            ),
            PassEvent(
                origin_player="7",
                destination_player="8",
                team_id="1",
                origin_pos_x=10.0,
                origin_pos_y=10.0,
                destination_pos_x=90.0,
                destination_pos_y=60.0,
                successful=False,
            ),
        ],
        dribbles=[
            DribbleEvent(
                player="7",
                team_id="1",
                origin_pos_x=0.0,
                origin_pos_y=0.0,
                destination_pos_x=10.0,
                destination_pos_y=10.0,
                successful=True,
            )
        ],
    )
    rows = xt_accumulation.accumulate(events, np.zeros(48))
    entry = {row.player: row for row in rows}["7"]
    assert entry.prog_count == 3
    assert entry.prog_dx == pytest.approx(7.0)
    assert entry.prog_dy == pytest.approx(68.0 / 30.0)
    assert entry.prog_distance == pytest.approx((7.0**2 + (68.0 / 30.0) ** 2) ** 0.5)


def test_progression_distance_negative_when_mean_vector_points_backward() -> None:
    events = EventData(
        team_ids=["1", "2"],
        passes=[
            PassEvent(
                origin_player="7",
                destination_player="8",
                team_id="1",
                origin_pos_x=60.0,
                origin_pos_y=30.0,
                destination_pos_x=40.0,
                destination_pos_y=30.0,
                successful=True,
            )
        ],
    )
    rows = xt_accumulation.accumulate(events, np.zeros(48))
    entry = {row.player: row for row in rows}["7"]
    assert entry.prog_dx == pytest.approx(-21.0)
    assert entry.prog_distance == pytest.approx(-21.0)


def test_report_tables_show_requested_columns(tmp_path: Path, monkeypatch) -> None:
    import build_match_report_tex as report

    slug = report.team_slug("1")
    (tmp_path / f"xt_accumulation_{slug}.csv").write_text(
        "team,player,received,passed,pass_success,pass_total,dribbles,"
        "dribble_success,dribble_total,shots,goals,xg,xt_pass,xt_dribble,"
        "xt_out_total,prog_dx,prog_dy,prog_distance\n"
        "1,18,2,5,4,6,2,1,3,2,1,0.420000,0.300000,0.050000,0.350000,"
        "6.5,1.0,6.576473\n"
        "1,9,1,2,2,2,1,1,2,0,0,0.000000,0.100000,0.000000,0.100000,"
        "-3.0,0.0,-3.0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(report, "ARTIFACT_DIR", tmp_path, raising=False)
    monkeypatch.setattr(report, "player_label", lambda team, player: str(player))
    monkeypatch.setattr(report, "report_min_actions", lambda: 0)
    stats = report.player_stats_table("1")
    assert "球员 | 传球 | 传球<br>成功率 | 盘带 | 盘带<br>成功率" in stats
    assert "预期射门<br>累计值" in stats
    assert "| 9 | 2/2 | 100% | 1/2 | 50% | 0 | 0.000 |" in stats
    assert "| 18 | 4/6 | 67% | 1/3 | 33% | 2 | 0.420 |" in stats
    assert stats.index("| 9 |") < stats.index("| 18 |")
    xt = report.xt_table("1")
    assert "平均推进<br>距离" in xt
    assert "预期威胁<br>合计" in xt
    assert "xG" not in xt and "xT" not in xt
    assert "| 18 | 4 | 1 | +6.6 | 0.300 | 0.050 | 0.350 |" in xt
    assert "| 9 | 2 | 1 | -3.0 | 0.100 | 0.000 | 0.100 |" in xt


def test_player_stats_table_sorts_by_rate_then_total_actions(tmp_path: Path, monkeypatch) -> None:
    import build_match_report_tex as report

    slug = report.team_slug("1")
    header = (
        "team,player,received,passed,pass_success,pass_total,dribbles,"
        "dribble_success,dribble_total,shots,goals,xg,xt_pass,xt_dribble,"
        "xt_out_total,prog_dx,prog_dy,prog_distance\n"
    )
    (tmp_path / f"xt_accumulation_{slug}.csv").write_text(
        header
        + "1,7,0,2,1,2,2,2,2,0,0,0.000,0.0,0.0,0.0,0.0,0.0,0.0\n"
        + "1,5,0,4,2,4,3,3,3,0,0,0.000,0.0,0.0,0.0,0.0,0.0,0.0\n"
        + "1,11,0,4,4,4,2,1,2,0,0,0.000,0.0,0.0,0.0,0.0,0.0,0.0\n"
        + "1,3,0,2,1,2,1,1,1,0,0,0.000,0.0,0.0,0.0,0.0,0.0,0.0\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(report, "ARTIFACT_DIR", tmp_path, raising=False)
    monkeypatch.setattr(report, "player_label", lambda team, player: str(player))
    monkeypatch.setattr(report, "report_min_actions", lambda: 0)
    stats = report.player_stats_table("1")
    order = [stats.index(f"| {player} |") for player in ("5", "11", "7", "3")]
    assert order == sorted(order)


def _library_match_csv(root: Path, rows: str) -> Path:
    path = root / "input" / "events" / "events.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score,xg\n"
    path.write_text(header + rows, encoding="utf-8")
    return path


def test_history_matches_find_same_team_library_siblings(tmp_path: Path) -> None:
    library = tmp_path / "C组"
    current = library / "第1轮-红星-蓝军"
    _library_match_csv(
        current,
        "1,10.00,1,7,20.0,30.0,8,40.0,30.0,pass,1,\n1,11.00,2,9,20.0,30.0,10,40.0,30.0,pass,1,\n",
    )
    sibling = library / "第2轮-黄队-红星"
    _library_match_csv(
        sibling,
        "1,10.00,2,7,20.0,30.0,8,40.0,30.0,pass,1,\n1,11.00,1,9,20.0,30.0,10,40.0,30.0,pass,1,\n",
    )
    sibling_blue = library / "第3轮-蓝军-绿队"
    _library_match_csv(
        sibling_blue,
        "1,10.00,1,7,20.0,30.0,8,40.0,30.0,pass,1,\n1,11.00,2,9,20.0,30.0,10,40.0,30.0,pass,1,\n",
    )
    unrelated = library / "第4轮-黄队-绿队"
    _library_match_csv(
        unrelated,
        "1,10.00,1,7,20.0,30.0,8,40.0,30.0,pass,1,\n1,11.00,2,9,20.0,30.0,10,40.0,30.0,pass,1,\n",
    )
    empty = library / "第5轮-蓝队-红星"
    _library_match_csv(empty, "")
    aggregate = library / "红星"
    aggregate.mkdir()
    (aggregate / "data").mkdir()
    (aggregate / "data" / "config.json").write_text(
        '{"team_names": {"1": "红星", "2": "对手"}}',
        encoding="utf-8",
    )
    _library_match_csv(
        aggregate,
        "1,10.00,1,7,20.0,30.0,8,40.0,30.0,pass,1,\n1,11.00,2,9,20.0,30.0,10,40.0,30.0,pass,1,\n",
    )

    red = xt_accumulation.history_matches(current, "1")
    assert [(match.root.name, match.team_id) for match in red] == [("第2轮-黄队-红星", "2")]
    blue = xt_accumulation.history_matches(current, "2")
    assert [(match.root.name, match.team_id) for match in blue] == [("第3轮-蓝军-绿队", "1")]


def test_aggregate_history_rows_sums_team_rows_across_matches(tmp_path: Path) -> None:
    library = tmp_path / "C组"
    current = library / "第1轮-红星-蓝军"
    current_csv = _library_match_csv(
        current,
        "1,10.00,1,7,20.0,30.0,8,40.0,30.0,pass,1,\n"
        "1,12.00,1,7,80.0,30.0,,,,shot,0,0.200000\n"
        "1,13.00,2,9,20.0,30.0,10,40.0,30.0,pass,1,\n",
    )
    sibling = library / "第2轮-黄队-红星"
    _library_match_csv(
        sibling,
        "1,10.00,2,7,20.0,30.0,8,40.0,30.0,pass,1,\n"
        "1,12.00,2,7,80.0,30.0,,,,shot,0,0.300000\n"
        "1,11.00,1,5,20.0,30.0,6,40.0,30.0,pass,1,\n",
    )
    events = csv_adapter.load_event_data(current_csv)
    surface = np.zeros(len(xt_accumulation.pitch_graph.nodes))
    rows = xt_accumulation.accumulate(events, surface)
    history = xt_accumulation.history_matches(current, "1")
    with tempfile.TemporaryDirectory() as tmp:
        merged = xt_accumulation.aggregate_history_rows("1", rows, history, surface, Path(tmp))
    by_player = {entry.player: entry for entry in merged}
    assert set(by_player) == {"7", "8"}
    assert by_player["7"].passed == 2
    assert by_player["7"].shots == 2
    assert by_player["7"].xg == pytest.approx(0.5)
    assert by_player["8"].received == 2
