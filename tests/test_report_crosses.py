from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPORT_SRC = Path(__file__).resolve().parents[1] / "src" / "report"
PASSING_NETWORK_DIR = REPORT_SRC / "passing_network"
if str(REPORT_SRC) not in sys.path:
    sys.path.insert(0, str(REPORT_SRC))
if str(PASSING_NETWORK_DIR) not in sys.path:
    sys.path.insert(0, str(PASSING_NETWORK_DIR))

import csv_adapter  # noqa: E402
import match_analysis  # noqa: E402
import passing_model  # noqa: E402
import xt_accumulation  # noqa: E402
from data_type import EventData, PassEvent  # noqa: E402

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
