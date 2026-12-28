from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPORT_SRC = Path(__file__).resolve().parents[1] / "src" / "report"
PASSING_NETWORK_DIR = REPORT_SRC / "passing_network"
if str(REPORT_SRC) not in sys.path:
    sys.path.insert(0, str(REPORT_SRC))
if str(PASSING_NETWORK_DIR) not in sys.path:
    sys.path.insert(0, str(PASSING_NETWORK_DIR))

import xg_race  # noqa: E402


def write_race_csv(root: Path) -> Path:
    path = root / "input" / "events" / "match-event-data.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\n"
        "1,10.00,1,9,50.0,30.0,,,,shot,0\n"
        "1,44.00,2,7,40.0,30.0,,,,shot,0\n"
        "2,45.00,1,9,50.0,30.0,,,,shot,1\n"
        "2,46.30,2,7,40.0,30.0,,,,shot,0\n",
        encoding="utf-8",
    )
    return path


def write_half_video_stubs(root: Path) -> None:
    video_dir = root / "input" / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)
    (video_dir / "match-上半场.mp4").write_bytes(b"")
    (video_dir / "match-下半场.mp4").write_bytes(b"")


def test_video_half_lengths_shift_second_half_and_halftime(tmp_path, monkeypatch):
    csv_path = write_race_csv(tmp_path)
    write_half_video_stubs(tmp_path)
    race = xg_race.load_race_input(csv_path)
    assert race.halftime == pytest.approx(45.0)
    assert race.match_end == pytest.approx(46.30)

    durations = {"上半场": 47 * 60 + 27.0, "下半场": 52 * 60 + 36.0}
    monkeypatch.setattr(
        xg_race,
        "video_duration_seconds",
        lambda path: next(value for marker, value in durations.items() if marker in path.name),
    )

    assert xg_race.apply_video_half_timeline(race, tmp_path) is True
    assert race.halftime == pytest.approx(47.27)
    assert race.match_end == pytest.approx(100.03)
    assert [moment.time for moment in race.moments] == pytest.approx([10.0, 44.0, 47.27, 48.57])


def test_video_timeline_skips_combined_match_split(tmp_path, monkeypatch):
    csv_path = write_race_csv(tmp_path)
    write_half_video_stubs(tmp_path)
    race = xg_race.load_race_input(csv_path)
    monkeypatch.setattr(xg_race, "video_duration_seconds", lambda path: 2900.0)
    assert xg_race.apply_video_half_timeline(race, tmp_path, split_at=20.0) is False
    assert race.halftime == pytest.approx(45.0)
    assert race.match_end == pytest.approx(46.30)


def test_video_timeline_without_videos_keeps_csv_clock(tmp_path):
    csv_path = write_race_csv(tmp_path)
    race = xg_race.load_race_input(csv_path)
    assert xg_race.apply_video_half_timeline(race, tmp_path) is False
    assert race.halftime == pytest.approx(45.0)
    assert race.match_end == pytest.approx(46.30)
    assert [moment.time for moment in race.moments] == pytest.approx([10.0, 44.0, 45.0, 46.30])
