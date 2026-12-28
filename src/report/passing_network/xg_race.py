"""Draw the match's cumulative xG race from the event CSV.

Examples (run from ``src/passing_network/``):

    python xg_race.py --root /path/to/match
    python xg_race.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv
    python xg_race.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv \
        --out /path/to/match/output/match_stats/xg_race.png

Every shot and penalty row adds its ``xg`` cell to its team's running total, so
each team's line is a step curve over the match clock that only moves when it
shoots. A goal (the row's ``score`` flag) is marked on the line with a gold
circle; a goal that came from a penalty is marked with a gold square, so the
fixed 0.75 xG it adds is never mistaken for open play. Each goal's match clock
is written beside its mark, clear of both step lines, and a dashed line drops
to the x axis. The figure is written as a single PNG (default
``output/match_stats/xg_race.png``), with the scoreline in the title.

Rows without a time or a team are skipped (and counted in the printout). When
the ``xg`` cell is blank the fallback matches the xT adapter: a scored shot is
worth 1.0 and an un-scored one 0.0, while a penalty is worth ``PENALTY_XG``
(0.75, the value ``scripts/apply_xg_scores.py`` writes). The CSV is expected to
be the xG-scored one; with no ``--csv`` the scored copy of the single
``input/events`` CSV is used when it exists.

The source CSV's ``time`` column is the match clock, so the second half keeps
counting up from 45. When the match folder has the first- and second-half
videos under ``input/videos/``, the real timeline is used instead: the first
half runs to its video's actual length (45 minutes plus stoppage time), that
real second-half start is drawn as the half-time line, second-half rows are
shifted by the first half's stoppage time, and the clock runs to the end of the
second-half video. Without usable videos it falls back to the first
second-half row's time and the last row's time.
"""

import argparse
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import workspace  # noqa: E402 - shared workspace resolver

# Read --root (FOOTBALL_ROOT / templates/config.json) before config is imported, so
# the config file is loaded from the match workspace.
workspace.set_root_from_argv()

from config import match_split, team_label
from csv_adapter import find_event_csv, read_event_rows
from i18n import tr
from visualization import draw_xg_race

PENALTY_XG = 0.75
SCORED_FLAG = 0.5
SECOND_HALF_ANCHOR_SECONDS = 45.0 * 60.0
VIDEO_SUFFIXES = (".mp4", ".mov", ".mkv", ".avi", ".m4v")
FIRST_HALF_VIDEO_MARKERS = (
    "上半场",
    "上半",
    "first_half",
    "first half",
    "first-half",
    "1st_half",
    "1st half",
    "1st-half",
)
SECOND_HALF_VIDEO_MARKERS = (
    "下半场",
    "下半",
    "second_half",
    "second half",
    "second-half",
    "2nd_half",
    "2nd half",
    "2nd-half",
)


@dataclass
class ShotMoment:
    """One shot or penalty attempt, as the race chart consumes it."""

    time: float
    team: str
    xg: float
    scored: bool
    penalty: bool
    half: str = ""


@dataclass
class RaceInput:
    """Everything the race needs from one event CSV."""

    csv_path: Path
    moments: List[ShotMoment] = field(default_factory=list)
    teams: List[str] = field(default_factory=list)
    match_end: float = 0.0
    halftime: Optional[float] = None
    has_xg_column: bool = False
    skipped: int = 0
    second_half: Optional[str] = None
    max_by_half: Dict[str, float] = field(default_factory=dict)


def _clock_to_seconds(value: float) -> float:
    """Match clock ``MM.SS`` as elapsed seconds (``45.30`` -> 45 min 30 s)."""
    minutes = int(value)
    return minutes * 60.0 + (value - minutes) * 100.0


def _seconds_to_clock(seconds: float) -> float:
    """Elapsed seconds as the CSV's ``MM.SS`` clock."""
    minutes = int(seconds // 60.0)
    remainder = seconds - minutes * 60.0
    return round(minutes + remainder / 100.0, 4)


def discover_half_videos(root: Path) -> Dict[int, Path]:
    """Map half (1/2) to its video file from the match folder."""
    root = Path(root)
    if not root.is_dir():
        return {}
    direct = sorted(
        path
        for path in root.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    if len(direct) == 1:
        return {1: direct[0]}
    if direct:
        return {}
    video_dir = root / "input" / "videos"
    if not video_dir.is_dir():
        return {}
    candidates = sorted(
        path
        for path in video_dir.iterdir()
        if path.is_file() and path.suffix.lower() in VIDEO_SUFFIXES
    )
    if len(candidates) == 1:
        return {1: candidates[0]}
    if not candidates:
        return {}
    first_half = [
        path
        for path in candidates
        if any(marker in path.name.casefold() for marker in FIRST_HALF_VIDEO_MARKERS)
    ]
    second_half = [
        path
        for path in candidates
        if path not in first_half
        and any(marker in path.name.casefold() for marker in SECOND_HALF_VIDEO_MARKERS)
    ]
    if len(first_half) == 1 and len(second_half) == 1:
        return {1: first_half[0], 2: second_half[0]}
    if not first_half and not second_half and len(candidates) == 2:
        return {1: candidates[0], 2: candidates[1]}
    if len(first_half) == 1:
        return {1: first_half[0]}
    return {}


def video_duration_seconds(path: Path) -> Optional[float]:
    """Container duration of a video in seconds, or ``None`` when unreadable."""
    try:
        import av

        with av.open(str(path)) as container:
            if container.duration and container.duration > 0:
                return float(container.duration) / av.time_base
            for stream in container.streams.video:
                if stream.duration is not None and stream.time_base is not None:
                    duration = float(stream.duration * stream.time_base)
                    if duration > 0:
                        return duration
    except Exception:
        pass
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        creationflags = 0
        if sys.platform == "win32":
            creationflags = int(getattr(subprocess, "CREATE_NO_WINDOW", 0))
        completed = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=nw=1:nk=1",
                str(path),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            creationflags=creationflags,
        )
        if completed.returncode == 0:
            duration = float(completed.stdout.strip())
            if duration > 0:
                return duration
    except Exception:
        pass
    return None


def apply_video_half_timeline(
    race: RaceInput,
    root: Optional[Path] = None,
    split_at: Optional[float] = None,
) -> bool:
    """Put the race on the real match timeline from the half videos.

    The first-half video length fixes the actual half-time (45 minutes plus
    first-half stoppage); second-half moments move by that stoppage and the
    match end reaches the end of the second-half video. Combined multi-match
    CSVs (an active ``split_at``) keep their own timeline.
    """
    if split_at is not None and 0.0 < split_at < race.match_end:
        return False
    try:
        match_root = Path(root) if root is not None else workspace.root()
    except SystemExit:
        return False
    videos = discover_half_videos(match_root)
    if 1 not in videos:
        return False
    first_duration = video_duration_seconds(videos[1])
    if first_duration is None or first_duration <= 0.0:
        return False
    second_duration = (
        video_duration_seconds(videos[2]) if 2 in videos else None
    )
    halftime_seconds = max(SECOND_HALF_ANCHOR_SECONDS, first_duration)
    stoppage_seconds = halftime_seconds - SECOND_HALF_ANCHOR_SECONDS

    if stoppage_seconds > 0.0 and race.second_half is not None:
        for moment in race.moments:
            if moment.half == race.second_half:
                moment.time = _seconds_to_clock(
                    _clock_to_seconds(moment.time) + stoppage_seconds
                )
        race.moments.sort(key=lambda moment: moment.time)

    end_seconds = halftime_seconds
    if second_duration is not None and second_duration > 0.0:
        end_seconds += second_duration
    for half, latest in race.max_by_half.items():
        seconds = _clock_to_seconds(latest)
        if race.second_half is not None and half == race.second_half:
            seconds += stoppage_seconds
        end_seconds = max(end_seconds, seconds)

    race.halftime = _seconds_to_clock(halftime_seconds)
    race.match_end = _seconds_to_clock(end_seconds)
    if not 0.0 < race.halftime < race.match_end:
        race.halftime = None
    return True


def _to_float(value) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _text(row: Dict[str, str], key: str) -> str:
    return (row.get(key) or "").strip()


def _default_csv() -> Path:
    """The xG-scored copy of the input CSV when the pipeline already wrote it."""
    raw = find_event_csv(workspace.path("input", "events"))
    scored = workspace.path("output", f"{raw.stem}-with-xg.csv")
    return scored if scored.is_file() else raw


def load_race_input(
    csv_path: Path, focus_teams: Optional[Sequence[str]] = None
) -> RaceInput:
    """Read the shot/penalty rows, the match end and the half-time boundary.

    ``focus_teams`` limits the curves and shot moments to those team ids while
    still taking the match clock and half-time boundary from every row.
    """
    rows = list(read_event_rows(csv_path))
    if not rows:
        raise SystemExit(f"Event CSV is empty: {csv_path}")

    race = RaceInput(
        csv_path=csv_path,
        has_xg_column=any("xg" == key.lower() for key in rows[0]),
    )

    times = []
    halves: Dict[str, List[float]] = {}
    teams = set()
    for row in rows:
        team = _text(row, "team")
        if team:
            teams.add(team)
        minute = _to_float(row.get("time"))
        if minute is None:
            continue
        times.append(minute)
        half = _text(row, "half")
        if half:
            halves.setdefault(half, []).append(minute)
            race.max_by_half[half] = max(
                minute, race.max_by_half.get(half, minute)
            )

    focus = {str(team) for team in focus_teams} if focus_teams else None
    race.teams = sorted(teams)
    if focus is not None:
        race.teams = [team for team in race.teams if team in focus]
    race.match_end = max(times) if times else 0.0
    if len(halves) >= 2:
        second_half = sorted(halves)[1]
        race.second_half = second_half
        race.halftime = min(halves[second_half])
        if not 0.0 < race.halftime < race.match_end:
            race.halftime = None

    for row in rows:
        event = _text(row, "event").lower()
        if event not in ("shot", "penalty"):
            continue
        team = _text(row, "team")
        minute = _to_float(row.get("time"))
        if not team or minute is None:
            if focus is None or team in race.teams:
                race.skipped += 1
            continue
        if team not in race.teams:
            continue
        scored = (_to_float(row.get("score")) or 0.0) > SCORED_FLAG
        xg = _to_float(row.get("xg"))
        if xg is None:
            if event == "penalty":
                xg = PENALTY_XG
            else:
                xg = 1.0 if scored else 0.0
        race.moments.append(
            ShotMoment(
                time=max(0.0, minute),
                team=team,
                xg=max(0.0, xg),
                scored=scored,
                penalty=event == "penalty",
                half=_text(row, "half"),
            )
        )

    # Stable sort: shots at the same minute keep their CSV order.
    race.moments.sort(key=lambda moment: moment.time)
    return race


def build_race(
    race: RaceInput,
) -> Tuple[
    Dict[str, List[Tuple[float, float]]],
    List[Tuple[float, float, str, bool]],
    Dict[str, int],
]:
    """Cumulative points per team, the goal marks and the scoreline."""
    curves: Dict[str, List[Tuple[float, float]]] = {
        team: [(0.0, 0.0)] for team in race.teams
    }
    goals: List[Tuple[float, float, str, bool]] = []
    scores: Dict[str, int] = {team: 0 for team in race.teams}

    for moment in race.moments:
        if moment.team not in curves:
            continue
        total = curves[moment.team][-1][1] + moment.xg
        curves[moment.team].append((moment.time, total))
        if moment.scored:
            goals.append((moment.time, total, moment.team, moment.penalty))
            scores[moment.team] += 1

    # The lines stay flat to the final whistle, even after the last shot.
    for points in curves.values():
        if points[-1][0] < race.match_end:
            points.append((race.match_end, points[-1][1]))
    return curves, goals, scores


def _clock(minute: float) -> str:
    """Match clock as ``MM:SS`` (``76.46`` -> ``76:46``)."""
    minutes = int(minute)
    seconds = int(round((minute - minutes) * 100.0))
    if seconds >= 60:  # a clock like 76.60 is not a valid MM.SS value
        minutes += 1
        seconds -= 60
    return f"{minutes:02d}:{seconds:02d}"


def _default_title(race: RaceInput, scores: Dict[str, int]) -> str:
    if len(race.teams) == 2:
        first, second = race.teams
        scoreline = (
            f"{team_label(first)} {scores[first]}-{scores[second]} "
            f"{team_label(second)}"
        )
        return tr(f"预期进球走势 | {scoreline}", f"xG race | {scoreline}")
    if len(race.teams) == 1:
        only = team_label(race.teams[0])
        return tr(f"预期进球走势 | {only}", f"xG race | {only}")
    return tr("预期进球走势", "xG race")


def _print_summary(
    race: RaceInput,
    curves: Dict[str, List[Tuple[float, float]]],
    goals: Sequence[Tuple[float, float, str, bool]],
    scores: Dict[str, int],
) -> None:
    print(f"Match end : {race.match_end:.2f} min")
    if race.halftime is not None:
        print(f"Half-time : {race.halftime:.2f} min")
    print(
        f"Shots     : {len(race.moments)} "
        f"({sum(1 for m in race.moments if m.penalty)} penalties)"
        + (f", {race.skipped} skipped (missing team/time)" if race.skipped else "")
    )
    if not race.has_xg_column:
        print(
            "WARNING: the CSV has no 'xg' column, so goals count 1.0 and "
            "misses 0.0 instead of a real xG."
        )

    for team in race.teams:
        team_moments = [m for m in race.moments if m.team == team]
        penalties = sum(1 for m in team_moments if m.penalty and m.scored)
        total = curves[team][-1][1]
        goals_word = "goal" if scores[team] == 1 else "goals"
        shots_word = "shot" if len(team_moments) == 1 else "shots"
        print(
            f"\n{team_label(team)}: {len(team_moments)} {shots_word}, "
            f"{scores[team]} {goals_word} ({penalties} penalty), "
            f"{total:.2f} xG"
        )
        for minute, value, goal_team, is_penalty in goals:
            if goal_team != team:
                continue
            label = "penalty goal" if is_penalty else "goal"
            print(
                f"  {_clock(minute):>6}  {label:<12} total xG {value:.2f}"
            )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Match workspace holding input/ and output/ (or set FOOTBALL_ROOT / templates/config.json).",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Event CSV (default: the xG-scored copy of the single CSV in "
        "input/events when it exists, else that CSV).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG (default: <root>/output/match_stats/xg_race.png).",
    )
    parser.add_argument(
        "--title", default=None, help="Figure title (default: the scoreline)."
    )
    parser.add_argument(
        "--team",
        action="append",
        default=None,
        help="Limit the race to this team id (repeatable); default: every team.",
    )
    parser.add_argument(
        "--split-at",
        type=float,
        default=None,
        help="Raw event-clock minute where a second match starts; draws a "
        "boundary line and restarts its time axis from 00:00 (default: "
        "report.match_split in input/config.json).",
    )
    parser.add_argument(
        "--dpi", type=int, default=300, help="Figure dpi (default: 300)."
    )
    args = parser.parse_args()
    if args.root is not None:
        workspace.set_root(args.root)

    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv is not None
        else _default_csv().resolve()
    )
    race = load_race_input(csv_path, args.team)
    split_at = args.split_at if args.split_at is not None else match_split()
    apply_video_half_timeline(race, workspace.root(), split_at)
    if not race.moments:
        raise SystemExit(f"No shot or penalty rows in {csv_path}.")

    print(f"CSV: {csv_path}")
    curves, goals, scores = build_race(race)
    _print_summary(race, curves, goals, scores)

    out_path = (
        args.out.expanduser().resolve()
        if args.out is not None
        else workspace.path("output", "match_stats", "xg_race.png")
    )
    title = args.title if args.title is not None else _default_title(race, scores)
    drew = draw_xg_race(
        curves,
        goals,
        out_path,
        {"dpi": args.dpi},
        title=title,
        halftime=race.halftime,
        match_end=race.match_end,
        split_at=split_at,
    )
    if not drew:
        raise SystemExit("Nothing to draw: no teams in the CSV.")
    print(f"\nSaved figure: {out_path}")


if __name__ == "__main__":
    main()
