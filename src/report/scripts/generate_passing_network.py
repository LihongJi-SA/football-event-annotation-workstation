"""Regenerate every passing-network artifact from the raw match event CSV.

Run with ``--root`` pointing at the match folder that contains ``input/`` and
``output/``::

    python scripts/generate_passing_network.py --root /path/to/match
    python scripts/generate_passing_network.py --root /path/to/match --events input/events/match.csv
    python scripts/generate_passing_network.py --root /path/to/match --out-dir output/passing_network
    python scripts/generate_passing_network.py --root /path/to/match --dry-run

The input is the raw event CSV - the newest CSV in ``<root>/input/events``
unless ``--events`` is given, so a newly copied match file is picked up
without a path. The first step is ``scripts/apply_xg_scores.py``, which scores
the shots in ``--shots`` (default ``<root>/input/shots/shot.json``) and writes
``<root>/output/<events_stem>-with-xg.csv``. Every later step reads that scored
file, because its ``xg``/``score`` columns feed the player xG totals and the xT
surface.

Steps, in order. Network, matrix, heatmap and pass-map artifacts go to
``--out-dir``; the match-level figures (``xT_<team>.png``, ``xg_race.png``,
the ``xg_vs_xt_in`` / ``xt_in_vs_xt_out`` scatters
and ``formation_<team>.png``) go to ``--match-stats-dir``:

0. ``apply_xg_scores.py`` - the xG-scored CSV
   ``output/<events_stem>-with-xg.csv`` (the only file written outside
   ``--out-dir``); penalties get the fixed xG, open-play shots the model's.
1. Pooled xT surface - fitted in memory once from the scored CSV and written
   to a temporary file (never to the output folder); every later xT step
   receives it via ``--surface`` instead of refitting.
2. Independent steps, run in parallel (up to four child processes):
   * ``build_xthreat.py`` - the per-team surface figures ``xT_<team>.png``
     in the match-stats folder;
   * ``run_passing_network.py`` - the pass-count matrix plus the pass-count
     and xT period networks;
   * ``xt_accumulation.py`` - one run for the report teams writes their
     per-team xT/xG CSVs in ``--out-dir`` and both the ``xg_vs_xt_in`` and
     ``xt_in_vs_xt_out`` scatter figures in the match-stats folder;
   * ``xg_race.py`` - the cumulative xG race ``xg_race.png`` with goals
     marked and penalty goals starred;
   * ``eigenvector_importance.py`` - the out pass-count centrality CSVs;
   * ``pass_maps.py`` - the per-player combined pass figures in
     ``<team>_passmap/`` (xT-coloured pass arrows over the softened
     pass-density heatmap, for passes given out and received) and the
     per-player dribble maps in ``<team>_dribbles/`` (xT-coloured arrows
     with start/end markers), run with ``--min-passes 1`` so every player
     with at least one pass in a direction gets that figure;
   * ``formation.py`` - the per-team formation figures
     ``formation_<team>.png`` in the match-stats folder, drawn from the
     ``formation`` section of ``input/config.json``.
3. ``match_analysis.py`` - the shot, progression and player-position figures
   in the match-stats folder (``shots_<team>.png`` and
   ``goal_shots_<team>.png``,
   ``progression_zones3/9_<team>.png``, ``progression_linebreaks{4,3,2}_<team>.png``,
   ``progression_all_<team>.png``, ``progression_high_xt_starts_<team>.png``,
   ``player_importance_<team>.png`` and ``player_xt_<team>.png``), drawn
   from the scored CSV, the pooled xT surface and the accumulation and
   eigenvector CSVs from step 2.
4. ``build_match_report_tex.py`` - the match report written to
   ``<root>/output/report/report.tex`` with its ASCII-named
   ``<root>/output/report/figs/`` copies, and the Overleaf upload
   ``<root>/output/report/report_overleaf.zip`` holding ``report.tex``,
   ``figs/`` and ``latexmkrc`` when it exists. It reads the artifacts and
   the scored CSV built above.

Every script that draws per-team outputs limits them to the report teams
(``report_focus_teams()``: the ``report.focus_team`` config or
``FOOTBALL_REPORT_FOCUS_TEAM``), so a single-team report skips the other
team's fits, CSVs and figures.

The period windows, figure size/dpi and output folder come from the
``passing_network`` section of ``<root>/input/config.json``; the tile grid and
epoch count come from its ``xthreat`` section.
"""

import argparse
import os
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "passing_network"
SCRIPTS_DIR = REPO_ROOT / "scripts"
sys.path.insert(0, str(REPO_ROOT))
import workspace  # noqa: E402 - shared workspace resolver

Command = List[str]


def _resolve(path: Path) -> Path:
    """Relative paths are resolved against the match workspace (--root)."""
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else workspace.resolve(path)


def _find_events(value: Path) -> Path:
    """Resolve ``--events``, else take the newest CSV in ``input/events``.

    A dropped-in match file is the newest one, so it wins without a path; every
    candidate is listed so the choice is visible, and ``--events`` overrides.
    """
    if value is not None:
        path = _resolve(value)
        if not path.is_file():
            raise SystemExit(f"Event CSV not found: {path}")
        return path
    events_dir = workspace.path("input", "events")
    candidates = sorted(
        (
            path
            for path in events_dir.iterdir()
            if path.is_file() and path.suffix.lower() == ".csv"
        ),
        key=lambda path: (path.stat().st_mtime_ns, path.name),
        reverse=True,
    )
    if not candidates:
        raise SystemExit(f"No event CSV in {events_dir}; pass one with --events.")
    chosen = candidates[0]
    if len(candidates) > 1:
        print(f"Event CSVs in {events_dir} (newest first, the first is used):")
        for index, path in enumerate(candidates):
            mark = "*" if index == 0 else " "
            print(f"  {mark} {path.name}")
    return chosen.resolve()


_PRINT_LOCK = threading.Lock()


def _child_environment() -> dict:
    # UTF-8 output so a child printing a Chinese path (the event CSV name) is
    # readable instead of mojibake in the console codepage.
    return {
        **os.environ,
        "PYTHONIOENCODING": "utf-8",
        "PYTHONUNBUFFERED": "1",
    }


def _creationflags() -> int:
    if os.name != "nt":
        return 0
    return int(getattr(subprocess, "CREATE_NO_WINDOW", 0)) | int(
        getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    )


def _run(command: Sequence[str], dry_run: bool) -> None:
    printable = " ".join(str(part) for part in command)
    print(f"\n$ {printable}", flush=True)
    if dry_run:
        return
    completed = subprocess.run(
        list(command),
        cwd=str(SRC_DIR),
        env=_child_environment(),
        creationflags=_creationflags(),
    )
    if completed.returncode != 0:
        script = Path(command[1]).name
        raise SystemExit(
            f"{script} failed with exit code {completed.returncode}; "
            "earlier artifacts are already written."
        )


def _run_one(label: str, command: Sequence[str]) -> Tuple[Sequence[str], int]:
    printable = " ".join(str(part) for part in command)
    with _PRINT_LOCK:
        print(f"\n== {label} ==", flush=True)
        print(f"$ {printable}", flush=True)
    process = subprocess.Popen(
        list(command),
        cwd=str(SRC_DIR),
        env=_child_environment(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=_creationflags(),
    )
    stream = process.stdout
    if stream is not None:
        for raw_line in iter(stream.readline, b""):
            text = raw_line.decode("utf-8", errors="replace")
            with _PRINT_LOCK:
                print(text, end="", flush=True)
        stream.close()
    return command, process.wait()


def _run_parallel(steps: Sequence[Tuple[str, Command]], dry_run: bool) -> None:
    if dry_run:
        for label, command in steps:
            print(f"\n== {label} ==")
            _run(command, True)
        return
    if not steps:
        return
    workers = max(1, min(len(steps), 4, os.cpu_count() or 1))
    failures: List[Tuple[str, int]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [
            executor.submit(_run_one, label, command)
            for label, command in steps
        ]
        for future in as_completed(futures):
            command, returncode = future.result()
            if returncode != 0:
                failures.append((Path(command[1]).name, returncode))
    if failures:
        script, returncode = sorted(failures)[0]
        raise SystemExit(
            f"{script} failed with exit code {returncode}; "
            "earlier artifacts are already written."
        )


def _command_paths(out_dir: Path, match_stats_dir: Path, report_dir: Path):
    return {
        "python": sys.executable,
        "root_args": ["--root", str(workspace.root())],
        "report_tex": report_dir / "report.tex",
        "report_zip": report_dir / "report_overleaf.zip",
        "network": str(SRC_DIR / "run_passing_network.py"),
        "accumulation": str(SRC_DIR / "xt_accumulation.py"),
        "xthreat": str(SRC_DIR / "build_xthreat.py"),
        "xg_race": str(SRC_DIR / "xg_race.py"),
        "eigenvector": str(SRC_DIR / "eigenvector_importance.py"),
        "pass_maps": str(SRC_DIR / "pass_maps.py"),
        "formation": str(SRC_DIR / "formation.py"),
        "analysis": str(SRC_DIR / "match_analysis.py"),
        "report_builder": str(SCRIPTS_DIR / "build_match_report_tex.py"),
        "accumulation_csv": str(out_dir / "xt_accumulation.csv"),
        "importance_csv": str(out_dir / "eigenvector_importance.csv"),
    }


def _parallel_commands(
    out_dir: Path,
    match_stats_dir: Path,
    csv_path: Path,
    surface_path: Path,
    team_ids: Sequence[str],
    epochs: int,
    focus_teams: Sequence[str] = (),
    report_dir: Path | None = None,
) -> List[Tuple[str, Command]]:
    """Independent commands that run after the pooled surface is fitted."""
    if report_dir is None:
        report_dir = workspace.path("output", "report")
    paths = _command_paths(out_dir, match_stats_dir, report_dir)
    python = paths["python"]
    root_args = paths["root_args"]

    steps: List[Tuple[str, Command]] = [
        (
            "xT surface figures",
            [
                python, paths["xthreat"], *root_args,
                "--csv", str(csv_path),
                "--out-dir", str(match_stats_dir),
                "--epochs", str(epochs),
                "--include-dribbles",
            ],
        ),
        (
            "passing networks (pass count and xT)",
            [
                python, paths["network"], *root_args,
                "--csv", str(csv_path),
                "--out-dir", str(out_dir),
                "--surface", str(surface_path),
                "--epochs", str(epochs),
                "--include-dribbles",
            ],
        ),
    ]

    accumulation_command = [
        python, paths["accumulation"], *root_args,
        "--csv", str(csv_path),
        "--surface", str(surface_path),
        "--out", paths["accumulation_csv"],
        "--figure-dir", str(match_stats_dir),
        "--include-dribbles",
        "--figure-type", "all",
    ]
    for team_id in team_ids:
        accumulation_command.extend(["--figure-team", str(team_id)])
    steps.append(
        ("xT accumulation and scatter figures", accumulation_command)
    )

    race_command = [
        python, paths["xg_race"], *root_args,
        "--csv", str(csv_path),
        "--out", str(match_stats_dir / "xg_race.png"),
    ]
    if len(focus_teams) == 1:
        from config import team_slug

        focus = focus_teams[0]
        race_command = [
            python, paths["xg_race"], *root_args,
            "--csv", str(csv_path),
            "--out", str(match_stats_dir / f"xg_race_{team_slug(focus)}.png"),
            "--team", focus,
        ]
    steps.append(("xG race", race_command))
    steps.append(
        (
            "eigenvector importance",
            [
                python, paths["eigenvector"], *root_args,
                "--csv", str(csv_path),
                "--out", paths["importance_csv"],
            ],
        )
    )
    steps.append(
        (
            "player pass maps",
            [
                python, paths["pass_maps"], *root_args,
                "--csv", str(csv_path),
                "--surface", str(surface_path),
                "--epochs", str(epochs),
                "--out-dir", str(out_dir),
                "--min-passes", "1",
            ],
        )
    )
    steps.append(
        (
            "team formations",
            [
                python, paths["formation"], *root_args,
                "--out-dir", str(match_stats_dir),
            ],
        )
    )
    return steps


def _sequential_commands(
    out_dir: Path,
    match_stats_dir: Path,
    csv_path: Path,
    surface_path: Path,
    epochs: int,
    report_dir: Path | None = None,
) -> List[Tuple[str, Command]]:
    """Commands that depend on the parallel stage's artifacts."""
    if report_dir is None:
        report_dir = workspace.path("output", "report")
    paths = _command_paths(out_dir, match_stats_dir, report_dir)
    python = paths["python"]
    root_args = paths["root_args"]
    return [
        (
            "shot, progression and player-position analysis figures",
            [
                python, paths["analysis"], *root_args,
                "--csv", str(csv_path),
                "--surface", str(surface_path),
                "--epochs", str(epochs),
                "--out-dir", str(match_stats_dir),
                "--artifacts", str(out_dir),
            ],
        ),
        (
            "match report (.tex, figs/ and Overleaf zip)",
            [
                python, paths["report_builder"], *root_args,
                "--events", str(csv_path),
                "--artifacts", str(out_dir),
                "--match-stats", str(match_stats_dir),
                "--out", str(paths["report_tex"]),
                "--zip", str(paths["report_zip"]),
            ],
        ),
    ]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=None,
        help="match workspace containing input/ and output/ "
        "(default: FOOTBALL_ROOT or the root key of <repo>/templates/config.json)",
    )
    parser.add_argument(
        "--events",
        type=Path,
        default=None,
        help="Raw event CSV (default: the newest CSV in <root>/input/events).",
    )
    parser.add_argument(
        "--shots",
        type=Path,
        default=None,
        help="shot.json scored into the xG column (default: <root>/input/shots/shot.json).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Folder for the network, matrix, heatmap and pass-map artifacts "
        "(default: <root>/output/passing_network).",
    )
    parser.add_argument(
        "--match-stats-dir",
        type=Path,
        default=None,
        help="Folder for the match-level figures (xT surfaces, xG race, "
        "scatters, formations; default: <root>/output/match_stats).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="xT value-iteration epochs (default: input/config.json, xthreat section).",
    )
    parser.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="Folder for report.tex, figs/ and report_overleaf.zip "
        "(default: <root>/output/report).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands without running anything.",
    )
    args = parser.parse_args()
    workspace.configure(args.root)

    events_path = _find_events(args.events)
    shots_path = (
        _resolve(args.shots)
        if args.shots is not None
        else workspace.path("input", "shots", "shot.json")
    )
    if not shots_path.is_file():
        raise SystemExit(f"Shot file not found: {shots_path}")
    scored_path = workspace.path("output", f"{events_path.stem}-with-xg.csv")
    out_dir = (
        _resolve(args.out_dir)
        if args.out_dir is not None
        else workspace.path("output", "passing_network")
    )
    match_stats_dir = (
        _resolve(args.match_stats_dir)
        if args.match_stats_dir is not None
        else workspace.path("output", "match_stats")
    )
    report_dir = (
        _resolve(args.report_dir)
        if args.report_dir is not None
        else workspace.path("output", "report")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    match_stats_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    (match_stats_dir / "possession_chart.png").unlink(missing_ok=True)

    sys.path.insert(0, str(SRC_DIR))
    from build_xthreat import fit_surface  # noqa: E402 - needs SRC_DIR on path
    from config import EPOCHS, report_focus_teams  # noqa: E402
    from csv_adapter import load_event_data, load_xthreat_events  # noqa: E402

    epochs = args.epochs if args.epochs is not None else EPOCHS

    print(f"Event CSV : {events_path}")
    print(f"xG model  : {shots_path}")
    print(f"Scored CSV: {scored_path}")
    print(f"Output dir: {out_dir}")
    print(f"Match stats: {match_stats_dir}")
    print(f"Epochs    : {epochs}")

    print("\n== xG scoring (apply_xg_scores.py) ==")
    _run(
        [
            sys.executable,
            str(SCRIPTS_DIR / "apply_xg_scores.py"),
            "--root", str(workspace.root()),
            "--shots", str(shots_path),
            "--events", str(events_path),
            "--output", str(scored_path),
        ],
        args.dry_run,
    )

    events = load_event_data(scored_path if not args.dry_run else events_path)
    team_ids = list(events.team_ids)
    focus_teams = list(report_focus_teams())
    focus = {str(team).strip() for team in focus_teams}
    report_team_ids = [team_id for team_id in team_ids if team_id in focus]
    if not report_team_ids:
        report_team_ids = team_ids
    print(f"Passes    : {len(events.passes)} used by the adapter")
    print(f"Teams     : {', '.join(team_ids)}")
    print(f"Report teams: {', '.join(report_team_ids)}")

    with tempfile.TemporaryDirectory(prefix="passing_network_") as tmp:
        temp_dir = Path(tmp)
        surface_path = temp_dir / "xthreat_surface.csv"

        # xT steps reuse the saved pooled surface instead of refitting it.
        print(
            "\nFitting the pooled xT surface from the scored CSV "
            f"({epochs} epochs, passes + dribbles) ..."
        )
        if args.dry_run:
            print(f"  (would write a temporary surface to {surface_path})")
        else:
            xthreat_events = load_xthreat_events(scored_path)
            _model, surface = fit_surface(
                xthreat_events, epochs, include_dribbles=True, verbose=False
            )
            import numpy as np

            np.savetxt(surface_path, surface, delimiter=",", fmt="%.10f")
            print(f"  temporary surface: {surface_path}")

        _run_parallel(
            _parallel_commands(
                out_dir, match_stats_dir, scored_path, surface_path,
                report_team_ids, epochs, focus_teams, report_dir,
            ),
            args.dry_run,
        )
        for label, command in _sequential_commands(
            out_dir, match_stats_dir, scored_path, surface_path,
            epochs, report_dir,
        ):
            print(f"\n== {label} ==")
            _run(command, args.dry_run)

    print("\nDone.")
    print(f"  xG scores       : {scored_path}")
    print(f"  surface figures : {match_stats_dir}/xT_<team>.png")
    print(f"  networks        : {out_dir}/<team>_passing_network_*.png")
    print(f"  matrices        : {out_dir}/<team>_passing_matrix.png")
    print(f"  xT accumulation : {out_dir}/xt_accumulation_<team>.csv")
    print(f"  scatter figures : {match_stats_dir}/xg_vs_xt_in_<team>.png, "
          f"xt_in_vs_xt_out_<team>.png")
    print(f"  xG race         : {match_stats_dir}/xg_race.png")
    print(f"  importance      : {out_dir}/eigenvector_importance_pass_<team>.csv")
    print(f"  pass maps       : {out_dir}/<team>_passmap/*.png")
    print(f"  formations      : {match_stats_dir}/formation_<team>.png")
    report_tex = report_dir / "report.tex"
    report_zip = report_dir / "report_overleaf.zip"
    print(f"  report          : {report_tex} (figures in {report_tex.parent / 'figs'})")
    print(f"  Overleaf zip    : {report_zip}")
    print("  <team> is the name from the team_names section of "
          "input/config.json (team<id> when unset).")


if __name__ == "__main__":
    main()
