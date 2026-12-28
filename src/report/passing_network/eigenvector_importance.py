"""Rank players by eigenvector centrality in each team's out pass-count network.

Examples (run from ``src/passing_network/``):

    python eigenvector_importance.py --root /path/to/match
    python eigenvector_importance.py --root /path/to/match --csv /path/to/match/output/match-with-xg.csv
    python eigenvector_importance.py --root /path/to/match --out /path/to/match/output/passing_network/importance.csv

For each team the whole-match pass-count matrix ``A`` is built: ``A[i, j]`` is
the number of passes player ``i`` made to player ``j`` (self-passes would sit on
the diagonal and are excluded). The importance is the **eigenvector
centrality** of that matrix in the out direction: the leading eigenvector
``x`` of ``A x = lambda x``, scaled so each team's values sum to 1. Row ``i``
holds the passes player ``i`` made, so a player's score is the
pass-count-weighted sum of the scores of the players he passes to - the
eigenvector generalisation of "passes made" (the row sums that size the nodes
in the passing-network figure). The leading eigenvalue ``lambda`` is reported
per team.

The list is written as one CSV per team, ``<stem>_pass_<team>.csv``, next to
``--out`` (default base ``output/passing_network/eigenvector_importance.csv``,
so ``eigenvector_importance_pass_<team>.csv`` for each configured team name;
``team<id>`` is used when a team has no name). Columns are
``team, player, received, passed, eigenvector``: ``passed`` is the out pass
count, ``received`` the in pass count and ``eigenvector`` the centrality share
(sums to 1 within the team, rows ordered by it). Players who never pass still
appear with centrality 0, since they can receive the ball and are nodes of
the network.

The leader of a team is the player whose passes reach the most important
recipients, weighted by how often he finds them - not simply the player with
the most passes. Passes made and received are printed with the list so the
centrality can be read against the raw counts.
"""

import argparse
import csv
import sys
from pathlib import Path
from typing import List, Tuple

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import workspace  # noqa: E402 - shared workspace resolver

# Read --root (FOOTBALL_ROOT / templates/config.json) before config is imported, so
# the config file is loaded from the match workspace.
workspace.set_root_from_argv()

import numpy as np

from config import report_focus_teams, team_label, team_slug
from csv_adapter import find_event_csv, load_event_data
from passing_model import TeamPassingNetwork

Entry = Tuple[str, int, int, float]  # player, passes made, passes received, share


def out_eigenvector_centrality(matrix: np.ndarray) -> Tuple[np.ndarray, float]:
    """Leading eigenvector of a non-negative pass-count matrix and its eigenvalue.

    The Perron root (largest real eigenvalue of a non-negative matrix) is
    selected; its eigenvector is made non-negative, then scaled to sum to 1.
    """
    if matrix.size == 0 or float(matrix.sum()) <= 0.0:
        raise ValueError("The pass-count matrix has no passes.")
    values, vectors = np.linalg.eig(matrix)
    index = int(np.argmax(values.real))
    eigenvalue = float(values[index].real)
    vector = np.abs(np.real(vectors[:, index]))
    total = float(vector.sum())
    if total <= 0.0:
        raise ValueError("The leading eigenvector is not non-negative.")
    return vector / total, eigenvalue


def team_importance(
    network: TeamPassingNetwork,
) -> Tuple[List[Entry], float]:
    """Out-eigenvector centrality of one team's whole-match pass network."""
    matrix = network.whole_match_matrix({"pass_count": 1.0, "xT": 0.0})
    np.fill_diagonal(matrix, 0.0)
    share, eigenvalue = out_eigenvector_centrality(matrix)
    passes_made = matrix.sum(axis=1)
    passes_received = matrix.sum(axis=0)
    for pass_event in network.passes:
        if pass_event.destination_player:
            continue
        origin = network.index.get(pass_event.origin_player)
        if origin is not None:
            passes_made[origin] += 1.0

    entries: List[Entry] = [
        (
            player,
            int(round(passes_made[index])),
            int(round(passes_received[index])),
            float(share[index]),
        )
        for index, player in enumerate(network.players)
    ]
    entries.sort(key=lambda entry: (-entry[3], -entry[1], entry[0]))
    return entries, eigenvalue


def _save_team(entries: List[Entry], team_id: str, base_path: Path) -> Path:
    team_path = base_path.with_name(
        f"{base_path.stem}_pass_{team_slug(team_id)}{base_path.suffix}"
    )
    team_path.parent.mkdir(parents=True, exist_ok=True)
    with open(team_path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["team", "player", "received", "passed", "eigenvector"]
        )
        for player, passed, received, value in entries:
            writer.writerow(
                [team_id, player, received, passed, f"{value:.6f}"]
            )
    return team_path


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
        help="Event CSV path (default: the single CSV in <root>/input/events).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output CSV base name (default: "
        "<root>/output/passing_network/eigenvector_importance.csv); one "
        "<stem>_pass_<team>.csv is written per team.",
    )
    args = parser.parse_args()
    if args.root is not None:
        workspace.set_root(args.root)

    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv is not None
        else find_event_csv(workspace.path("input", "events"))
    )
    events = load_event_data(csv_path)

    print(f"CSV: {csv_path}")
    print(
        f"Passes: {len(events.passes)} used, "
        f"{events.skipped_passes} skipped by the adapter"
    )

    out_path = (
        args.out.expanduser().resolve()
        if args.out is not None
        else workspace.path(
            "output", "passing_network", "eigenvector_importance.csv"
        )
    )
    focus = {str(team).strip() for team in report_focus_teams()}
    draw_teams = [
        team_id for team_id in events.team_ids if not focus or team_id in focus
    ] or list(events.team_ids)
    for team_id in draw_teams:
        network = TeamPassingNetwork(events, team_id)
        entries, eigenvalue = team_importance(network)

        print(
            f"\n{team_label(team_id)} | eigenvector centrality of out pass "
            f"counts | principal eigenvalue {eigenvalue:.4f}"
        )
        print(f"  {'player':>6}  {'pass':>4}  {'recv':>4}  {'eig':>8}")
        for player, passed, received, value in entries:
            print(
                f"  {player:>6}  {passed:>4}  {received:>4}  {value:>8.4f}"
            )

        team_path = _save_team(entries, team_id, out_path)
        print(f"  saved: {team_path}")


if __name__ == "__main__":
    main()
