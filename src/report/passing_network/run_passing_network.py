"""Build team passing networks directly from the match event CSV.

Examples (run from ``src/passing_network/``):

    python run_passing_network.py
    python run_passing_network.py --edge-attribute xT
    python run_passing_network.py --start 45 --end 93.56

The CLI discovers the event CSV in the configured ``input/events`` folder
(the filename is not fixed), reads the ``passing_network`` section of
``<root>/input/config.json`` (creating that section with defaults when the file
is missing), and writes, for both teams:

* ``<team>_passing_matrix.png`` - the whole-match pass-count matrix over
  every player of the team, drawn as a table figure (``<team>`` is the name
  configured in the ``team_names`` section of ``input/config.json``, or
  ``team<id>`` when it has none);
* ``<team>_passing_network_<period>_<attribute>_<mode>.png`` - one figure
  per configured target period, where ``<period>`` is the entry's ``name``
  (``first_half``) or its ``<start>-<end>`` window when it has none,
  ``<attribute>`` is ``pass_count`` or ``xthreat`` and ``<mode>`` is ``out``
  (nodes at the average pass start point) or ``in`` (nodes at the average
  receiving point).

``target_period`` may hold one window or a list of windows; a list draws one
set of figures per entry, and an entry naming a team (``{"team1": {...}}``)
draws only that team, so a team can appear in several entries.

Both edge attributes are computed by default, so each team gets a pass-count
and an xT network. The xT surface is fitted from the event CSV itself (both
teams pooled, ``xthreat`` section's epoch count, passes and dribbles as
transitions); no surface file is needed.
``--edge-attribute`` (repeatable) draws only the listed networks.

No matrix is written as CSV. The target-period matrix is not saved either;
only its figure is.
"""

import argparse
import copy
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

_SRC_DIR = Path(__file__).resolve().parents[1]
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import workspace  # noqa: E402 - shared workspace resolver

# Read --root (FOOTBALL_ROOT / templates/config.json) before config is imported, so
# the config file is loaded from the match workspace.
workspace.set_root_from_argv()

import numpy as np

from build_xthreat import fit_surface
from config import EPOCHS, report_focus_teams, team_label, team_slug
from csv_adapter import find_event_csv, load_event_data, load_xthreat_events
from i18n import tr
from passing_model import (
    TeamPassingNetwork,
    edge_label,
    edge_slug,
    normalize_edge_attribute,
)
from visualization import (
    DEFAULT_NODE_COLOR,
    DEFAULT_NODE_COLORS,
    NODE_POSITION_ALIASES,
    NODE_POSITIONS,
    draw_pass_matrix,
    draw_period_network,
)

CONFIG_NAME = "config.json"
SECTION = "passing_network"
# Drawn when --edge-attribute lists nothing: one network per attribute.
DEFAULT_ATTRIBUTES = ("pass_count", "xT")

DEFAULT_CONFIG: Dict[str, Any] = {
    "events_dir": "events",
    "target_period": {"default": {"start": 0.0, "end": 45.0}},
    "output_dir": "../output/passing_network",
    "visualization": {
        "figsize": [20.0, 13.2],
        "dpi": 300,
        "show_labels": True,
    },
}


def _merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_config(config_path: Path) -> Dict[str, Any]:
    """The ``passing_network`` section, merged over the defaults.

    A missing file is created with that section only. A file that holds the
    keys at the top level (the old standalone config) is read as the section.
    """
    if not config_path.exists():
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(
            json.dumps({SECTION: DEFAULT_CONFIG}, indent=2, ensure_ascii=False)
            + "\n",
            encoding="utf-8",
        )
        print(f"Wrote default config: {config_path}")
    data = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a JSON object: {config_path}")
    section = data.get(SECTION, data)
    if not isinstance(section, dict):
        raise ValueError(
            f"Config {config_path}: '{SECTION}' must be a JSON object."
        )
    return _merge(DEFAULT_CONFIG, section)


def _resolve(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _inside_workspace(path: Path) -> bool:
    try:
        path.resolve().relative_to(workspace.root().resolve())
        return True
    except ValueError:
        return False


def _normalize_node_position(value: Any) -> str:
    """Map an accepted spelling to ``out`` or ``in``."""
    text = str(value).strip().lower()
    text = NODE_POSITION_ALIASES.get(text, text)
    if text not in NODE_POSITIONS:
        raise SystemExit(
            "'node_position' must be 'out' or 'in', "
            f"got {value!r}."
        )
    return text


def _parse_edge_attribute(value: Any) -> Dict[str, float]:
    """Accept a config dict, a JSON string, or a shorthand string."""
    if isinstance(value, dict):
        return normalize_edge_attribute(value)
    text = str(value).strip()
    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise SystemExit(f"Invalid edge_attribute JSON: {value}") from exc
        return normalize_edge_attribute(parsed)
    return normalize_edge_attribute(text)


def _period_entries(period_config: Any) -> List[Dict[str, Any]]:
    """Normalize ``target_period`` to a list of period entries.

    A single mapping (the old one-window config) is read as a one-item list;
    a list holds one entry per figure set. Each entry names the team(s) it
    applies to, so a flat list can hold several windows for one team::

        [{"team1": {"start": 0.0, "end": 63.1}},
         {"team1": {"start": 78.0, "end": 89.1}},
         {"team2": {"start": 0.0, "end": 45.0}}]

    That list draws three networks. An entry may also hold several teams, a
    flat ``{"start": ..., "end": ...}`` (every team), a ``"default"`` window
    (every team without its own) and a ``"name"`` used in the figure
    filename and log output.
    """
    entries = period_config if isinstance(period_config, list) else [period_config]
    if not entries:
        raise SystemExit("'target_period' is empty: add at least one window.")
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise SystemExit(
                "'target_period' entries must be JSON objects, got "
                f"{entry!r} (entry {index + 1})."
            )
    return entries


def _entry_teams(
    period_config: Dict[str, Any], team_ids: Sequence[str]
) -> List[str]:
    """The teams one ``target_period`` entry draws.

    An entry that names teams (``"team<id>"`` keys) applies only to those
    teams — that is what lets a flat list set several windows for one team.
    An entry with no team key (a flat ``start``/``end`` or only ``"default"``)
    applies to every team.
    """
    named = [team for team in team_ids if f"team{team}" in period_config]
    return named or list(team_ids)


def _period_for_team(period_config: Any, team_id: str) -> Tuple[float, float]:
    """Resolve the ``[start, end)`` window configured for one team.

    An entry accepts either a mapping keyed by ``team<id>`` with an optional
    ``"default"`` fallback::

        {"team1": {"start": 0.0, "end": 45.0},
         "team2": {"start": 45.0, "end": 93.56},
         "default": {"start": 0.0, "end": 45.0}}

    or a single ``{"start": ..., "end": ...}`` applied to every team.
    """
    if not isinstance(period_config, dict):
        raise SystemExit("'target_period' must be a JSON object.")

    if "start" in period_config or "end" in period_config:
        entry: Any = period_config
    else:
        entry = period_config.get(f"team{team_id}")
        if entry is None:
            entry = period_config.get("default")
        if entry is None:
            raise SystemExit(
                f"'target_period' has no entry for team {team_id}: add "
                f'"team{team_id}" or a "default" entry.'
            )

    if not isinstance(entry, dict) or "start" not in entry or "end" not in entry:
        raise SystemExit(
            f"target_period entry for team {team_id} needs 'start' and 'end', "
            f"got: {entry!r}"
        )

    start = float(entry["start"])
    end = float(entry["end"])
    if start > end:
        raise SystemExit(
            f"Team {team_id}: target period start ({start}) is after end ({end})."
        )
    return start, end


def _period_slug(name: str, start: float, end: float) -> str:
    """Filename segment for a window: its configured name, else its times."""
    slug = re.sub(r"[^\w.-]+", "_", str(name)).strip("_")
    return slug or f"{start:.2f}-{end:.2f}"


def _team_color(team_id: str) -> str:
    """The team's node colour, used as its matrix header/diagonal colour."""
    return DEFAULT_NODE_COLORS.get(str(team_id), DEFAULT_NODE_COLOR)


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
        "--config",
        type=Path,
        default=None,
        help="Shared config path (default: <root>/input/config.json; "
        "the `passing_network` section is used).",
    )
    parser.add_argument(
        "--events-dir",
        type=Path,
        default=None,
        help="Override the folder searched for the single event CSV.",
    )
    parser.add_argument(
        "--csv", type=Path, default=None, help="Use this CSV instead of discovery."
    )
    parser.add_argument(
        "--start",
        type=float,
        default=None,
        help="Override the target period start; given with --end, a single "
        "window replaces the configured target_period list.",
    )
    parser.add_argument(
        "--end",
        type=float,
        default=None,
        help="Override the target period end; see --start.",
    )
    parser.add_argument(
        "--edge-attribute",
        action="append",
        default=None,
        metavar="ATTRIBUTE",
        help='Draw only this network (repeatable): "pass_count" or "xT", or a '
        'JSON weight dict such as \'{"pass_count": 1, "xT": 1}\'. Default: '
        'both, one figure each.',
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="xT value-iteration epochs when fitting the surface (default: "
        "the xthreat section of input/config.json).",
    )
    parser.add_argument(
        "--surface",
        type=Path,
        default=None,
        help="Pooled xT surface CSV written by generate_passing_network.py "
        "(default: fit the surface here from the event CSV).",
    )
    parser.add_argument(
        "--include-dribbles",
        action="store_true",
        default=True,
        help="Use dribbles as ball-movement transitions when fitting the xT "
        "surface (default: on).",
    )
    parser.add_argument(
        "--no-dribbles",
        action="store_false",
        dest="include_dribbles",
        help="Fit the xT surface from passes only.",
    )
    parser.add_argument(
        "--node-position",
        default=None,
        metavar="{out,in}",
        help="'out' (default): nodes at the player's average pass start point, "
        "sized by what they gave; 'in': nodes at the average point where they "
        "received a pass, sized by what they received. The mode is part of "
        "every figure filename. 'outgoing', 'incoming', 'origin' and "
        "'receive' are accepted as aliases.",
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="Override output_dir."
    )
    args = parser.parse_args()
    if args.root is not None:
        workspace.set_root(args.root)

    config_path = (
        args.config.expanduser().resolve()
        if args.config is not None
        else workspace.config_path()
    )
    config = load_config(config_path)
    config_dir = config_path.parent

    if args.events_dir is not None:
        events_dir = args.events_dir.expanduser().resolve()
    else:
        raw_events = str(config["events_dir"])
        events_dir = _resolve(raw_events, config_dir)
        if not events_dir.is_dir() and not Path(raw_events).is_absolute():
            alternative = workspace.path("input", raw_events)
            if alternative.is_dir():
                events_dir = alternative.resolve()
    csv_path = (
        args.csv.expanduser().resolve()
        if args.csv is not None
        else find_event_csv(events_dir)
    )
    if args.out_dir is not None:
        out_dir = args.out_dir.expanduser().resolve()
    else:
        raw_output = str(config["output_dir"])
        candidate = _resolve(raw_output, config_dir)
        if not _inside_workspace(candidate):
            fallback = _resolve(raw_output, workspace.path("input"))
            candidate = (
                fallback
                if _inside_workspace(fallback)
                else workspace.path("output", "passing_network")
            )
        out_dir = candidate

    attribute_weights = (
        [_parse_edge_attribute(value) for value in args.edge_attribute]
        if args.edge_attribute
        else [normalize_edge_attribute(name) for name in DEFAULT_ATTRIBUTES]
    )
    epochs = args.epochs if args.epochs is not None else EPOCHS

    visualization = dict(config["visualization"])
    node_position = _normalize_node_position(
        args.node_position
        if args.node_position is not None
        else visualization.get("node_position", "outgoing")
    )
    visualization["node_position"] = node_position

    events = load_event_data(csv_path)

    print(f"Event folder: {events_dir}")
    print(f"CSV: {csv_path}")
    print(
        "Teams: " + ", ".join(team_label(team_id) for team_id in events.team_ids)
    )
    print(
        f"Whole match: 0.00-{events.match_end:.2f} min, "
        f"{len(events.passes)} passes used, "
        f"{events.skipped_passes} skipped by the adapter"
    )
    print(
        "Edge attribute: "
        + ", ".join(edge_label(weights) for weights in attribute_weights)
    )
    print(f"Node position: {node_position}")
    print(f"Output directory: {out_dir}")

    # xT edges need a surface; reuse the saved pooled one when supplied.
    xthreat_surface: Optional[np.ndarray] = None
    if any(weights["xT"] > 0 for weights in attribute_weights):
        if args.surface is not None:
            surface_path = args.surface.expanduser().resolve()
            xthreat_surface = np.atleast_1d(
                np.loadtxt(surface_path, delimiter=",")
            ).astype(float)
            print(f"\nxT surface: {surface_path}")
        else:
            print(
                f"\nFitting the pooled xT surface from the CSV "
                f"({epochs} epochs, dribbles "
                f"{'on' if args.include_dribbles else 'off'}) ..."
            )
            _, xthreat_surface = fit_surface(
                load_xthreat_events(csv_path),
                epochs,
                include_dribbles=args.include_dribbles,
                verbose=False,
            )

    period_configs = _period_entries(config.get("target_period", {}))
    known_keys = {f"team{team_id}" for team_id in events.team_ids}
    reserved_keys = {"name", "default", "start", "end"}
    for index, period_config in enumerate(period_configs):
        unknown = [
            key
            for key in period_config
            if key not in reserved_keys and key not in known_keys
        ]
        if unknown:
            raise SystemExit(
                f"'target_period' entry {index + 1} has unknown keys "
                f"{unknown}; use team keys {sorted(known_keys)} (or "
                f"{sorted(reserved_keys)})."
            )
    if args.start is not None and args.end is not None:
        # A complete window on the command line replaces every configured
        # entry, so no two periods can collapse onto one filename.
        if len(period_configs) > 1:
            print(
                "--start/--end replace the configured periods: "
                "one window is drawn."
            )
        period_configs = [{"start": args.start, "end": args.end}]

    focus = {str(team).strip() for team in report_focus_teams()}
    draw_teams = [
        team_id for team_id in events.team_ids if not focus or team_id in focus
    ] or list(events.team_ids)
    for team_id in draw_teams:
        network = TeamPassingNetwork(
            events, team_id, xthreat_surface=xthreat_surface
        )

        print(
            f"\n{team_label(team_id)}: "
            f"{len(network.players)} players, {len(network.passes)} passes"
        )
        print(f"  players: {', '.join(network.players)}")

        # The pass-count matrix covers the whole match, so it is drawn once
        # per team, whatever periods and attributes run.
        matrix_drawn = False
        for weights in attribute_weights:
            label = edge_label(weights)
            whole_matrix = network.whole_match_matrix(weights)
            print(
                f"  whole-match matrix ({label}): "
                f"{whole_matrix.shape[0]}x{whole_matrix.shape[1]} "
                f"(sum {whole_matrix.sum():.4f})"
            )
            # Only pass counts make a matrix figure; xT has no matrix.
            if weights["xT"] == 0.0 and not matrix_drawn:
                matrix_drawn = True
                matrix_path = (
                    out_dir / f"{team_slug(team_id)}_passing_matrix.png"
                )
                if draw_pass_matrix(
                    np.rint(whole_matrix).astype(int),
                    network.players,
                    matrix_path,
                    visualization,
                    color=_team_color(team_id),
                    title=(
                        f"{team_label(team_id)} | {tr('传球次数', 'Pass count')} | "
                        f"{tr('全场', 'Full match')} "
                        f"0.00-{events.match_end:.2f} {tr('分钟', 'min')}"
                    ),
                ):
                    print(f"  passing matrix figure: {matrix_path}")

        # Resolve every window before drawing so a bad config writes nothing.
        periods: List[Tuple[str, str, float, float]] = []
        for period_config in period_configs:
            if team_id not in _entry_teams(period_config, events.team_ids):
                continue
            start, end = _period_for_team(period_config, team_id)
            if args.start is not None:
                start = args.start
            if args.end is not None:
                end = args.end
            if start > end:
                raise SystemExit(
                    f"Team {team_id}: target period start ({start}) is after "
                    f"end ({end})."
                )
            # A CLI window no longer matches the name, so label it by times.
            period_name = (
                ""
                if args.start is not None or args.end is not None
                else str(period_config.get("name", "")).strip()
            )
            period_label = _period_slug(period_name, start, end)
            if any(label == period_label for _, label, _, _ in periods):
                raise SystemExit(
                    f"Team {team_id}: two target periods both resolve to "
                    f"'{period_label}': give them different names or windows."
                )
            periods.append((period_name, period_label, start, end))

        for period_name, period_label, start, end in periods:
            print(
                f"  target period: [{start:.2f}, {end:.2f})"
                f"{f' ({period_name})' if period_name else ''}"
            )
            if end - start <= 15.0 + 1e-9:
                print(
                    f"  target period ({period_label}): "
                    f"{end - start:.1f} min <= 15 min, skipped."
                )
                continue

            for weights in attribute_weights:
                label = edge_label(weights)
                attribute_slug = edge_slug(weights)

                period_network = network.period_network(start, end, weights)
                if not period_network.players:
                    print(
                        f"  target period ({label}): no passes, nothing to "
                        "visualize."
                    )
                    continue

                print(
                    f"  period network ({label}): "
                    f"{len(period_network.players)} players, "
                    f"{period_network.total_passes} passes"
                )

                png_path = (
                    out_dir
                    / (
                        f"{team_slug(team_id)}_passing_network_{period_label}_"
                        f"{attribute_slug}_{node_position}.png"
                    )
                )
                if draw_period_network(period_network, png_path, visualization):
                    print(f"  figure: {png_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
