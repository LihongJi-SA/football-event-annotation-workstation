#!/usr/bin/env python3
"""Build ``<root>/output/report/report.tex`` (and its ``figs``) from the match artifacts.

Run with ``--root`` pointing at the match folder that contains input/ and
output/::

    uv run scripts/build_match_report_tex.py --root /path/to/match
    uv run scripts/build_match_report_tex.py --root /path/to/match --events output/match-with-xg.csv
    uv run scripts/build_match_report_tex.py --root /path/to/match --out output/report/report.tex

The report layout is the one this module encodes: the sections, tables and
figures it lists, with no captions; the only prose is one short explanatory
paragraph under each of the three player-performance sections (3.1, 3.2, 3.3),
which shares the page with the sub-subsection that follows it. Match stats are
read from the scored event
CSV, the tables from ``eigenvector_importance_pass_<team>.csv`` and
``xt_accumulation_<team>.csv``, and the figures from the artifact folder of
``scripts/generate_passing_network.py`` (default ``<root>/output/passing_network``),
with the match-level figures in ``<root>/output/match_stats``. A missing figure stops
the build rather than writing a broken link. The appendix's 57-keypoint pitch
template is drawn here too (matplotlib + mplsoccer, from
``src/eagle/utils/pitch.py``) instead of being copied from a checked-in PNG.

The content is laid out as Markdown (headings, bold row labels, pipe tables,
HTML image rows) and converted in memory to LaTeX, so no Markdown report file
is written. The LaTeX scaffolding is ctexart with the pitch-green palette,
coloured section rules, running headers and page numbers.

Figures are copied into an ASCII-only folder beside the .tex (default
``<root>/output/report/figs``). XeLaTeX can read Chinese file names on some
systems but not reliably everywhere, and a self-contained folder lets the .tex
be uploaded to Overleaf next to its images. A sibling ``latexmkrc`` makes
latexmk/Overleaf pick
XeLaTeX. Every build also writes ``<out stem>_overleaf.zip`` —
``report.tex``, ``latexmkrc`` and ``figs/`` — ready to upload to Overleaf.

The document must be compiled with XeLaTeX (ctex rules out pdfLaTeX), twice so
the table of contents, last-page reference and TikZ cover are stable::

    cd <root>/output/report && xelatex -interaction=nonstopmode report.tex
    cd <root>/output/report && xelatex -interaction=nonstopmode report.tex
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import re
import shutil
import sys
import tempfile
import zipfile
from datetime import date
from html.parser import HTMLParser
from pathlib import Path

try:  # Pillow is installed with matplotlib; plain copies without it.
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "passing_network"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(REPO_ROOT))

import workspace  # noqa: E402 - shared workspace resolver

# Read --root (or the inherited FOOTBALL_ROOT) before config is imported, so
# the config file is loaded from the match workspace.
workspace.set_root_from_argv()

from config import (  # noqa: E402
    CONFIG_PATH,
    TEAM_NAMES,
    load_section,
    match_split,
    match_time,
    report_focus_teams,
    report_min_actions,
    team_label,
    team_slug,
)
from csv_adapter import find_event_csv, load_event_data  # noqa: E402
from i18n import is_chinese, tr  # noqa: E402
from match_analysis import shot_area_stats  # noqa: E402

PAGE_BREAK = '<div style="page-break-before: always;"></div>'


def default_target() -> Path:
    return workspace.path("output", "report", "report.tex")


def default_artifact_dir() -> Path:
    return workspace.path("output", "passing_network")


def default_match_stats_dir() -> Path:
    return workspace.path("output", "match_stats")


def _resolve(path: Path) -> Path:
    """Relative paths are resolved against the match workspace (--root)."""
    path = path.expanduser()
    return path.resolve() if path.is_absolute() else workspace.resolve(path)

PREAMBLE = r"""% !TeX program = xelatex
% !TEX TS-program = xelatex
% ============================================================
% 比赛分析报告 —— 由 scripts/build_match_report_tex.py 从比赛数据生成
% 编译方式：XeLaTeX，编译两次。Overleaf 上把 Menu -> Compiler 设为
% XeLaTeX（或保留同目录的 latexmkrc，它会自动选择 XeLaTeX）。
% 中文字体使用 ctex 自带的 fandol 字体集，TeX Live 与 Overleaf 都内置，
% 不需要本机安装 Windows/macOS 中文字体。
% ============================================================
\documentclass[12pt,a4paper,fontset=fandol]{ctexart}

% ---------------- 页面与基础设置 ----------------
\usepackage[a4paper,top=2.8cm,bottom=2.8cm,left=2.6cm,right=2.6cm]{geometry}
\usepackage{xcolor}
\usepackage{tikz}
\usetikzlibrary{calc}
\usepackage{booktabs}
\usepackage{array}
\usepackage{longtable}
\usepackage{tabularx}
\usepackage{colortbl}
\usepackage{enumitem}
\usepackage{titlesec}
\usepackage{fancyhdr}
\usepackage{hyperref}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{graphicx}
\usepackage{multirow}
\usepackage{lastpage}
\usepackage{subcaption}
\usepackage[export]{adjustbox}

% ---------------- 中文字体 ----------------
% fontset=fandol（见 \documentclass）使用 TeX Live 自带的 Fandol 字体，
% 本地与 Overleaf 一致，不依赖系统中文字体。

% ---------------- 配色 ----------------
\definecolor{pitchgreen}{RGB}{27,94,52}
\definecolor{pitchgreendark}{RGB}{15,60,32}
\definecolor{accentgold}{RGB}{198,161,91}
\definecolor{tablehead}{RGB}{27,94,52}
\definecolor{rowlight}{RGB}{240,245,240}
\definecolor{textgray}{RGB}{60,60,60}

% ---------------- 标题格式 ----------------
\titleformat{\section}
  {\normalfont\Large\bfseries\color{pitchgreendark}}
  {\thesection}{0.6em}{}[{\color{accentgold}\titlerule[1pt]}]
\titleformat{\subsection}
  {\normalfont\large\bfseries\color{pitchgreen}}
  {\thesubsection}{0.5em}{}
\titleformat{\subsubsection}
  {\normalfont\normalsize\bfseries\color{pitchgreendark}}
  {\thesubsubsection}{0.5em}{}

% ---------------- 目录标题 ----------------
\renewcommand{\contentsname}{@@CONTENTS_NAME@@}

% ---------------- 页眉页脚 ----------------
\setlength{\headheight}{27pt}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{accentgold}\leaders\hrule height \headrulewidth\hfill}}
\fancyhead[L]{\small\color{textgray}@@RUNNING_HEADER@@}
\fancyhead[R]{\small\color{textgray}\leftmark}
\fancyfoot[C]{\small\color{textgray} \thepage\ / \pageref{LastPage}}

% ---------------- 超链接 ----------------
\hypersetup{
  colorlinks=true,
  linkcolor=pitchgreendark,
  citecolor=pitchgreendark,
  urlcolor=pitchgreendark,
  pdftitle={@@PDF_TITLE@@},
  pdfauthor={},
  bookmarksopen=true
}

% ---------------- 常用表格列类型 ----------------
\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{C}[1]{>{\centering\arraybackslash}p{#1}}
% Appendix figure columns: one content-sized player column (measured at build
% time) + 4 pt gap + 2*4 pt between the three figure columns = 12 pt, so the
% three figure columns share the remaining text width equally.
\newlength{\playercolwidth}
\newlength{\mdnatwidth}
\newcolumntype{G}{p{\dimexpr(\linewidth-\playercolwidth-12pt)/3\relax}}

% 表头行样式命令
\newcommand{\tablehdr}{\color{white}\bfseries}
% 附录球员列信息：比表格 \small 小 0.5 pt
\makeatletter
\newcommand{\playermetafont}{%
  \fontsize{\dimexpr\f@size pt-0.5pt\relax}%
           {\dimexpr\f@size pt+1.0pt\relax}\selectfont}
\makeatother

% longtable 上下留白收紧
\setlength{\LTpre}{0pt}
\setlength{\LTpost}{0pt}

\begin{document}

% ================================================================
%                              封面
% ================================================================
\begin{titlepage}
\thispagestyle{empty}
\begin{tikzpicture}[remember picture, overlay]
  % 背景整体色块
  \fill[pitchgreendark] (current page.south west) rectangle (current page.north east);
  % 顶部装饰条
  \fill[accentgold] ($(current page.north west)+(0,-3.2cm)$) rectangle ($(current page.north east)+(0,-3.35cm)$);
  \fill[accentgold] ($(current page.south west)+(0,3.2cm)$) rectangle ($(current page.south east)+(0,3.35cm)$);

  % 场地边线装饰（简化足球场示意）
  \begin{scope}[shift={(current page.center)}, xshift=0cm, yshift=0cm]
    \draw[white!85!black, line width=1.2pt, opacity=0.35]
        (-4.6,-3.1) rectangle (4.6,3.1);
    \draw[white!85!black, line width=1.2pt, opacity=0.35] (0,-3.1) -- (0,3.1);
    \draw[white!85!black, line width=1.2pt, opacity=0.35] (0,0) circle (1.15);
    \draw[white!85!black, line width=1.2pt, opacity=0.35] (-4.6,-1.4) rectangle (-3.4,1.4);
    \draw[white!85!black, line width=1.2pt, opacity=0.35] (4.6,-1.4) rectangle (3.4,1.4);
    \draw[white!85!black, line width=1.2pt, opacity=0.35] (-4.6,-0.6) rectangle (-4.0,0.6);
    \draw[white!85!black, line width=1.2pt, opacity=0.35] (4.6,-0.6) rectangle (4.0,0.6);
    \fill[white!85!black, opacity=0.35] (0,0) circle (0.035);
  \end{scope}

  % 标题文字区
  \node[align=center, text width=15.5cm] at ($(current page.center)+(0,7.15cm)$) {
    \color{white}\fontsize{30}{36}\selectfont\bfseries @@COVER_TITLE@@
  };
  \node[align=center, text width=15.5cm] at ($(current page.center)+(0,5.05cm)$) {
    \color{white}\fontsize{22}{26}\selectfont\bfseries @@COVER_SUBTITLE@@
  };

  % 副标题说明框
  \node[align=left, text width=11cm] at ($(current page.center)+(0,-6.55cm)$) {
    \color{white!90!black}\fontsize{11}{15}\selectfont
    \begin{tabular}{@{}ll@{}}
      \textcolor{accentgold}{\bfseries @@LABEL_TIME@@} & @@MATCH_TIME@@ \\[6pt]
      \textcolor{accentgold}{\bfseries @@LABEL_SCORE@@} & @@SCORE@@ \\[6pt]
      \textcolor{accentgold}{\bfseries @@LABEL_AUTHOR@@} & @@AUTHOR@@ \\[6pt]
      \textcolor{accentgold}{\bfseries @@LABEL_DATE@@} & @@COVER_DATE@@ \\
    \end{tabular}
  };
\end{tikzpicture}
\end{titlepage}

\clearpage
\pagenumbering{roman}
\tableofcontents
\clearpage
\pagenumbering{arabic}
"""


# ---------------------------------------------------------------- text
def tex_escape(text: str) -> str:
    """Escape the characters that are special in LaTeX text mode."""
    table = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(table.get(ch, ch) for ch in text)


def inline(text: str) -> str:
    """Markdown inline text -> LaTeX: ``**bold**``, en dashes, middle dots."""
    escaped = tex_escape(text.strip())
    escaped = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", escaped)
    escaped = escaped.replace("·", r"\textperiodcentered{}")
    escaped = escaped.replace("—", r"\textemdash{}")
    escaped = escaped.replace("–", "--")
    escaped = re.sub(r"(?<=\d)-(?=\d)", "--", escaped)
    return escaped.strip()


def _header_cell(cell: str, alignment: str) -> str:
    """A table header cell; ``<br>`` stacks the parts on two lines."""
    parts = cell.split("<br>")
    if len(parts) == 1:
        return r"{\tablehdr " + inline(cell) + "}"
    align = alignment if alignment in "lcr" else "c"
    stacked = r" \\ ".join(inline(part) for part in parts)
    return r"{\tablehdr " + rf"\shortstack[{align}]{{{stacked}}}" + "}"


def running_header_marker(title: str) -> str:
    """Markdown marker that switches the running header to ``title``."""
    return f"<!-- header: {title} -->"


_PERIOD_LABEL = re.compile(r"\d+(?:\.\d+)?-\d+(?:\.\d+)?\s*(?:min|分钟)")
_NAMED_PERIOD_LABEL = re.compile(r"第[一二三四五六七八九十\d]+轮")


def is_period_label(text: str) -> bool:
    """True for a period row heading: a minute window or a named round."""
    label = text.strip()
    return bool(
        _PERIOD_LABEL.fullmatch(label)
        or _NAMED_PERIOD_LABEL.fullmatch(label)
    )


# ------------------------------------------------------------- content
# Set by ``build`` from its arguments; the content helpers below read them.
ARTIFACT_DIR: Path
MATCH_STATS_DIR: Path
REPORT_DIR: Path
EVENTS_PATH: Path


def read_rows(path: Path):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def rel(target: Path) -> str:
    """Path from the report's folder, with forward slashes for Markdown."""
    return Path(os.path.relpath(target, REPORT_DIR)).as_posix()


def image(src, width, alt: str, folder: Path | None = None) -> str:
    """One ``<img>`` block; ``src`` is a name under ``folder`` or a full path.

    ``width="100%"`` in the attribute is what the converter reads (full text
    width, or a share of it when the image sits in a table cell); the CSS
    declaration sizes it the same way in an HTML preview. ``folder`` defaults
    to the artifact folder; the match-level figures live in the match-stats
    folder instead, and the self-drawn pitch template passes a full path.
    """
    target = Path(src) if isinstance(src, Path) else Path(folder or ARTIFACT_DIR) / src
    if not target.is_file():
        raise SystemExit(f"Missing figure: {target}")
    return (
        f'<img src="{rel(target)}" style="width:100%" width="{width}" '
        f'alt="{alt}">'
    )


def stats_image(src: str, width, alt: str) -> str:
    """A match-level figure from the match-stats folder."""
    return image(src, width, alt, folder=MATCH_STATS_DIR)


# ---------------------------------------------------------------- stats
def _scored(row: dict[str, str]) -> bool:
    """The per-event ``score`` flag: 1 when the event succeeded."""
    return (row.get("score") or "").strip() in ("1", "1.0")


def match_stats(events_path: Path):
    stats = {
        team: {
            "goals": 0,
            "pen_goals": 0,
            "shots": 0,
            "penalties": 0,
            "xg": 0.0,
            "crosses": 0,
            "cross_success": 0,
            "corners": 0,
        }
        for team in ("1", "2")
    }
    recorded_passes = {"1": 0, "2": 0}
    rows = read_rows(events_path)
    for row in rows:
        team = (row.get("team") or "").strip()
        event = (row.get("event") or "").strip().lower()
        if team not in stats:
            continue
        if event in ("pass", "cross"):
            recorded_passes[team] += 1
        if event == "cross":
            stats[team]["crosses"] += 1
            if _scored(row):
                stats[team]["cross_success"] += 1
        elif event == "corner":
            stats[team]["corners"] += 1
        if event in ("shot", "penalty"):
            stats[team]["xg"] += float(row.get("xg") or 0.0)
            if event == "shot":
                stats[team]["shots"] += 1
            else:
                stats[team]["penalties"] += 1
            if _scored(row):
                stats[team]["goals"] += 1
                if event == "penalty":
                    stats[team]["pen_goals"] += 1

    usable = {"1": 0, "2": 0}
    for played_pass in load_event_data(events_path).passes:
        usable[played_pass.team_id] += 1
    return stats, recorded_passes, usable


def stats_table(
    teams: list[str],
    names: dict[str, str],
    stats: dict,
    recorded: dict[str, int],
    usable: dict[str, int],
) -> str:
    """Section 1.1's metric table."""
    if len(teams) == 1:
        team = teams[0]
        name = names[team]
        info = stats[team]
        return "\n".join(
            [
                f"| {tr('指标', 'Metric')} | {name} |",
                "| :---: | ---: |",
                f"| {tr('进球（点球）', 'Goals (penalties)')} | **{info['goals']}** ({info['pen_goals']}) |",
                f"| {tr('射门次数', 'Shots')} | {info['shots']} |",
                f"| {tr('预期进球', 'Expected goals (xG)')} | {info['xg']:.2f} |",
                f"| {tr('传中次数（成功）', 'Crosses (successful)')} | **{info['crosses']}** ({info['cross_success']}) |",
                f"| {tr('角球次数', 'Corners')} | {info['corners']} |",
                f"| {tr('传球次数', 'Passes')} | {recorded[team]} |",
                f"| {tr('可用传球次数（预期威胁模型）', 'Usable passes (xT model)')} | {usable[team]} |",
            ]
        )
    one, two = stats["1"], stats["2"]
    name1, name2 = names["1"], names["2"]
    return "\n".join(
        [
            f"| {name1} | {tr('指标', 'Metric')} | {name2} |",
            "| ---: | :---: | ---: |",
            f"| **{one['goals']}** ({one['pen_goals']}) | {tr('进球（点球）', 'Goals (penalties)')} | **{two['goals']}** ({two['pen_goals']}) |",
            f"| {one['shots']} | {tr('射门次数', 'Shots')} | {two['shots']} |",
            f"| {one['xg']:.2f} | {tr('预期进球', 'Expected goals (xG)')} | {two['xg']:.2f} |",
            f"| **{one['crosses']}** ({one['cross_success']}) | {tr('传中次数（成功）', 'Crosses (successful)')} | **{two['crosses']}** ({two['cross_success']}) |",
            f"| {one['corners']} | {tr('角球次数', 'Corners')} | {two['corners']} |",
            f"| {recorded['1']} | {tr('传球次数', 'Passes')} | {recorded['2']} |",
            f"| {usable['1']} | {tr('可用传球次数（预期威胁模型）', 'Usable passes (xT model)')} | {usable['2']} |",
        ]
    )


# ------------------------------------------------------- player positions
# The lineups in the ``formation`` section of input/config.json give every
# listed player a role (without the drawing-only aliases being resolved), so
# a player number in a table can carry the position it was configured with.
_FORMATION_ROLES: dict[str, dict[str, str]] | None = None


def formation_roles() -> dict[str, dict[str, str]]:
    """Team id -> {player id: role}, cached from the ``formation`` section."""
    global _FORMATION_ROLES
    if _FORMATION_ROLES is None:
        section = load_section(CONFIG_PATH, "formation")
        roles: dict[str, dict[str, str]] = {}
        for team_id, lineup in section.items():
            if str(team_id).startswith("_") or not isinstance(lineup, dict):
                continue
            team_roles: dict[str, str] = {}
            for player, role in lineup.items():
                if str(player).startswith("_"):
                    continue
                if isinstance(role, dict):
                    role = role.get("role")
                role_text = role.strip() if isinstance(role, str) else ""
                if role_text:
                    team_roles[str(player).strip()] = role_text
            roles[str(team_id).strip()] = team_roles
        _FORMATION_ROLES = roles
    return _FORMATION_ROLES


def player_label(team: str, player: str) -> str:
    """The player number with its configured position, e.g. ``18 (CF)``.

    Players the formation section does not list keep the bare number.
    """
    role = formation_roles().get(str(team), {}).get(str(player).strip(), "")
    return f"{player} ({role})" if role else str(player)


# ------------------------------------------------------- tables: per team
def _action_totals(team: str) -> dict[str, float]:
    """Player -> outgoing passes + dribbles, from the xt_accumulation CSV."""
    path = ARTIFACT_DIR / f"xt_accumulation_{team_slug(team)}.csv"
    if not path.is_file():
        return {}
    return {
        str(row.get("player", "")): float(row.get("passed") or 0.0)
        + float(row.get("dribbles") or 0.0)
        for row in read_rows(path)
    }


def _table_rows(team: str, rows: list[dict[str, str]]) -> list[dict[str, str]]:
    """Drop players below the configured outgoing-actions threshold."""
    threshold = report_min_actions()
    if threshold <= 0:
        return rows
    totals = _action_totals(team)
    return [
        row
        for row in rows
        if totals.get(str(row.get("player", "")), 0.0) >= threshold - 1e-9
    ]


def eigen_table_html(team: str) -> str:
    rows = _table_rows(
        team,
        read_rows(
            ARTIFACT_DIR / f"eigenvector_importance_pass_{team_slug(team)}.csv"
        ),
    )
    lines = [
        "<table>",
        "<tr><th>"
        + tr("球员", "Player")
        + "</th><th>"
        + tr("传球次数", "Passes")
        + "</th><th>"
        + tr("接球次数", "Receptions")
        + "</th><th>"
        + tr("重要性", "Importance")
        + "</th></tr>",
    ]
    for row in rows:
        lines.append(
            f'<tr><td align="right">{player_label(team, row["player"])}</td>'
            f'<td align="right">{row["passed"]}</td>'
            f'<td align="right">{row["received"]}</td>'
            f'<td align="right">{float(row["eigenvector"]):.3f}</td></tr>'
        )
    lines.append("</table>")
    return "\n".join(lines)


def eigen_tables_side_by_side() -> str:
    return (
        "<table><tr>"
        f'<td valign="top"><strong>{team_label("1")}</strong><br>\n'
        f'{eigen_table_html("1")}\n</td>'
        f'<td valign="top"><strong>{team_label("2")}</strong><br>\n'
        f'{eigen_table_html("2")}\n</td>'
        "</tr></table>"
    )


def importance_layout(team: str) -> str:
    """Ranking table on the left, portrait importance figure on the right."""
    slug = team_slug(team)
    figure = stats_image(
        f"player_importance_{slug}.png",
        "100%",
        f"{team_label(team)} passing importance",
    )
    return (
        '<table class="split"><tr>'
        f'<td style="width:44%" valign="middle">{eigen_table_html(team)}</td>'
        f'<td style="width:54%" valign="middle">{figure}</td>'
        "</tr></table>"
    )


# Figure widths are sized so each team's set shares one page with its
# headings and captions: the two shot path figures fill the full text width;
# the xT surface sits at 80% of the text width; the two landscape progression
# maps at 88% fill the remaining page height; the three independent line-break
# pitches stack at 58% with their captions; the action map and the
# medium-high-xT start heatmap stack at 84%; the xT table and its player
# figure share one page at 84%.
SHOT_FIGURE_WIDTH = "100%"
ATTACK_FIGURE_WIDTH = "80%"
ZONES_FIGURE_WIDTH = "88%"
LINEBREAK_FIGURE_WIDTH = "58%"
ALL_ACTIONS_WIDTH = "84%"
HIGH_XT_HEATMAP_WIDTH = "84%"
PLAYER_XT_WIDTH = "84%"


def captioned(image_html: str, caption: str) -> str:
    return image_html + "\n\n<figcaption>" + caption + "</figcaption>"


def shot_caption(stats: dict, goals: bool) -> str:
    inside = int(stats["inside"])
    outside = int(stats["outside"])
    inside_pct = float(stats["inside_pct"])
    outside_pct = float(stats["outside_pct"])
    if goals:
        return tr(
            f"进球射门：禁区内 {inside} 次（{inside_pct:.1f}%），禁区外 {outside} 次（{outside_pct:.1f}%）。",
            f"Goal shots: inside the penalty area {inside} ({inside_pct:.1f}%); outside {outside} ({outside_pct:.1f}%).",
        )
    return tr(
        f"非进球射门：禁区内 {inside} 次（{inside_pct:.1f}%），禁区外 {outside} 次（{outside_pct:.1f}%）。",
        f"Non-goal shots: inside the penalty area {inside} ({inside_pct:.1f}%); outside {outside} ({outside_pct:.1f}%).",
    )


def attack_figures(team: str, name: str, slug: str) -> str:
    non_goals = shot_area_stats(EVENTS_PATH, scored=False).get(team)
    goals = shot_area_stats(EVENTS_PATH, scored=True).get(team)
    pieces = []
    if non_goals and non_goals["total"]:
        pieces.append(
            captioned(
                stats_image(
                    f"shots_{slug}.png",
                    SHOT_FIGURE_WIDTH,
                    f"{name} non-goal shot attacking paths",
                ),
                shot_caption(non_goals, False),
            )
        )
    if goals and goals["total"]:
        pieces.append(
            captioned(
                stats_image(
                    f"goal_shots_{slug}.png",
                    SHOT_FIGURE_WIDTH,
                    f"{name} goal shot attacking paths",
                ),
                shot_caption(goals, True),
            )
        )
    pieces.append(
        stats_image(f"xT_{slug}.png", ATTACK_FIGURE_WIDTH, f"{name} xT surface")
    )
    return "\n\n".join(pieces)


def zones_figures(name: str, slug: str) -> str:
    return "\n\n".join(
        [
            captioned(
                stats_image(
                    f"progression_zones3_{slug}.png",
                    ZONES_FIGURE_WIDTH,
                    f"{name} progression 3 zones",
                ),
                tr(
                    "仅统计过半场的推进终点",
                    "Only progression endpoints in the attacking half are counted",
                ),
            ),
            stats_image(
                f"progression_zones9_{slug}.png",
                ZONES_FIGURE_WIDTH,
                f"{name} progression 9 zones",
            ),
        ]
    )


def linebreak_figure(name: str, slug: str) -> str:
    pieces = []
    for units in (4, 3, 2):
        caption = tr(
            f"{units} 条防线（{units + 1} 等分）｜仅统计向前跨线，计入终点所在区域",
            f"{units} lines ({units + 1} zones) | forward line-breaks only, counted by endpoint zone",
        )
        pieces.append(
            captioned(
                stats_image(
                    f"progression_linebreaks{units}_{slug}.png",
                    LINEBREAK_FIGURE_WIDTH,
                    f"{name} {units}-line line-break distribution",
                ),
                caption,
            )
        )
    return "\n\n".join(pieces)


def all_actions_figure(name: str, slug: str) -> str:
    return "\n\n".join(
        [
            stats_image(
                f"progression_all_{slug}.png",
                ALL_ACTIONS_WIDTH,
                f"{name} all passes and dribbles",
            ),
            captioned(
                stats_image(
                    f"progression_high_xt_starts_{slug}.png",
                    HIGH_XT_HEATMAP_WIDTH,
                    f"{name} medium-high xT pass and dribble start heatmap",
                ),
                tr(
                    "中高预期威胁传球与盘带起点热点图（正预期威胁增益为队内前 25%；白点为起点，暗红点为高预期威胁起点）",
                    "Start-point heatmap of passes and dribbles with medium-high xT "
                    "(positive xT gain in the team's top 25%; white dots are starts, "
                    "dark-red dots are high-xT starts)",
                ),
            ),
        ]
    )


def _outcome_counts(success: str, total: str) -> tuple[int, int]:
    success_count = int(round(float(success or 0)))
    total_count = int(round(float(total or 0)))
    return success_count, total_count


def _outcome_ratio(success: str, total: str) -> str:
    success_count, total_count = _outcome_counts(success, total)
    return f"{success_count}/{total_count}"


def _outcome_rate(success: str, total: str) -> str:
    success_count, total_count = _outcome_counts(success, total)
    rate = success_count / total_count * 100 if total_count > 0 else 0.0
    return f"{rate:.0f}%"


def _shots_cell(shots: str, goals: str) -> str:
    shot_count = int(round(float(shots or 0)))
    goal_count = int(round(float(goals or 0)))
    return f"{shot_count}({goal_count})" if goal_count > 0 else str(shot_count)


def _signed_progression_distance(row: dict[str, str]) -> str:
    raw = row.get("prog_distance")
    if raw not in (None, ""):
        value = float(raw)
    else:
        dx = float(row.get("prog_dx") or 0.0)
        dy = float(row.get("prog_dy") or 0.0)
        magnitude = math.hypot(dx, dy)
        value = magnitude if dx >= 0.0 else -magnitude
    if abs(value) < 0.05:
        value = 0.0
    return f"{value:+.1f}"


def _success_rate(success: str, total: str) -> float:
    success_count, total_count = _outcome_counts(success, total)
    return success_count / total_count if total_count > 0 else 0.0


def _average_success_rate(row: dict[str, str]) -> float:
    pass_rate = _success_rate(
        row.get("pass_success", row.get("passed", "0")),
        row.get("pass_total", row.get("passed", "0")),
    )
    dribble_rate = _success_rate(
        row.get("dribble_success", row.get("dribbles", "0")),
        row.get("dribble_total", row.get("dribbles", "0")),
    )
    return (pass_rate + dribble_rate) / 2.0


def _total_actions(row: dict[str, str]) -> int:
    _, pass_total = _outcome_counts(
        row.get("pass_success", row.get("passed", "0")),
        row.get("pass_total", row.get("passed", "0")),
    )
    _, dribble_total = _outcome_counts(
        row.get("dribble_success", row.get("dribbles", "0")),
        row.get("dribble_total", row.get("dribbles", "0")),
    )
    return pass_total + dribble_total


def player_stats_table(team: str) -> str:
    rows = sorted(
        _table_rows(
            team,
            read_rows(ARTIFACT_DIR / f"xt_accumulation_{team_slug(team)}.csv"),
        ),
        key=lambda row: (_average_success_rate(row), _total_actions(row)),
        reverse=True,
    )
    lines = [
        "| "
        + tr(
            "球员 | 传球 | 传球<br>成功率 "
            "| 盘带 | 盘带<br>成功率 | 射门<br>次数 "
            "| 预期射门<br>累计值",
            "Player | Passes | Pass<br>success rate "
            "| Dribbles | Dribble<br>success rate "
            "| Shots | Accumulated<br>expected goals",
        )
        + " |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        pass_success = row.get("pass_success", row.get("passed", "0"))
        pass_total = row.get("pass_total", row.get("passed", "0"))
        dribble_success = row.get("dribble_success", row.get("dribbles", "0"))
        dribble_total = row.get("dribble_total", row.get("dribbles", "0"))
        shots = int(round(float(row.get("shots", "0") or 0)))
        lines.append(
            f"| {player_label(team, row['player'])} "
            f"| {_outcome_ratio(pass_success, pass_total)} "
            f"| {_outcome_rate(pass_success, pass_total)} "
            f"| {_outcome_ratio(dribble_success, dribble_total)} "
            f"| {_outcome_rate(dribble_success, dribble_total)} "
            f"| {shots} "
            f"| {float(row['xg']):.3f} |"
        )
    return "\n".join(lines)


def xt_table(team: str) -> str:
    rows = _table_rows(
        team,
        read_rows(ARTIFACT_DIR / f"xt_accumulation_{team_slug(team)}.csv"),
    )
    lines = [
        "| "
        + tr(
            "球员 | 传球<br>成功数 | 带球<br>成功数 | 平均推进<br>距离 "
            "| 传球<br>预期威胁 | 带球<br>预期威胁 | 预期威胁<br>合计",
            "Player | Successful<br>passes | Successful<br>dribbles "
            "| Avg. progression<br>distance | Pass<br>expected threat "
            "| Dribble<br>expected threat | Total<br>expected threat",
        )
        + " |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        pass_success = row.get("pass_success", row.get("passed", "0"))
        dribble_success = row.get("dribble_success", row.get("dribbles", "0"))
        lines.append(
            f"| {player_label(team, row['player'])} "
            f"| {int(round(float(pass_success or 0)))} "
            f"| {int(round(float(dribble_success or 0)))} "
            f"| {_signed_progression_distance(row)} "
            f"| {float(row['xt_pass']):.3f} "
            f"| {float(row['xt_dribble']):.3f} "
            f"| {float(row['xt_out_total']):.3f} |"
        )
    return "\n".join(lines)


def appendix_table(team: str) -> str:
    rows = _table_rows(
        team,
        read_rows(ARTIFACT_DIR / f"xt_accumulation_{team_slug(team)}.csv"),
    )
    lines = [
        "<table>",
        "<tr><th>"
        + tr("球员", "Player")
        + "</th><th>"
        + tr("出球", "Outgoing")
        + "</th><th>"
        + tr("接球", "Incoming")
        + "</th><th>"
        + tr("盘带", "Dribbles")
        + "</th></tr>",
    ]
    for row in rows:
        player = row["player"]
        pass_success = row.get("pass_success", row.get("passed", "0"))
        pass_total = row.get("pass_total", row.get("passed", "0"))
        dribble_success = row.get("dribble_success", row.get("dribbles", "0"))
        dribble_total = row.get("dribble_total", row.get("dribbles", "0"))
        received = int(round(float(row.get("received", "0") or 0)))
        separator = "：" if is_chinese() else ": "
        meta = (
            f"{tr('出球', 'Outgoing')}{separator}"
            f"{_outcome_ratio(pass_success, pass_total)}",
            f"{tr('接球', 'Incoming')}{separator}{received}",
            f"{tr('盘带', 'Dribbles')}{separator}"
            f"{_outcome_ratio(dribble_success, dribble_total)}",
        )
        cells = {}
        for direction in ("out", "in"):
            path = (
                f"{team_slug(team)}_passmap/player_{player}_pass_{direction}.png"
            )
            cells[direction] = (
                image(
                    path,
                    "32%",
                    f"{team_label(team)} player {player} pass {direction}",
                )
                if (ARTIFACT_DIR / path).is_file()
                else "—"
            )
        dribble_path = (
            f"{team_slug(team)}_dribbles/player_{player}_dribbles.png"
        )
        cells["dribble"] = (
            image(
                dribble_path,
                "32%",
                f"{team_label(team)} player {player} dribbles",
            )
            if (ARTIFACT_DIR / dribble_path).is_file()
            else "—"
        )
        meta_html = "".join(f"<div>{line}</div>" for line in meta)
        lines.append(
            f'<tr><td align="center"><strong>{player_label(team, player)}</strong>'
            f'<span class="player-meta">{meta_html}</span></td>'
            f'<td style="width:32%">{cells["out"]}</td>'
            f'<td style="width:32%">{cells["in"]}</td>'
            f'<td style="width:32%">{cells["dribble"]}</td></tr>'
        )
    lines.append("</table>")
    return "\n".join(lines)


def period_heading(label: str) -> str:
    """Bold heading for one period row: its match-minute window when known."""
    start, separator, end = label.partition("-")
    try:
        float(start)
        float(end)
    except ValueError:
        return f"**{label}**"
    return tr(f"**{label} 分钟**", f"**{label} min**")


def _period_duration(label: str) -> float | None:
    start, separator, end = label.partition("-")
    try:
        return float(end) - float(start)
    except ValueError:
        return None


def network_table(team: str) -> str:
    prefix = f"{team_slug(team)}_passing_network_"
    files = sorted(
        path.name
        for path in ARTIFACT_DIR.glob(f"{prefix}*_pass_count_out.png")
    )
    lines = []
    for name in files:
        label = name[len(prefix) : -len("_pass_count_out.png")]
        duration = _period_duration(label)
        if duration is not None and duration <= 15.0 + 1e-9:
            continue
        lines.append(period_heading(label))
        pass_caption = tr(
            "传球次数网络：边权重为两名球员之间的传球次数。",
            "Pass-count network: edge weight is the number of passes between the two players.",
        )
        xt_caption = tr(
            "预期威胁网络：边权重为每次传球带来的预期威胁增量之和。",
            "Threat network: edge weight is the sum of the xThreat (xT) added by each pass.",
        )
        lines.append(
            "<table>"
            f"<tr><td>{image(name, '90%', f'{team_label(team)} pass-count network {label}')}"
            f"<figcaption>{pass_caption}</figcaption></td></tr>"
            f"<tr><td>{image(prefix + label + '_xthreat_out.png', '90%', f'{team_label(team)} xT network {label}')}"
            f"<figcaption>{xt_caption}</figcaption></td></tr>"
            "</table>"
        )
    return "\n\n".join(lines)


# Each team's two scatters are stacked vertically and share one page with the
# section intro and the team heading. At 55% of the text width (about 87 mm
# for a 1257 x 994 px scatter) the pair occupies roughly 138 mm of the 241 mm
# text height, which leaves room for the two intro paragraphs (~46 mm) and the
# headings. Wider figures push the second scatter onto the next page.
SCATTER_WIDTH = "55%"


def scatter_row(team: str) -> str:
    """The two scatters of one team, stacked vertically on a single page.

    Each image gets its own row, so section 3.3 reads one figure at a time;
    the shared width keeps both figures of a subsection on the same page.
    """
    return (
        "<table>"
        f'<tr><td>{stats_image(f"xg_vs_xt_in_{team_slug(team)}.png", SCATTER_WIDTH, f"{team_label(team)} xG vs xT in")}</td></tr>'
        f'<tr><td>{stats_image(f"xt_in_vs_xt_out_{team_slug(team)}.png", SCATTER_WIDTH, f"{team_label(team)} xT in vs xT out")}</td></tr>'
        "</table>"
    )


# Both formations share section 1.1's page with the stats table, so each is
# drawn at the widest size the remaining page height allows (70% of the text
# width); at the full width the second one spills onto a near-empty page.
FORMATION_WIDTH = "48%"

# Match-level chart width kept slightly reduced to fit the text height.
MATCH_CHART_WIDTH = "94%"


def formation_figures(teams: Sequence[str]) -> str:
    """Formation figure(s) under the stats table, one row of cells."""
    cells = "".join(
        f'<td style="width:{FORMATION_WIDTH}" valign="top">'
        f'{stats_image(f"formation_{team_slug(team)}.png", FORMATION_WIDTH, f"{team_label(team)} formation")}'
        "</td>"
        for team in teams
    )
    return f"<table><tr>{cells}</tr></table>"


def default_events() -> Path:
    """The scored copy of the input CSV when it exists, else the input CSV."""
    raw = find_event_csv(workspace.path("input", "events"))
    scored = workspace.path("output", f"{raw.stem}-with-xg.csv")
    return scored if scored.is_file() else raw


# ------------------------------------------------------------- figures
_NON_ASCII = re.compile(r"[^\x00-\x7f]+")
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")




def team_name_map() -> dict[str, str]:
    """Team slug used by the pipeline -> an ASCII ``team<id>`` token."""
    mapping: dict[str, str] = {}
    for team_id in TEAM_NAMES:
        mapping[team_slug(team_id)] = f"team{team_id}"
        mapping.setdefault(f"team{team_id}", f"team{team_id}")
    return mapping


def ascii_token(text: str, names: dict[str, str]) -> str:
    for slug, token in sorted(names.items(), key=lambda kv: len(kv[0]), reverse=True):
        text = text.replace(slug, token)
    text = _NON_ASCII.sub(
        lambda match: "t" + hashlib.md5(match.group().encode("utf-8")).hexdigest()[:6],
        text,
    )
    return _UNSAFE.sub("_", text).strip("._") or "figure"


def figure_name(src: str, names: dict[str, str]) -> str:
    """Flat ASCII file name for one report figure."""
    parts = [p for p in src.replace("\\", "/").split("/") if p not in ("", ".", "..")]
    if "passing_network" in parts:
        tail = parts[parts.index("passing_network") + 1 :]
    else:
        tail = parts[-1:]
    return "_".join(ascii_token(part, names) for part in tail)


# Figures are downsized to the size they are actually printed at (200 dpi):
# appendix thumbnails are one table column wide, everything else as wide as
# its ``width`` option says. The source PNGs are often several thousand pixels
# wide, and the figures are palette-quantized below, which keeps the Overleaf
# archive small enough to upload and compile quickly.
TEXT_WIDTH_CM = 15.8
# The A4 page width; a fullbleed row spans it edge to edge.
PAPER_WIDTH_CM = 21.0
# Filled in per appendix table from its player labels: the three figure
# columns split the text width after the content-sized player column.
_APPENDIX_FIG_WIDTH_CM = 4.6
DISPLAY_DPI = 200
FIGURE_PALETTE_COLORS = 128


APPENDIX_LABEL_PT = 11.0
APPENDIX_META_PT = 9.5


def _estimated_text_width_cm(text: str, font_pt: float) -> float:
    em_cm = font_pt * 2.54 / 72.27
    width = 0.0
    for ch in text:
        if ch == " ":
            width += 0.3 * em_cm
        elif ord(ch) >= 0x2E80:
            width += em_cm
        else:
            width += 0.55 * em_cm
    return width


def appendix_figure_width_cm(
    header_label: str,
    player_labels: list[str],
    meta_lines: list[str] | None = None,
) -> float:
    widths = [_estimated_text_width_cm(header_label, APPENDIX_LABEL_PT)]
    widths.extend(
        _estimated_text_width_cm(label, APPENDIX_LABEL_PT) * 1.05
        for label in player_labels
    )
    widths.extend(
        _estimated_text_width_cm(line, APPENDIX_META_PT)
        for line in (meta_lines or [])
    )
    player_cm = max(0.4, max(widths) + 0.15)
    gaps_cm = 12.0 * 2.54 / 72.0
    return max(1.0, (TEXT_WIDTH_CM - player_cm - gaps_cm) / 3.0)


def display_width_cm(name: str, width: str) -> float:
    if any(
        token in name
        for token in (
            "heatmap_player",
            "passmap_player",
            "dribble_player",
            "dribbles_player",
        )
    ):
        return _APPENDIX_FIG_WIDTH_CM
    match = re.search(r"([0-9.]+)\\(linewidth|paperwidth)", width)
    if match:
        unit = PAPER_WIDTH_CM if match.group(2) == "paperwidth" else TEXT_WIDTH_CM
        return float(match.group(1)) * unit
    return TEXT_WIDTH_CM


def target_pixel_width(width_cm: float) -> int:
    return math.ceil(width_cm / 2.54 * DISPLAY_DPI)


def write_figure(original: Path, target: Path, width_cm: float) -> bool:
    """Write the figure at its display resolution. True if the target changed."""
    if Image is None:
        shutil.copy2(original, target)
        return True
    width = target_pixel_width(width_cm)
    with Image.open(original) as image:
        image.load()
        if image.width > width:
            height = max(1, round(image.height * width / image.width))
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
            image = image.resize((width, height), resample)
        # Flatten any transparency onto white and reduce every figure to a
        # small palette: these are flat-colour plots, so 128 colours keep the
        # text and lines crisp while cutting the Overleaf archive severalfold.
        if image.mode in ("RGBA", "LA") or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.getchannel("A"))
            image = background
        else:
            image = image.convert("RGB")
        image = image.quantize(
            colors=FIGURE_PALETTE_COLORS,
            method=Image.Quantize.MEDIANCUT,
            dither=Image.Dither.NONE,
        )
        tmp = target.with_name(target.name + ".tmp")
        image.save(tmp, format="PNG", optimize=True)
    if target.is_file() and target.read_bytes() == tmp.read_bytes():
        tmp.unlink()
        return False
    os.replace(tmp, target)
    return True


# --------------------------------------------------- pitch keypoint figure
# The appendix's "场地坐标" page. The 57 points, their indices and metric
# coordinates come from ``src/eagle/utils/pitch.py`` (the keypoint contract);
# they are drawn in the pipeline's output frame (y flipped to ``68 - y``),
# which is what the labels and the index table list. Point names stay the
# code's identifiers in both languages.
_PITCH_SURFACE = "#ffffff"
_PITCH_INK = "#0b0b0b"
_PITCH_INK_SECONDARY = "#52514e"
_PITCH_MUTED = "#898781"
_PITCH_LINE = "#c3c2b7"
_PITCH_SERIES_1 = "#2a78d6"
_PITCH_SERIES_2 = "#eb6834"
_PITCH_HEIGHT = 68.0

_PITCH_TEXT = {
    "zh": {
        "title": "关键点模板：57 个场地关键点（左上角为原点）",
        "subtitle": (
            "管线输出坐标（单位：米）：原点位于左上角，x 向右递增，y 向近侧边线方向"
            "向下递增，与 get_coordinates 的写法一致。\n"
            "pitch.py 内部以 y 向上存储，因此 y_output = 68 − y_pitch。"
            "下方索引表列出的是同一套输出坐标。"
        ),
        "legend_plane": "地面关键点（z = 0）",
        "legend_post": "门柱顶部，z = −2.44 m（x、y 与门柱底部相同）",
        "table_title": "关键点索引",
        "col_index": "编号",
        "col_name": "点位名称",
    },
    "en": {
        "title": "Keypoint template: 57 pitch points, top-left origin",
        "subtitle": (
            "Pipeline output coordinates in metres: origin at the top-left corner, "
            "x increasing to the right and y increasing downward toward the near "
            "touchline, exactly as written by get_coordinates.\n"
            "pitch.py stores y-up, so y_output = 68 - y_pitch. "
            "The index reference below lists the same output coordinates."
        ),
        "legend_plane": "on the pitch plane (z = 0)",
        "legend_post": "goal-post top, z = -2.44 m (same x, y as the post base)",
        "table_title": "Point index reference",
        "col_index": "#",
        "col_name": "point name",
    },
}


def _pitch_fmt(value: float) -> str:
    text = f"{value:.2f}"
    return text.rstrip("0").rstrip(".")


def _pitch_label(x: float, y: float, z: float) -> str:
    if z == 0.0:
        return f"({_pitch_fmt(x)}, {_pitch_fmt(y)})"
    return f"({_pitch_fmt(x)}, {_pitch_fmt(y)}, z {_pitch_fmt(z)})"


def draw_pitch_points(lang: str, out_path: Path) -> None:
    """Draw the appendix's 57-keypoint pitch template as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.transforms import Bbox
    from mplsoccer import Pitch

    from eagle.utils.pitch import (
        GROUND_TRUTH_POINTS,
        INTERSECTION_TO_PITCH_POINTS,
    )

    text = _PITCH_TEXT[lang]
    matplotlib.rcParams["font.family"] = ["sans-serif"]
    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False

    points = []
    for index in sorted(INTERSECTION_TO_PITCH_POINTS):
        name = INTERSECTION_TO_PITCH_POINTS[index]
        x, y, z = GROUND_TRUTH_POINTS[name]
        points.append(
            (index, name, float(x), _PITCH_HEIGHT - float(y), float(z))
        )

    # Portrait page: the pitch on top, then the keypoint index in two column
    # groups. On the A4 page the figure is printed at the text width, so a
    # taller image scales less and every label comes out larger than in the
    # old side-by-side 16x10 layout.
    fig = plt.figure(figsize=(10, 13.8), dpi=300, facecolor=_PITCH_SURFACE)
    gs = fig.add_gridspec(
        3, 2,
        height_ratios=[6.6, 0.26, 5.0],
        left=0.02, right=0.98, top=0.895, bottom=0.035,
        hspace=0.0, wspace=0.05,
    )
    ax = fig.add_subplot(gs[0, :])
    ax.set_facecolor(_PITCH_SURFACE)

    pitch = Pitch(
        pitch_type="uefa", pitch_color=_PITCH_SURFACE,
        line_color=_PITCH_LINE, linewidth=0.9,
    )
    pitch.draw(ax=ax)
    ax.set_xlim(-14, 119)
    ax.set_ylim(81, -13)
    ax.set_aspect("equal")
    ax.axis("off")

    for index, name, x, y, z in points:
        if z == 0.0:
            ax.scatter(
                x, y, s=26, color=_PITCH_SERIES_1,
                edgecolors=_PITCH_SURFACE, linewidths=0.8, zorder=4,
            )
        else:
            ax.scatter(
                x, y, s=42, marker="s", facecolors="none",
                edgecolors=_PITCH_SERIES_2, linewidths=1.1, zorder=5,
            )

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_bbox = ax.get_window_extent(renderer)

    directions = [
        (1.0, 0.0, "left", "center"),
        (0.7071, 0.7071, "left", "bottom"),
        (0.0, 1.0, "center", "bottom"),
        (-0.7071, 0.7071, "right", "bottom"),
        (-1.0, 0.0, "right", "center"),
        (-0.7071, -0.7071, "right", "top"),
        (0.0, -1.0, "center", "top"),
        (0.7071, -0.7071, "left", "top"),
    ]
    radii = [6, 10, 15, 21, 28, 36, 46, 58, 72]

    def neighbours(item):
        x, y = item[2], item[3]
        return sum(
            1 for other in points
            if (other[2] - x) ** 2 + (other[3] - y) ** 2 < 12.0**2
        )

    placed = []
    for px, py in ax.transData.transform([(p[2], p[3]) for p in points]):
        placed.append(Bbox.from_extents(px - 4, py - 4, px + 4, py + 4))

    def overlap(bbox):
        total = 0.0
        for other in placed:
            if bbox.overlaps(other):
                width = min(bbox.x1, other.x1) - max(bbox.x0, other.x0)
                height = min(bbox.y1, other.y1) - max(bbox.y0, other.y0)
                if width > 0 and height > 0:
                    total += width * height
        if not axes_bbox.containsx(bbox.x0) or not axes_bbox.containsx(bbox.x1):
            return float("inf")
        if not axes_bbox.containsy(bbox.y0) or not axes_bbox.containsy(bbox.y1):
            return float("inf")
        return total

    for item in sorted(points, key=neighbours, reverse=True):
        index, name, x, y, z = item
        label = _pitch_label(x, y, z)
        best = None
        for radius in radii:
            for dx, dy, ha, va in directions:
                annotation = ax.annotate(
                    label,
                    xy=(x, y),
                    xytext=(radius * dx, radius * dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    fontsize=6.3,
                    color=_PITCH_INK_SECONDARY,
                    annotation_clip=False,
                    zorder=6,
                )
                bbox = annotation.get_window_extent(renderer)
                score = overlap(bbox)
                if best is None or score < best[0]:
                    if best is not None:
                        best[1].remove()
                    best = (score, annotation, bbox, radius, (dx, dy, ha, va))
                else:
                    annotation.remove()
                if score == 0.0:
                    break
            if best is not None and best[0] == 0.0:
                break
        placed.append(best[2])

    # Legend row under the pitch, holding the index title on the left and the
    # two point markers on the right.
    legend_ax = fig.add_subplot(gs[1, :])
    legend_ax.axis("off")
    legend_ax.set_xlim(0, 1)
    legend_ax.set_ylim(0, 1)
    legend_ax.text(
        0.0, 0.5, text["table_title"],
        fontsize=9.2, color=_PITCH_INK, ha="left", va="center", weight="bold",
    )
    legend_ax.legend(
        handles=[
            Line2D(
                [], [], marker="o", linestyle="none", markersize=5,
                markerfacecolor=_PITCH_SERIES_1, markeredgecolor=_PITCH_SURFACE,
                label=text["legend_plane"],
            ),
            Line2D(
                [], [], marker="s", linestyle="none", markersize=5.5,
                markerfacecolor="none", markeredgecolor=_PITCH_SERIES_2,
                markeredgewidth=1.1, label=text["legend_post"],
            ),
        ],
        loc="center right",
        ncol=2,
        frameon=False,
        fontsize=7.4,
        handletextpad=0.3,
        columnspacing=1.4,
        labelcolor=_PITCH_INK_SECONDARY,
    )

    # The 57 rows are split into two column groups, so each group stays wide
    # enough for the long point names.
    groups = 2
    per_group = math.ceil(len(points) / groups)
    header_y = 0.995
    row_step = 0.92 / per_group
    for group in range(groups):
        chunk = points[group * per_group : (group + 1) * per_group]
        ax_table = fig.add_subplot(gs[2, group])
        ax_table.axis("off")
        ax_table.set_xlim(0, 1)
        ax_table.set_ylim(0, 1)

        ax_table.text(0.00, header_y, text["col_index"], fontsize=7.4,
                      color=_PITCH_MUTED, ha="left", va="top")
        ax_table.text(0.06, header_y, text["col_name"], fontsize=7.4,
                      color=_PITCH_MUTED, ha="left", va="top")
        ax_table.text(0.79, header_y, "x", fontsize=7.4,
                      color=_PITCH_MUTED, ha="right", va="top")
        ax_table.text(0.89, header_y, "y", fontsize=7.4,
                      color=_PITCH_MUTED, ha="right", va="top")
        ax_table.text(0.98, header_y, "z", fontsize=7.4,
                      color=_PITCH_MUTED, ha="right", va="top")
        ax_table.plot([0.0, 0.98], [header_y - 0.018, header_y - 0.018],
                      color=_PITCH_LINE, linewidth=0.6)

        for row, (index, name, x, y, z) in enumerate(chunk):
            row_y = header_y - 0.032 - row * row_step
            ax_table.text(0.00, row_y, str(index), fontsize=8.0,
                          color=_PITCH_MUTED, ha="left", va="top")
            ax_table.text(0.06, row_y, name, fontsize=8.0,
                          color=_PITCH_INK_SECONDARY, ha="left", va="top")
            ax_table.text(0.79, row_y, _pitch_fmt(x), fontsize=8.0,
                          color=_PITCH_INK_SECONDARY, ha="right", va="top")
            ax_table.text(0.89, row_y, _pitch_fmt(y), fontsize=8.0,
                          color=_PITCH_INK_SECONDARY, ha="right", va="top")
            ax_table.text(0.98, row_y, "-2.44" if z != 0.0 else "0",
                          fontsize=8.0, color=_PITCH_INK_SECONDARY,
                          ha="right", va="top")

    fig.text(0.02, 0.965, text["title"], fontsize=15, color=_PITCH_INK,
             ha="left", va="top", weight="bold")
    fig.text(0.02, 0.938, text["subtitle"], fontsize=7.6,
             color=_PITCH_INK_SECONDARY, ha="left", va="top")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor=_PITCH_SURFACE)
    plt.close(fig)


# ---------------------------------------------------------- HTML tree
class Element:
    __slots__ = ("tag", "attrs", "children", "text")

    def __init__(self, tag: str, attrs=()):
        self.tag = tag
        self.attrs = dict(attrs or ())
        self.children: list["Element"] = []
        self.text = ""

    def all_text(self) -> str:
        parts = [self.text]
        parts.extend(child.all_text() for child in self.children)
        return re.sub(r"\s+", " ", "".join(parts)).strip()

    def find_all(self, tag: str) -> list["Element"]:
        found: list[Element] = []
        for child in self.children:
            if child.tag == tag:
                found.append(child)
            found.extend(child.find_all(tag))
        return found

    def cells(self) -> list["Element"]:
        return [c for c in self.children if c.tag in ("td", "th")]


class TreeBuilder(HTMLParser):
    VOID = {"img", "br", "hr", "meta", "link"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Element("root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        element = Element(tag, attrs)
        self.stack[-1].children.append(element)
        if tag not in self.VOID:
            self.stack.append(element)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].children.append(Element(tag, attrs))

    def handle_endtag(self, tag):
        for index in range(len(self.stack) - 1, 0, -1):
            if self.stack[index].tag == tag:
                del self.stack[index:]
                return

    def handle_data(self, data):
        self.stack[-1].text += data


def parse_table(fragment: str) -> Element:
    builder = TreeBuilder()
    builder.feed(fragment)
    builder.close()
    tables = builder.root.find_all("table")
    if not tables:
        raise SystemExit("HTML table block without a <table> element")
    return tables[0]


def player_cell_parts(cell: Element) -> tuple[str, list[str]]:
    strong = cell.find_all("strong")
    label = strong[0].all_text() if strong else cell.all_text()
    meta: list[str] = []
    for span in cell.find_all("span"):
        if "player-meta" in (span.attrs.get("class") or "").split():
            meta = [div.all_text() for div in span.find_all("div")]
            break
    return label, meta


# ------------------------------------------------------------ converter
class Converter:
    def __init__(self, base_dir: Path, out_dir: Path, figs_dir: Path):
        # Image paths in the in-memory Markdown are relative to base_dir (the
        # folder the .tex is written to, normally docs/).
        self.base_dir = base_dir
        self.out_dir = out_dir
        self.figs_dir = figs_dir
        self.names = team_name_map()
        self.copied = 0
        self.used_figs: set[Path] = set()
        self.in_appendix = False
        self.last_kind = ""

    # -- figures
    def image(
        self,
        src: str,
        width: str = r"\linewidth",
        extra: str = "",
        pixel_width: str | None = None,
    ) -> str:
        original = (self.base_dir / src).resolve()
        if not original.is_file():
            raise SystemExit(f"Missing figure referenced by the report: {original}")
        target = self.figs_dir / figure_name(src, self.names)
        self.used_figs.add(target.resolve())
        shown = pixel_width or width
        if write_figure(original, target, display_width_cm(target.name, shown)):
            self.copied += 1
        ref = Path(os.path.relpath(target, self.out_dir)).as_posix()
        options = f"width={width}" + (f",{extra}" if extra else "")
        return rf"\includegraphics[{options}]{{{ref}}}"

    # -- blocks
    def convert(self, markdown: str) -> str:
        blocks: list[tuple[str, object]] = []
        lines = markdown.splitlines()
        index, total = 0, len(lines)
        while index < total:
            raw = lines[index]
            stripped = raw.strip()
            if not stripped:
                index += 1
                continue
            if stripped == '<div style="page-break-before: always;"></div>':
                blocks.append(("pagebreak", None))
                index += 1
                continue
            if stripped.startswith("<!-- header:") and stripped.endswith("-->"):
                title = stripped[len("<!-- header:") : -len("-->")].strip()
                blocks.append(("runninghead", title))
                index += 1
                continue
            if stripped.startswith("<table"):
                depth = 0
                chunk: list[str] = []
                while index < total:
                    line = lines[index]
                    depth += len(re.findall(r"<table\b", line))
                    depth -= len(re.findall(r"</table>", line))
                    chunk.append(line)
                    index += 1
                    if depth == 0:
                        break
                blocks.append(("htmltable", "\n".join(chunk)))
                continue
            if stripped.startswith("<img"):
                blocks.append(("img", stripped))
                index += 1
                continue
            if stripped.startswith("<figcaption>") and stripped.endswith("</figcaption>"):
                blocks.append(
                    ("caption", stripped[len("<figcaption>") : -len("</figcaption>")].strip())
                )
                index += 1
                continue
            if stripped.startswith("#"):
                level = len(stripped) - len(stripped.lstrip("#"))
                blocks.append(("h", (level, stripped[level:].strip())))
                index += 1
                continue
            if stripped.startswith("**") and stripped.endswith("**") and stripped.count("**") == 2:
                blocks.append(("bold", stripped[2:-2].strip()))
                index += 1
                continue
            if stripped.startswith("|"):
                chunk = []
                while index < total and lines[index].strip().startswith("|"):
                    chunk.append(lines[index].strip())
                    index += 1
                blocks.append(("mdtable", chunk))
                continue
            blocks.append(("para", stripped))
            index += 1

        merged: list[tuple[str, object]] = []
        position = 0
        while position < len(blocks):
            kind, payload = blocks[position]
            if kind == "bold":
                labels = []
                cursor = position
                while cursor < len(blocks) and blocks[cursor][0] == "bold":
                    labels.append(blocks[cursor][1])
                    cursor += 1
                if (
                    labels
                    and cursor < len(blocks)
                    and blocks[cursor][0] == "htmltable"
                    and is_period_label(labels[-1])  # type: ignore[arg-type]
                ):
                    merged.append(("rowgroup", (labels, blocks[cursor][1])))
                    position = cursor + 1
                    continue
            merged.append(blocks[position])
            position += 1

        grouped: list[tuple[str, object]] = []
        position = 0
        while position < len(merged):
            kind, payload = merged[position]
            if (
                kind == "img"
                and position + 1 < len(merged)
                and merged[position + 1][0] == "caption"
            ):
                grouped.append(("figure", (payload, merged[position + 1][1])))
                position += 2
                continue
            grouped.append(merged[position])
            position += 1
        merged = grouped

        rendered: list[str] = []
        for kind, payload in merged:
            if kind == "pagebreak":
                # A break straight after a heading would leave an empty page.
                if self.last_kind not in ("h", "pagebreak"):
                    rendered.append(r"\clearpage")
                    self.last_kind = "pagebreak"
                continue
            if kind == "h":
                level = payload[0]  # type: ignore[index]
                # Every subsection (and team sub-subsection) starts a new page,
                # except the first one of a section, which shares its title page.
                if level >= 2 and self.last_kind != "h":
                    rendered.append(r"\clearpage")
            text = self.render_block(kind, payload)
            if text:
                rendered.append(text)
            # A paragraph directly under a heading belongs to the heading's
            # block: the following subsection shares its page instead of
            # starting a new one, so the intro text is not left alone on a
            # near-empty page.
            if not (kind == "para" and self.last_kind == "h"):
                self.last_kind = kind
        return "\n\n".join(rendered)

    def render_block(self, kind: str, payload) -> str:
        if kind == "h":
            level, text = payload  # type: ignore[misc]
            return self.heading(level, text)
        if kind == "bold":
            return rf"\noindent\textbf{{{inline(payload)}}}\par\vspace{{2pt}}"  # type: ignore[arg-type]
        if kind == "img":
            src = re.search(r'src="([^"]+)"', payload).group(1)  # type: ignore[union-attr]
            width_match = re.search(r'width="([0-9.]+)%"', payload)  # type: ignore[union-attr]
            if width_match:
                fraction = float(width_match.group(1)) / 100.0
                width = rf"{fraction:.2f}\linewidth"
                graphic = self.image(src, width=width, pixel_width=width)
            else:
                graphic = self.image(src)
            return r"\begin{center}" + "\n" + graphic + "\n" + r"\end{center}"
        if kind == "figure":
            image_payload, caption = payload  # type: ignore[misc]
            src = re.search(r'src="([^"]+)"', image_payload).group(1)
            width_match = re.search(r'width="([0-9.]+)%"', image_payload)
            if width_match:
                fraction = float(width_match.group(1)) / 100.0
                width = rf"{fraction:.2f}\linewidth"
                graphic = self.image(src, width=width, pixel_width=width)
            else:
                graphic = self.image(src)
            return "\n".join(
                [
                    r"\noindent\begin{minipage}{\linewidth}",
                    r"\centering",
                    graphic,
                    r"\par\vspace{2pt}",
                    rf"{{\footnotesize {inline(caption)}}}",
                    r"\end{minipage}\par\vspace{4pt}",
                ]
            )
        if kind == "mdtable":
            return self.md_table(payload)  # type: ignore[arg-type]
        if kind == "htmltable":
            return self.html_table(payload)  # type: ignore[arg-type]
        if kind == "runninghead":
            return rf"\markboth{{{inline(str(payload))}}}{{}}"
        if kind == "rowgroup":
            labels, fragment = payload  # type: ignore[misc]
            lines = [
                r"\noindent\begin{minipage}{\linewidth}",
                # The period label and its figure pair are one unbreakable
                # block; trimming the list spacing lets the first pair share
                # its page with the 2.2 / 2.2.1 headings instead of leaving
                # a near-empty heading page.
                r"\setlength{\topsep}{2pt}",
                r"\setlength{\partopsep}{0pt}",
            ]
            for label in labels:
                lines.append(rf"\noindent\textbf{{{inline(label)}}}\par\vspace{{2pt}}")
            lines.append(self.html_table(fragment))
            lines.append(r"\end{minipage}\par\vspace{4pt}")
            return "\n".join(lines)
        return inline(str(payload))

    # -- headings
    def heading(self, level: int, text: str) -> str:
        title = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", text).strip()
        if title.lower() in ("appendix", "附录"):
            self.in_appendix = True
            return "\n".join(
                [
                    r"\clearpage",
                    rf"\section*{{{inline(title)}}}",
                    r"\phantomsection",
                    rf"\addcontentsline{{toc}}{{section}}{{{inline(title)}}}",
                    rf"\markboth{{{inline(title)}}}{{}}",
                ]
            )
        if level == 1:
            return "\n".join([r"\clearpage", rf"\section{{{inline(title)}}}"])
        if self.in_appendix:
            return "\n".join(
                [
                    rf"\subsection*{{{inline(title)}}}",
                    r"\phantomsection",
                    rf"\addcontentsline{{toc}}{{subsection}}{{{inline(title)}}}",
                ]
            )
        if level >= 3:
            return rf"\subsubsection{{{inline(title)}}}"
        return rf"\subsection{{{inline(title)}}}"

    # -- markdown pipe tables
    def md_table(self, lines: list[str]) -> str:
        rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
        header, separator, body = rows[0], rows[1], rows[2:]
        spec = ""
        for cell in separator:
            cell = cell.strip()
            if cell.startswith(":") and cell.endswith(":"):
                spec += "c"
            elif cell.endswith(":"):
                spec += "r"
            else:
                spec += "l"
        head = r"\rowcolor{tablehead}" + " & ".join(
            _header_cell(cell, col_spec)
            for cell, col_spec in zip(header, spec)
        ) + r" \\"
        body_lines = []
        for position, row in enumerate(body):
            line = " & ".join(inline(cell) for cell in row)
            if position % 2 == 1:
                line = r"\rowcolor{rowlight}" + line
            body_lines.append(line + r" \\")
        # The wide player tables drop a size, tighten their column padding,
        # and stretch across the full text width so the columns stay apart.
        stretch = len(header) >= 7
        size = (
            r"\footnotesize"
            if stretch
            else r"\small"
            if len(header) >= 6
            else r"\normalsize"
        )
        opening = [
            size,
            r"\renewcommand{\arraystretch}{1.18}",
        ]
        if stretch:
            measure = [
                r"\setlength{\mdnatwidth}{0pt}",
            ]
            for column, column_spec in enumerate(spec):
                header_tex = _header_cell(header[column], column_spec)
                measure.extend(
                    [
                        rf"\settowidth{{\dimen0}}{{{header_tex}}}",
                    ]
                )
                for row in body:
                    cell = row[column] if column < len(row) else ""
                    measure.extend(
                        [
                            rf"\settowidth{{\dimen1}}{{{inline(cell)}}}",
                            r"\ifdim\dimen1>\dimen0 \dimen0=\dimen1\relax \fi",
                        ]
                    )
                measure.append(r"\addtolength{\mdnatwidth}{\dimen0}")
            opening.extend(measure)
            opening.extend(
                [
                    r"\setlength{\tabcolsep}{\dimexpr\linewidth-\mdnatwidth-1pt\relax}",
                    rf"\divide\tabcolsep by {2 * len(header)}\relax",
                    r"\ifdim\tabcolsep<0.5pt\setlength{\tabcolsep}{0.5pt}\fi",
                ]
            )
        if len(body) > 12:
            if stretch:
                opening.extend(
                    [
                        r"\setlength{\LTleft}{0pt}",
                        r"\setlength{\LTright}{0pt}",
                    ]
                )
            opening.append(rf"\begin{{longtable}}{{{spec}}}")
            return "\n".join(
                [
                    "{",
                    *opening,
                    r"\toprule",
                    head,
                    r"\midrule",
                    r"\endhead",
                    *body_lines,
                    r"\bottomrule",
                    r"\end{longtable}",
                    "}",
                ]
            )
        tabular_open = rf"\begin{{tabular}}{{{spec}}}"
        tabular_close = r"\end{tabular}"
        return "\n".join(
            [
                r"\begin{center}",
                "{",
                *opening,
                tabular_open,
                r"\toprule",
                head,
                r"\midrule",
                *body_lines,
                r"\bottomrule",
                tabular_close,
                "}",
                r"\end{center}",
            ]
        )

    # -- HTML tables
    def html_table(self, fragment: str) -> str:
        table = parse_table(fragment)
        classes = (table.attrs.get("class") or "").split()
        if "split" in classes and table.find_all("tr"):
            return self.split_block(table)
        if table.find_all("table"):
            return self.two_table_block(table)
        rows = table.find_all("tr")
        if not rows:
            return ""
        row_cells = [row.cells() for row in rows]
        appendix = bool(row_cells) and not row_cells[0][0].find_all("img")
        if appendix:
            return self.player_table(row_cells)
        fullbleed = "fullbleed" in (table.attrs.get("class") or "").split()
        return self.figure_rows(row_cells, fullbleed=fullbleed)

    def split_block(self, outer: Element) -> str:
        """One inner table and one figure side by side, full text width."""
        rows = outer.find_all("tr")
        if not rows:
            return ""
        pieces: list[str] = []
        for cell in rows[0].cells():
            style = cell.attrs.get("style") or ""
            match = re.search(r"width\s*:\s*([0-9.]+)%", style)
            fraction = float(match.group(1)) / 100.0 if match else 0.48
            width = rf"{fraction:.2f}\linewidth"
            inner_tables = cell.find_all("table")
            if inner_tables:
                inner_rows = [row.cells() for row in inner_tables[0].find_all("tr")]
                if not inner_rows:
                    continue
                columns = len(inner_rows[0])
                spec = "l" + "r" * (columns - 1)
                size = r"\footnotesize" if len(inner_rows) > 10 else r"\small"
                lines = [
                    rf"\begin{{minipage}}[c]{{{width}}}",
                    r"\centering",
                    "{",
                    size,
                    r"\setlength{\tabcolsep}{2pt}",
                    r"\renewcommand{\arraystretch}{1.05}",
                    rf"\begin{{tabular}}{{{spec}}}",
                    r"\toprule",
                    r"\rowcolor{tablehead}"
                    + " & ".join(r"\tablehdr " + inline(c.all_text()) for c in inner_rows[0])
                    + r" \\",
                    r"\midrule",
                ]
                for position, row in enumerate(inner_rows[1:]):
                    line = " & ".join(inline(c.all_text()) for c in row)
                    if position % 2 == 1:
                        line = r"\rowcolor{rowlight}" + line
                    lines.append(line + r" \\")
                lines.extend([r"\bottomrule", r"\end{tabular}", "}", r"\end{minipage}"])
                pieces.append("\n".join(lines))
            else:
                images = cell.find_all("img")
                if not images:
                    continue
                source = self.image(images[0].attrs.get("src", ""), pixel_width=width)
                pieces.append(
                    "\n".join(
                        [
                            rf"\begin{{minipage}}[c]{{{width}}}",
                            r"\centering",
                            source,
                            r"\end{minipage}",
                        ]
                    )
                )
        if not pieces:
            return ""
        return "\n".join([r"\begin{center}", r"\hfill".join(pieces), r"\end{center}"])

    def two_table_block(self, outer: Element) -> str:
        rows = outer.find_all("tr")
        if not rows:
            return ""
        minipages: list[str] = []
        for cell in rows[0].cells():
            strong = cell.find_all("strong")
            title = inline(strong[0].all_text()) if strong else ""
            inner = cell.find_all("table")
            if not inner:
                continue
            inner_rows = [row.cells() for row in inner[0].find_all("tr")]
            if not inner_rows:
                continue
            columns = len(inner_rows[0])
            spec = "l" + "r" * (columns - 1)
            lines = [
                r"\begin{minipage}[t]{0.48\linewidth}",
                r"\vspace{0pt}",
                r"\centering",
                rf"\textbf{{{title}}}\par\vspace{{3pt}}",
                "{",
                r"\small",
                # The English headers (Player / Receptions / Importance) are
                # wider than the Chinese ones; 2 pt keeps both inside the
                # 0.48\linewidth minipage.
                r"\setlength{\tabcolsep}{2pt}",
                r"\renewcommand{\arraystretch}{1.08}",
                rf"\begin{{tabular}}{{{spec}}}",
                r"\toprule",
                r"\rowcolor{tablehead}"
                + " & ".join(r"\tablehdr " + inline(c.all_text()) for c in inner_rows[0])
                + r" \\",
                r"\midrule",
            ]
            for position, row in enumerate(inner_rows[1:]):
                line = " & ".join(inline(cell.all_text()) for cell in row)
                if position % 2 == 1:
                    line = r"\rowcolor{rowlight}" + line
                lines.append(line + r" \\")
            lines.extend([r"\bottomrule", r"\end{tabular}", "}", r"\end{minipage}"])
            minipages.append("\n".join(lines))
        if not minipages:
            return ""
        return "\n".join([r"\begin{center}", r"\hfill".join(minipages), r"\end{center}"])

    def figure_rows(self, rows: list[list[Element]], fullbleed: bool = False) -> str:
        """Image rows; ``fullbleed`` sizes the minipages against the paper.

        A normal row spans the text block and is centred. A fullbleed row
        (``<table class="fullbleed">``) sizes every minipage against
        ``\\paperwidth`` and starts one margin left of the text block, so the
        figures run from page edge to page edge, past the margins.
        """
        blocks: list[str] = []
        unit = r"\paperwidth" if fullbleed else r"\linewidth"
        for row in rows:
            entries: list[tuple[str, str, float, str]] = []
            image_count = sum(1 for cell in row if cell.find_all("img"))
            default = 0.49 if image_count == 2 else 0.98 / max(image_count, 1)
            for cell in row:
                found = cell.find_all("img")
                if found:
                    element = found[0]
                    percent = (element.attrs.get("width") or "").strip()
                    match = re.fullmatch(r"([0-9.]+)%", percent)
                    fraction = float(match.group(1)) / 100 if match else default
                    captions = cell.find_all("figcaption")
                    caption = inline(captions[0].all_text()) if captions else ""
                    entries.append(
                        ("img", element.attrs.get("src", ""), fraction, caption)
                    )
                else:
                    text = inline(cell.all_text())
                    if text:
                        entries.append(("text", text, 0.0, ""))
            if not entries:
                continue
            pieces = []
            for kind, content, fraction, caption in entries:
                if kind == "text":
                    pieces.append(content)
                    continue
                # The image fills its minipage: \linewidth inside the minipage
                # is already the fraction of the text width, so repeating the
                # fraction here would halve the figure again.
                width = rf"{fraction:.2f}{unit}"
                source = self.image(content, pixel_width=width)
                lines = [
                    rf"\begin{{minipage}}[t]{{{width}}}",
                    r"\vspace{0pt}",
                    source,
                ]
                if caption:
                    lines.extend(
                        [
                            r"\par\vspace{1pt}",
                            rf"{{\footnotesize {caption}}}",
                        ]
                    )
                lines.append(r"\end{minipage}")
                pieces.append("\n".join(lines))
            if fullbleed:
                # The minipages add up to the paper width, so the row starts
                # one margin left of the text block and ends one margin past
                # it: page edge to page edge. The overfull line is intended,
                # so \hfuzz silences its warning inside this group.
                blocks.append(
                    "\n".join(
                        [
                            r"{\hfuzz=\maxdimen",
                            r"\noindent\hspace*{-\dimexpr(\paperwidth-\textwidth)/2\relax}%",
                            # "%" must end a line: a "%" before the next
                            # minipage on the same line would comment it out.
                            "%\n".join(pieces),
                            r"\par}",
                        ]
                    )
                )
            else:
                blocks.append(
                    "\n".join([r"\begin{center}", r"\hfill".join(pieces), r"\end{center}"])
                )
        return "\n\n".join(blocks)

    def player_table(self, rows: list[list[Element]]) -> str:
        global _APPENDIX_FIG_WIDTH_CM
        header, body = rows[0], rows[1:]
        parts = [player_cell_parts(row[0]) for row in body]
        header_text = header[0].all_text()
        meta_lines = [line for _, meta in parts for line in meta if line]
        _APPENDIX_FIG_WIDTH_CM = appendix_figure_width_cm(
            header_text,
            [label for label, _ in parts],
            meta_lines,
        )
        head = r"\rowcolor{tablehead}" + " & ".join(
            r"\tablehdr " + inline(cell.all_text()) for cell in header
        ) + r" \\"
        body_lines = []
        for row, (label, meta) in zip(body, parts):
            cells: list[str] = []
            for index, cell in enumerate(row):
                images = cell.find_all("img")
                if images:
                    cells.append(
                        self.image(images[0].attrs.get("src", ""), extra="valign=m")
                    )
                elif index == 0:
                    cell_tex = rf"\textbf{{{inline(label)}}}"
                    meta_tex = r"\par ".join(inline(line) for line in meta if line)
                    if meta_tex:
                        cell_tex += rf"\par{{\playermetafont {meta_tex}}}"
                    cells.append(cell_tex)
                else:
                    text = cell.all_text()
                    cells.append(r"\textemdash{}" if text == "—" else inline(text))
            line = " & ".join(cells)
            body_lines.append(line + r" \\ \addlinespace[3pt]")
        measure = [r"\setlength{\playercolwidth}{0pt}"]
        for label in [header_text] + [label for label, _ in parts]:
            measure.extend(
                [
                    rf"\settowidth{{\dimen0}}{{\textbf{{{inline(label)}}}}}",
                    r"\ifdim\dimen0>\playercolwidth\setlength{\playercolwidth}{\dimen0}\fi",
                ]
            )
        for line in meta_lines:
            measure.extend(
                [
                    rf"\settowidth{{\dimen0}}{{\playermetafont {inline(line)}}}",
                    r"\ifdim\dimen0>\playercolwidth\setlength{\playercolwidth}{\dimen0}\fi",
                ]
            )
        return "\n".join(
            [
                "{",
                r"\small",
                r"\setlength{\tabcolsep}{2pt}",
                r"\renewcommand{\arraystretch}{1.04}",
                *measure,
                # One content-sized player column plus three equal figure
                # columns: the row spans the full text width (see G above).
                r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{\playercolwidth}"
                r"@{\hspace{4pt}}GGG@{}}",
                r"\toprule",
                head,
                r"\midrule",
                r"\endhead",
                *body_lines,
                r"\bottomrule",
                r"\end{longtable}",
                "}",
            ]
        )


def report_markdown(events_path: Path, pitch_path: Path) -> str:
    """The report body as Markdown, in the configured language.

    This is the layout template the converter reads: headings, bold row
    labels, pipe tables and HTML image rows (no captions; the only prose is
    the intro paragraph of sections 3.1 to 3.3, explaining the metric each
    section shows). ``pitch_path`` is the freshly drawn keypoint template for
    the appendix. ``report.focus_team`` narrows the report to one team.
    """
    global EVENTS_PATH
    EVENTS_PATH = events_path
    teams = report_focus_teams()
    stats, recorded, usable = match_stats(events_path)
    pitch = image(pitch_path, "100%", "Pitch keypoint template")
    names = {team: team_label(team) for team in teams}
    slugs = {team: team_slug(team) for team in teams}
    table = stats_table(teams, names, stats, recorded, usable)

    if len(teams) == 1:
        team = teams[0]
        race_image = stats_image(
            f"xg_race_{slugs[team]}.png", MATCH_CHART_WIDTH, f"{names[team]} xG race"
        )
    else:
        race_image = stats_image("xg_race.png", MATCH_CHART_WIDTH, "xG race")

    def team_sections(build, level_prefix: str) -> str:
        return "\n\n".join(
            f"### {level_prefix}.{index} {names[team]}\n\n{build(team)}"
            for index, team in enumerate(teams, start=1)
        )

    attack_sections = team_sections(
        lambda team: attack_figures(team, names[team], slugs[team]), "2.1"
    )
    zones_sections = team_sections(
        lambda team: zones_figures(names[team], slugs[team]), "2.2"
    )
    linebreak_sections = team_sections(
        lambda team: linebreak_figure(names[team], slugs[team]), "2.3"
    )
    all_actions_sections = team_sections(
        lambda team: all_actions_figure(names[team], slugs[team]), "2.4"
    )
    network_sections = team_sections(
        lambda team: network_table(team), "2.5"
    )
    basic_sections = team_sections(
        lambda team: player_stats_table(team), "3.1"
    )
    importance_sections = team_sections(
        lambda team: importance_layout(team), "3.2"
    )
    xt_sections = team_sections(
        lambda team: xt_table(team)
        + "\n\n"
        + stats_image(
            f"player_xt_{slugs[team]}.png",
            PLAYER_XT_WIDTH,
            f"{names[team]} xThreat distribution",
        ),
        "3.3",
    )
    scatter_sections = team_sections(
        lambda team: scatter_row(team), "3.4"
    )

    appendix_tables = ("\n\n" + PAGE_BREAK + "\n\n").join(
        f"{running_header_marker(names[t])}\n\n"
        f"**{tr(f'{names[t]}- 按预期威胁累积分先后', f'{names[t]} - ordered by accumulated xThreat')}**"
        f"\n\n{appendix_table(t)}"
        for t in teams
    )
    matrix_figures = ("\n\n" + PAGE_BREAK + "\n\n").join(
        f"{running_header_marker(names[t])}\n\n"
        f"**{names[t]}**\n\n"
        + image(f"{slugs[t]}_passing_matrix.png", "100%", f"{names[t]} passing matrix")
        for t in teams
    )

    return f"""# 1. {tr("比赛综述", "Match overview")}

## 1.1 {tr("数据统计", "Match statistics")}

{table}

{formation_figures(teams)}

## 1.2 {tr("预期进球走势图", "xG race")}

{race_image}

# 2. {tr("球队分析", "Team analysis")}

## 2.1 {tr("进攻分析", "Attacking analysis")}

{attack_sections}

## 2.2 {tr("推进终点", "Progression endpoints")}

{zones_sections}

## 2.3 {tr("阵线突破分布", "Line-break distribution")}

{linebreak_sections}

## 2.4 {tr("传球盘带分布", "Pass and dribble distribution")}

{all_actions_sections}

## 2.5 {tr("传球网络可视化", "Passing networks")}

{network_sections}

# 3. {tr("球员表现分析", "Player performance")}

## 3.1 {tr("个人数据统计", "Individual statistics")}

{basic_sections}

## 3.2 {tr("传球重要性", "Passing importance")}

{tr("传球重要性数值越高，那么球员在球队传球运转中起到更加重要的核心作用，球员通过传球所连接其他球员的作用也更加明显。此节仅包含出球的重要性，不涉及接球。", "The higher a player's passing importance, the more central their role in the team's passing circulation, and the clearer the part they play in linking other players through passing. This section covers outgoing passes only, not receptions.")}

{importance_sections}

## 3.3 {tr("预期威胁累积", "xThreat accumulation")}

{xt_sections}

## 3.4 {tr("接球预期威胁与出球预期威胁、接球预期威胁与预期进球", "Receiving xT vs giving xT, receiving xT vs xG")}

{tr("上图为球员的累积预期进球数值（横轴）与接球预期威胁（纵轴）的散点比较图，旨在分析比较球员在获得队友的支持以获得较大预期威胁的情况下对于进球的贡献程度，或可理解为得分转换能力强弱。虚线表示去除点球的预期进球（一般为0.75左右）后球员的运动战的累计预期进球。", "The upper chart compares each player's accumulated xG (horizontal axis) with their receiving xThreat (vertical axis). It examines how much a player contributes to goals when the support of teammates gives them a higher expected threat, or in other words how well they convert chances into goals. The dashed line marks accumulated open-play xG with penalties removed (usually around 0.75).")}

{tr("下图为球员的累积的接球预期威胁（纵轴）与出球预期威胁（横轴）的散点比较图，旨在分析比较球队创造威胁时球员所扮演的角色，虚线下方为给队友创造机会，即进攻制造者；虚线上方为获得队友支持从而威胁进攻，即威胁承接者。越靠近虚线并且越靠近右上角，则表示球员在进攻中起到更重要的作用。", "The lower chart compares each player's accumulated receiving xThreat (vertical axis) with their outgoing xThreat (horizontal axis), showing the role they play when the team creates threat. Below the dashed line a player creates chances for teammates (a chance creator); above it they are supported by teammates and threaten the goal (a threat receiver). The closer a player is to the dashed line and to the top-right corner, the more important their role in attack.")}

{scatter_sections}

# {tr("附录", "Appendix")}

## {tr("个人表现", "Individual performance")}

{PAGE_BREAK}

{appendix_tables}

## {tr("传球矩阵", "Passing matrix")}

{matrix_figures}

## {tr("场地坐标", "Pitch coordinates")}

{running_header_marker(tr("附录", "Appendix"))}

{pitch}
"""


def match_score(markdown: str) -> tuple[int, int]:
    """The two goal totals from the 1.1 stats table (penalty goals included)."""
    for line in markdown.splitlines():
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) == 3 and ("进球" in cells[1] or "Goals" in cells[1]):
            scores = [re.match(r"\*{0,2}(\d+)", cell) for cell in (cells[0], cells[2])]
            if all(scores):
                return int(scores[0].group(1)), int(scores[1].group(1))
    raise SystemExit("Cannot find the goals row in the stats table")


_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def cover_date() -> str:
    """The cover date: ctex's ``\\today`` in Chinese, spelled out in English."""
    if is_chinese():
        return r"\today"
    today = date.today()
    return f"{today.day} {_MONTHS[today.month - 1]} {today.year}"


def write_overleaf_zip(
    zip_path: Path,
    tex: Path,
    figs_dir: Path,
    report_dir: Path,
) -> int:
    """Zip the .tex, its sibling ``latexmkrc`` and the figure folder for Overleaf.

    Entries mirror the layout the .tex expects: the document at the project
    root, ``figs/`` beside it. Overleaf reads a project-root ``latexmkrc`` and
    compiles with XeLaTeX, so it is included when present. Returns the number
    of files archived.
    """
    entries: list[tuple[Path, str]] = [(tex, tex.name)]
    latexmkrc = tex.parent / "latexmkrc"
    if latexmkrc.is_file():
        entries.append((latexmkrc, latexmkrc.name))
    for figure in sorted(p for p in figs_dir.rglob("*") if p.is_file()):
        try:
            arcname = figure.relative_to(report_dir).as_posix()
        except ValueError:  # --figs outside the .tex folder: keep the default name.
            arcname = (Path("figs") / figure.relative_to(figs_dir)).as_posix()
        entries.append((figure, arcname))

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as archive:
        for path, arcname in entries:
            if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                info = zipfile.ZipInfo.from_file(path, arcname)
                info.compress_type = zipfile.ZIP_STORED
                with open(path, "rb") as source, archive.open(info, "w") as target:
                    shutil.copyfileobj(source, target)
            else:
                archive.write(
                    path,
                    arcname,
                    compress_type=zipfile.ZIP_DEFLATED,
                    compresslevel=9,
                )
    return len(entries)


def build(
    target: Path,
    figs: Path | None,
    events: Path | None = None,
    artifacts: Path | None = None,
    match_stats_dir: Path | None = None,
    zip_path: Path | None = None,
) -> tuple[int, int, Path, int]:
    global ARTIFACT_DIR, MATCH_STATS_DIR, REPORT_DIR
    ARTIFACT_DIR = _resolve(artifacts or default_artifact_dir())
    MATCH_STATS_DIR = _resolve(match_stats_dir or default_match_stats_dir())
    target = _resolve(target)
    REPORT_DIR = target.parent
    events_path = (
        _resolve(events) if events is not None
        else default_events().resolve()
    )

    figs_dir = _resolve(figs) if figs is not None else target.parent / "figs"
    figs_dir.mkdir(parents=True, exist_ok=True)
    converter = Converter(REPORT_DIR, REPORT_DIR, figs_dir)

    # Draw the appendix template beside the .tex so its relative image path
    # resolves, then drop the scratch folder once the figure has been copied
    # (and shrunk) into figs/.
    scratch = Path(tempfile.mkdtemp(prefix=".report_build_", dir=REPORT_DIR))
    try:
        lang = "zh" if is_chinese() else "en"
        pitch_src = scratch / (
            "pitch_points.png" if lang == "zh" else "pitch_points_en.png"
        )
        draw_pitch_points(lang, pitch_src)
        markdown = report_markdown(events_path, pitch_src)
        body = converter.convert(markdown)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    # Drop figure copies the current report no longer references (e.g. the
    # opponent's figures after switching report.focus_team), so figs/ and the
    # Overleaf archive hold exactly the report's own figures.
    for stale in sorted(
        p for p in figs_dir.rglob("*")
        if p.is_file() and p.resolve() not in converter.used_figs
    ):
        stale.unlink()

    teams = report_focus_teams()
    if len(teams) == 1:
        score_label = tr("报告球队：", "Team:")
        lineup = tex_escape(team_label(teams[0]))
    else:
        goals1, goals2 = match_score(markdown)
        score_label = tr("比赛比分：", "Score:")
        lineup = (
            f"{tex_escape(team_label('1'))}\\ {goals1} : {goals2}\\ "
            f"{tex_escape(team_label('2'))}"
        )
    # 比赛时间 comes from input/config.json (report.match_time); an unset value
    # prints an em dash rather than an empty label.
    when = tex_escape(match_time()) or r"\textemdash{}"
    replacements = {
        "@@RUNNING_HEADER@@": tr("数据分析 · 比赛分析报告",
                                "Data analysis · Match report"),
        "@@PDF_TITLE@@": tr("比赛分析报告", "Match report"),
        "@@COVER_TITLE@@": tr("数据分析", "Data analysis"),
        "@@COVER_SUBTITLE@@": tr("比赛分析报告", "Match report"),
        "@@CONTENTS_NAME@@": tr("目录", "Contents"),
        "@@LABEL_TIME@@": tr("比赛时间：", "Match time:"),
        "@@LABEL_SCORE@@": score_label,
        "@@LABEL_AUTHOR@@": tr("报告撰写人：", "Author:"),
        "@@LABEL_DATE@@": tr("编写日期：", "Date:"),
        "@@AUTHOR@@": "吉礼鸿",
        "@@COVER_DATE@@": cover_date(),
        "@@MATCH_TIME@@": when,
        "@@SCORE@@": lineup,
    }
    text = PREAMBLE
    for placeholder, value in replacements.items():
        text = text.replace(placeholder, value)
    text += "\n" + body + "\n\n\\end{document}\n"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")

    # The Overleaf upload is rebuilt from the files just written, so it never
    # goes stale against the .tex or the figure folder.
    archive = (
        _resolve(zip_path)
        if zip_path is not None
        else target.with_name(target.stem + "_overleaf.zip")
    )
    archived = write_overleaf_zip(archive, target, figs_dir, REPORT_DIR)
    return len(text), converter.copied, archive, archived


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
        help="Scored event CSV (default: the scored copy of the input CSV, "
        "else the input CSV itself).",
    )
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=None,
        help="Folder with the passing-network figures and CSVs "
        "(default: <root>/output/passing_network).",
    )
    parser.add_argument(
        "--match-stats",
        type=Path,
        default=None,
        help="Folder with the match-level figures "
        "(default: <root>/output/match_stats).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="LaTeX file to write (default: <root>/output/report/report.tex).",
    )
    parser.add_argument(
        "--figs",
        type=Path,
        default=None,
        help="Folder for the ASCII-named figure copies "
        "(default: <out folder>/figs).",
    )
    parser.add_argument(
        "--zip",
        type=Path,
        default=None,
        help="Overleaf zip to write, holding the .tex, figs/ and (when present) "
        "latexmkrc (default: <out stem>_overleaf.zip beside the .tex).",
    )
    args = parser.parse_args()
    workspace.configure(args.root)

    target = _resolve(args.out) if args.out is not None else default_target()
    events = _resolve(args.events) if args.events is not None else None
    chars, copied, archive, archived = build(
        target,
        _resolve(args.figs) if args.figs is not None else None,
        events=events,
        artifacts=_resolve(args.artifacts) if args.artifacts is not None else None,
        match_stats_dir=(
            _resolve(args.match_stats) if args.match_stats is not None else None
        ),
        zip_path=_resolve(args.zip) if args.zip is not None else None,
    )
    events_path = events if events is not None else default_events().resolve()
    print(f"Event CSV: {events_path}")
    print(f"LaTeX    : {target} ({chars} chars)")
    print(f"Figures  : {target.parent / 'figs'} ({copied} copied)")
    print(f"Overleaf : {archive} ({archived} files)")


if __name__ == "__main__":
    main()
