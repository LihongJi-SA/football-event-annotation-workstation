"""Two-language text for the figures and the report.

The match workspace's config file, ``<root>/input/config.json``, picks the
output language with its top-level ``language`` key: ``0`` (or
``"english"``) for English, ``1`` (or ``"chinese"``) for Chinese. Every
user-visible string the report pipeline writes — figure titles, axis labels,
legends and the report's own headings and tables — is chosen through ``tr``
so one key flips the whole output:

    from i18n import tr

    ax.set_xlabel(tr("比赛时间（分钟）", "Match time (minutes)"))

Figures and the report are generated in one language per run: switching the
key means re-running ``scripts/generate_passing_network.py`` (which redraws
every figure) before the report builders.
"""

from config import LANGUAGE_ZH, language

__all__ = ["is_chinese", "tr", "language"]


def is_chinese() -> bool:
    """True when the configured language is Chinese."""
    return language() == LANGUAGE_ZH


def tr(chinese: str, english: str) -> str:
    """The Chinese text when Chinese is configured, else the English text."""
    return chinese if is_chinese() else english
