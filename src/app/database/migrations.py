from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

MIGRATIONS_DIR = Path(__file__).resolve().parent / "migrations"


@dataclass(frozen=True)
class Migration:
    version: int
    name: str
    sql: str


def _migration_files() -> list[Path]:
    if not MIGRATIONS_DIR.is_dir():
        return []
    return sorted(MIGRATIONS_DIR.glob("*.sql"), key=lambda path: path.name)


def _load_migrations() -> list[Migration]:
    migrations: list[Migration] = []
    for path in _migration_files():
        prefix, _, rest = path.stem.partition("_")
        if not prefix.isdigit():
            raise ValueError(f"Migration filename must start with a numeric version: {path.name}")
        migrations.append(
            Migration(
                version=int(prefix),
                name=rest or path.stem,
                sql=path.read_text(encoding="utf-8"),
            )
        )
    versions = [migration.version for migration in migrations]
    if len(versions) != len(set(versions)):
        raise ValueError("Duplicate migration versions")
    return migrations


MIGRATIONS: list[Migration] = _load_migrations()


def _split_statements(script: str) -> list[str]:
    statements: list[str] = []
    buffer = ""
    for line in script.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("--") and not buffer.strip():
            continue
        for character in line:
            buffer += character
            if character == ";" and sqlite3.complete_statement(buffer):
                if buffer.strip():
                    statements.append(buffer.strip())
                buffer = ""
    if buffer.strip() and not buffer.strip().startswith("--"):
        raise ValueError(f"Incomplete SQL statement in migration script: {buffer.strip()[:80]!r}")
    return statements


def _ensure_migrations_table(connection: sqlite3.Connection) -> None:
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at TEXT NOT NULL
        )
        """
    )


def current_version(connection: sqlite3.Connection) -> int:
    row = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'schema_migrations'"
    ).fetchone()
    if row is None:
        return 0
    result = connection.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
    return int(result[0]) if result and result[0] is not None else 0


def apply_migrations(
    connection: sqlite3.Connection, migrations: list[Migration] | None = None
) -> list[int]:
    pending_source = MIGRATIONS if migrations is None else migrations
    _ensure_migrations_table(connection)
    applied = {
        int(row[0])
        for row in connection.execute("SELECT version FROM schema_migrations").fetchall()
    }
    newly_applied: list[int] = []
    for migration in sorted(pending_source, key=lambda item: item.version):
        if migration.version in applied:
            continue
        now = datetime.now(UTC).isoformat(timespec="seconds")
        connection.execute("BEGIN IMMEDIATE")
        try:
            for statement in _split_statements(migration.sql):
                connection.execute(statement)
            connection.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (migration.version, migration.name, now),
            )
        except Exception:
            connection.rollback()
            raise
        else:
            connection.commit()
        newly_applied.append(migration.version)
    return newly_applied
