from __future__ import annotations

from pathlib import Path

import pytest

from app.annotation.event_model import EventRecord
from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateManager
from app.core.paths import CONFIG_DIR
from app.export.csv_export import (
    CsvExportError,
    CsvImportError,
    export_legacy_csv,
    parse_legacy_csv_file,
)

HEADER = "half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n"


@pytest.fixture
def schema():
    return load_event_schema()


@pytest.fixture
def lookup(schema):
    manager = TemplateManager(schema, CONFIG_DIR / "event_templates.json")
    return manager.maybe_get


def write_text_csv(path: Path, body: str, header: str = HEADER) -> None:
    path.write_bytes((header + body).encode("utf-8"))


def test_import_parses_legacy_time_aliases_and_blanks(tmp_path: Path, schema, lookup) -> None:
    path = tmp_path / "events.csv"
    write_text_csv(
        path,
        (
            "1,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
            "1,45.08,2,7,,,,,,Set Piece,\r\n"
            '1,97.49,1,9,10,20,,,," SHOT ",0\r\n'
            "1,53.1,2,3,105,0,4,0,68,cross,1\r\n"
        ),
    )
    records = parse_legacy_csv_file(path, schema, lookup)
    assert len(records) == 4
    assert [record.match_time_ms for record in records] == [
        920_000,
        45 * 60_000 + 8_000,
        97 * 60_000 + 49_000,
        53 * 60_000 + 10_000,
    ]
    assert records[0].from_x == 17.5 and records[0].to_y == 22.1
    assert records[0].frame_index is None
    assert records[0].score is None
    assert records[1].event_type == "set-piece"
    assert records[1].from_player == 7
    assert records[1].from_x is None and records[1].to_player is None
    assert records[2].event_type == "shot" and records[2].score == 0
    assert records[3].from_x == 105.0 and records[3].to_y == 68.0
    assert records[3].get_value("to_coordinates") == (0.0, 68.0)
    assert [record.template_version for record in records] == [3, 2, 2, 2]
    assert all(record.template_snapshot is not None for record in records)


def test_import_accepts_utf8_bom_and_colon_time(tmp_path: Path, schema, lookup) -> None:
    path = tmp_path / "bom.csv"
    body = "1,15:20,2,7,17.5,34.9,11,40.5,22.1,pass,\n"
    path.write_bytes(b"\xef\xbb\xbf" + (HEADER + body).encode("utf-8"))
    records = parse_legacy_csv_file(path, schema, lookup)
    assert len(records) == 1
    assert records[0].match_time_ms == 920_000


def test_import_accepts_trimmed_header_without_trailing_space(
    tmp_path: Path, schema, lookup
) -> None:
    path = tmp_path / "header.csv"
    header = "half,time,team,from,from_x,from_y,to,to_x,to_y,event,score\r\n"
    write_text_csv(path, "1,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n", header=header)
    records = parse_legacy_csv_file(path, schema, lookup)
    assert records[0].to_player == 11


@pytest.mark.parametrize(
    ("header", "message"),
    [
        (
            "half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score,extra\r\n",
            "unknown column header",
        ),
        ("half,time,team,from,from_x,from_y,to ,to_x,to_y,event\r\n", "missing required column"),
        (
            "half,half,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n",
            "duplicate column header",
        ),
        ("half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score,\r\n", "empty column header"),
    ],
)
def test_import_rejects_header_problems(
    tmp_path: Path, schema, lookup, header: str, message: str
) -> None:
    path = tmp_path / "bad_header.csv"
    write_text_csv(path, "1,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n", header=header)
    with pytest.raises(CsvImportError, match=message):
        parse_legacy_csv_file(path, schema, lookup)


def test_import_rejects_empty_and_missing_files(tmp_path: Path, schema, lookup) -> None:
    empty = tmp_path / "empty.csv"
    empty.write_bytes(b"")
    with pytest.raises(CsvImportError, match="file is empty"):
        parse_legacy_csv_file(empty, schema, lookup)
    with pytest.raises(CsvImportError, match="cannot read file"):
        parse_legacy_csv_file(tmp_path / "missing.csv", schema, lookup)


def test_import_collects_row_errors_and_rejects_file(tmp_path: Path, schema, lookup) -> None:
    path = tmp_path / "bad_rows.csv"
    write_text_csv(
        path,
        (
            "1,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
            "1,bad,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
            "1,20,9,7,17.5,34.9,11,40.5,22.1,pass,\r\n"
            "1,20,2,7,17.5,,11,40.5,22.1,pass,\r\n"
            "1,20,2,7,17.5,34.9,11,40.5,22.1,corner,1\r\n"
            "1,20,2,7,17.5,34.9,11,40.5,22.1,freekick,\r\n"
            "1,20,2,7,17.5,34.9,11,40.5,22.1,pass,0,extra\r\n"
            "1,20,2\r\n"
        ),
    )
    with pytest.raises(CsvImportError) as excinfo:
        parse_legacy_csv_file(path, schema, lookup)
    errors = excinfo.value.errors
    by_row: dict[int, list[tuple[str | None, str]]] = {}
    for error in errors:
        by_row.setdefault(error.row, []).append((error.field, error.message))
    assert by_row[3][0][0] == "time"
    assert "match time" in by_row[3][0][1]
    assert by_row[4] == [("team", "must be 1 or 2")]
    assert by_row[5] == [
        ("from_coordinates", "requires both x and y coordinates (or leave both blank)")
    ]
    assert by_row[6] == [("score", "only applies to pass, dribble, shot, cross, penalty events")]
    assert by_row[7][0][0] == "event"
    assert "Unknown event type" in by_row[7][0][1]
    assert by_row[8][0][1].startswith("expected 11 columns, found 12")
    assert by_row[9][0][1].startswith("expected 11 columns, found 3")


def test_import_missing_event_and_time(tmp_path: Path, schema, lookup) -> None:
    path = tmp_path / "blank_required.csv"
    write_text_csv(path, "1,,,,,,,,,,pass\r\n")
    with pytest.raises(CsvImportError) as excinfo:
        parse_legacy_csv_file(path, schema, lookup)
    messages = {error.field: error.message for error in excinfo.value.errors}
    assert messages["time"] == "is required"


def test_export_writes_exact_profile_and_roundtrips(tmp_path: Path, schema, lookup) -> None:
    records = [
        EventRecord(
            half=1,
            frame_index=1234,
            match_time_ms=920_000,
            event_type="pass",
            team=2,
            from_player=7,
            from_x=17.5,
            from_y=34.9,
            to_player=11,
            to_x=40.5,
            to_y=22.1,
        ),
        EventRecord(
            half=1,
            match_time_ms=45 * 60_000,
            event_type="shot",
            team=1,
            from_player=9,
            from_x=105.0,
            from_y=0.0,
            score=0,
        ),
        EventRecord(
            half=1,
            match_time_ms=45 * 60_000 + 8_000,
            event_type="cross",
            team=2,
            from_player=3,
            to_player=4,
            score=1,
        ),
        EventRecord(
            half=2,
            match_time_ms=97 * 60_000 + 40_000,
            event_type="penalty",
            team=1,
            from_player=10,
            score=1,
        ),
    ]
    output = tmp_path / "out.csv"
    assert export_legacy_csv(output, records, schema) == 4
    raw = output.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    lines = raw.split(b"\r\n")
    assert lines[0] == b"half,frame,time,team,from,from_x,from_y,to ,to_x,to_y,event,score"
    assert lines[1] == b"1,1234,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,"
    assert lines[2] == b"1,,45,1,9,105,0,,,,shot,0"
    assert lines[3] == b"1,,45.08,2,3,,,4,,,cross,1"
    assert lines[4] == b"2,,97.4,1,10,,,,,,penalty,1"
    assert lines[5] == b""
    assert not output.with_name(output.name + ".tmp").exists()

    reimported = parse_legacy_csv_file(output, schema, lookup)
    assert len(reimported) == len(records)
    for original, imported in zip(records, reimported, strict=True):
        original_data = original.to_dict()
        imported_data = imported.to_dict()
        for data in (original_data, imported_data):
            data.pop("template_snapshot")
            data.pop("template_version")
        assert original_data == imported_data


def test_import_new_frame_column_and_reject_invalid_frame(tmp_path: Path, schema, lookup) -> None:
    path = tmp_path / "frame.csv"
    header = "half,frame,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n"
    write_text_csv(
        path,
        "1,4321,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n1,,20,1,9,105,0,,,,shot,0\r\n",
        header=header,
    )
    records = parse_legacy_csv_file(path, schema, lookup)
    assert [record.frame_index for record in records] == [4321, None]

    bad = tmp_path / "bad_frame.csv"
    write_text_csv(
        bad,
        "1,-5,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n",
        header=header,
    )
    with pytest.raises(CsvImportError) as excinfo:
        parse_legacy_csv_file(bad, schema, lookup)
    assert excinfo.value.errors[0].field == "frame"


def test_export_refuses_to_drop_extra_attributes(tmp_path: Path, schema) -> None:
    record = EventRecord(
        half=1,
        match_time_ms=1000,
        event_type="pass",
        team=1,
        from_player=7,
        from_x=1.0,
        from_y=2.0,
        extra={"note": "important"},
    )
    output = tmp_path / "out.csv"
    with pytest.raises(CsvExportError, match="additional attribute"):
        export_legacy_csv(output, [record], schema)
    assert not output.exists()


def test_export_validates_records_and_keeps_existing_file_on_error(tmp_path: Path, schema) -> None:
    invalid = EventRecord(
        half=3,
        match_time_ms=-1,
        event_type="pass",
        team=1,
        from_player=7,
        from_x=200.0,
        from_y=2.0,
    )
    output = tmp_path / "out.csv"
    output.write_text("original", encoding="utf-8")
    with pytest.raises(CsvExportError) as excinfo:
        export_legacy_csv(output, [invalid], schema)
    assert any("half" in message for message in excinfo.value.errors)
    assert output.read_text(encoding="utf-8") == "original"


def test_custom_schema_csv_roundtrip_with_template(tmp_path: Path) -> None:
    from app.annotation.schema import parse_event_schema
    from app.annotation.templates import parse_templates

    raw = {
        "schema_version": 1,
        "event_types": {"choices": ["pass"], "aliases": {}},
        "fields": [
            {
                "name": "event",
                "label": "Event",
                "type": "enum",
                "required": True,
                "nullable": False,
                "source": "derived",
                "choices": ["pass"],
                "csv": {"legacy": {"columns": ["event"], "header": "event"}},
                "table": {"visible": True, "order": 0},
            },
            {
                "name": "note",
                "label": "Note",
                "type": "text",
                "csv": {"legacy": {"columns": ["note"], "header": "note"}},
                "template_config": {"required": True, "visible": True, "order": True},
            },
            {
                "name": "is_goal",
                "label": "Is goal",
                "type": "boolean",
                "csv": {"legacy": {"columns": ["is_goal"], "header": "is_goal"}},
                "template_config": {"visible": True, "order": True},
            },
        ],
        "csv_profiles": {
            "legacy": {
                "columns": ["event", "note", "is_goal"],
                "headers": {"event": "event", "note": "note", "is_goal": "is_goal"},
                "time_format": "legacy_dot",
                "encoding": "utf-8",
                "newline": "\r\n",
            }
        },
    }
    for field in raw["fields"]:
        field.setdefault("required", False)
        field.setdefault("nullable", True)
        field.setdefault("source", "manual" if field["name"] != "event" else "derived")
        field.setdefault("allowed_sources", [field["source"]])
    raw["fields"][0]["required"] = True
    raw["fields"][0]["nullable"] = False
    schema = parse_event_schema(raw)
    template_set = parse_templates(
        {
            "templates_format_version": 1,
            "templates": [
                {
                    "event_type": "pass",
                    "label": "Pass",
                    "version": 1,
                    "fields": [
                        {
                            "name": "event",
                            "required": True,
                            "visible": False,
                            "order": 0,
                            "source": "derived",
                            "default": None,
                            "auto_fill_on_select": False,
                        },
                        {
                            "name": "note",
                            "required": False,
                            "visible": True,
                            "order": 1,
                            "source": "manual",
                            "default": None,
                            "auto_fill_on_select": False,
                        },
                        {
                            "name": "is_goal",
                            "required": False,
                            "visible": True,
                            "order": 2,
                            "source": "manual",
                            "default": None,
                            "auto_fill_on_select": False,
                        },
                    ],
                }
            ],
        },
        schema,
    )
    lookup = template_set.get
    source = tmp_path / "custom.csv"
    source.write_bytes(b"event,note,is_goal\r\npass,hello,true\r\npass,,false\r\n")
    records = parse_legacy_csv_file(source, schema, lookup)
    assert len(records) == 2
    assert records[0].get_value("note") == "hello"
    assert records[0].get_value("is_goal") is True
    output = tmp_path / "out.csv"
    assert export_legacy_csv(output, records, schema) == 2
    assert output.read_bytes() == b"event,note,is_goal\r\npass,hello,true\r\npass,,false\r\n"
