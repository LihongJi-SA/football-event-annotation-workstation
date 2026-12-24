-- Initial schema for the annotation workstation.

CREATE TABLE projects (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    schema_version INTEGER NOT NULL DEFAULT 1,
    last_state_json TEXT
);

CREATE TABLE videos (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    half INTEGER NOT NULL CHECK (half IN (1, 2)),
    path TEXT NOT NULL,
    metadata_json TEXT,
    match_clock_anchor_ms INTEGER NOT NULL DEFAULT 0,
    calibration_json TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    UNIQUE (project_id, half)
);

CREATE TABLE templates (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
    event_type TEXT NOT NULL,
    version INTEGER NOT NULL,
    definition_json TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    UNIQUE (project_id, event_type, version)
);

CREATE TABLE events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    half INTEGER NOT NULL CHECK (half IN (1, 2)),
    match_time_ms INTEGER NOT NULL,
    video_elapsed_ms INTEGER,
    frame_index INTEGER,
    video_pts INTEGER,
    video_time_base TEXT,
    team INTEGER,
    from_player INTEGER,
    from_x REAL,
    from_y REAL,
    to_player INTEGER,
    to_x REAL,
    to_y REAL,
    event_type TEXT NOT NULL,
    score INTEGER,
    template_version INTEGER,
    extra_json TEXT,
    record_version INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX idx_events_project_time ON events(project_id, half, match_time_ms);
CREATE INDEX idx_events_project_type ON events(project_id, event_type);

CREATE TABLE event_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    project_id INTEGER NOT NULL REFERENCES projects(id) ON DELETE CASCADE,
    event_id INTEGER,
    entity_type TEXT NOT NULL,
    entity_id INTEGER,
    operation TEXT NOT NULL,
    before_json TEXT,
    after_json TEXT,
    created_at TEXT NOT NULL,
    undone INTEGER NOT NULL DEFAULT 0,
    redo_of INTEGER REFERENCES event_history(id),
    schema_version INTEGER
);

CREATE INDEX idx_event_history_project ON event_history(project_id, id);

CREATE TABLE app_state (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
