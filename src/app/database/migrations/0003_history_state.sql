-- Persistent command history needs explicit redo invalidation and audit counters.
-- Existing history rows remain readable; original operations are never deleted.

ALTER TABLE event_history ADD COLUMN superseded INTEGER NOT NULL DEFAULT 0;
ALTER TABLE event_history ADD COLUMN undo_count INTEGER NOT NULL DEFAULT 0;
ALTER TABLE event_history ADD COLUMN redo_count INTEGER NOT NULL DEFAULT 0;

CREATE INDEX idx_event_history_project_state
    ON event_history(project_id, entity_type, superseded, undone, id);
