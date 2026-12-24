-- Store the template definition version used by each event so later template
-- edits cannot make historical event values ambiguous.

ALTER TABLE events ADD COLUMN template_snapshot_json TEXT;
