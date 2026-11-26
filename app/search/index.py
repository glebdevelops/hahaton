import sqlite3

from app.search.terms import literal, stemmed

SCHEMA = """
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS search_index_versions (version INTEGER PRIMARY KEY);
CREATE TABLE IF NOT EXISTS search_fragment_keys (
    id INTEGER PRIMARY KEY,
    fragment_id TEXT NOT NULL UNIQUE
);
CREATE VIRTUAL TABLE IF NOT EXISTS fragment_fts USING fts5(
    body, titles, filename, directorate, numbers,
    body_stems, title_stems, filename_stems, directorate_stems,
    tokenize = 'unicode61 remove_diacritics 0'
);
CREATE VIEW IF NOT EXISTS search_index_source AS
WITH source AS (
    SELECT k.id AS fragment_rowid, f.document_id, f.text, d.filename, d.directorate,
           (SELECT group_concat(search_literal(json_extract(s.value, '$.title')), ' z ')
              FROM json_each(f.sections) s) AS titles,
           (SELECT group_concat(search_stems(json_extract(s.value, '$.title')), ' z ')
              FROM json_each(f.sections) s) AS title_stems,
           (SELECT group_concat(search_literal(json_extract(s.value, '$.number')), ' z ')
              FROM json_each(f.sections) s WHERE json_extract(s.value, '$.number') IS NOT NULL) AS section_numbers,
           f.clause_number
      FROM search_fragment_keys k
      JOIN fragments f ON f.id = k.fragment_id
      JOIN documents d ON d.id = f.document_id
)
SELECT fragment_rowid, document_id, search_literal(text) AS body,
       coalesce(titles, '') AS titles, search_literal(filename) AS filename,
       search_literal(directorate) AS directorate,
       search_literal(coalesce(clause_number, '')) || ' z ' || coalesce(section_numbers, '') AS numbers,
       search_stems(text) AS body_stems, coalesce(title_stems, '') AS title_stems,
       search_stems(filename) AS filename_stems, search_stems(directorate) AS directorate_stems
FROM source;
CREATE TRIGGER IF NOT EXISTS search_fragment_insert AFTER INSERT ON fragments BEGIN
    INSERT INTO search_fragment_keys (fragment_id) VALUES (NEW.id);
    INSERT INTO fragment_fts (rowid, body, titles, filename, directorate, numbers,
                              body_stems, title_stems, filename_stems, directorate_stems)
    SELECT fragment_rowid, body, titles, filename, directorate, numbers,
           body_stems, title_stems, filename_stems, directorate_stems
      FROM search_index_source WHERE fragment_rowid = (SELECT id FROM search_fragment_keys WHERE fragment_id = NEW.id);
END;
CREATE TRIGGER IF NOT EXISTS search_fragment_delete AFTER DELETE ON fragments BEGIN
    DELETE FROM fragment_fts WHERE rowid = (SELECT id FROM search_fragment_keys WHERE fragment_id = OLD.id);
    DELETE FROM search_fragment_keys WHERE fragment_id = OLD.id;
END;
CREATE TRIGGER IF NOT EXISTS search_fragment_update AFTER UPDATE ON fragments BEGIN
    DELETE FROM fragment_fts WHERE rowid = (SELECT id FROM search_fragment_keys WHERE fragment_id = OLD.id);
    UPDATE search_fragment_keys SET fragment_id = NEW.id WHERE fragment_id = OLD.id;
    INSERT INTO fragment_fts (rowid, body, titles, filename, directorate, numbers,
                              body_stems, title_stems, filename_stems, directorate_stems)
    SELECT fragment_rowid, body, titles, filename, directorate, numbers,
           body_stems, title_stems, filename_stems, directorate_stems
      FROM search_index_source WHERE fragment_rowid = (SELECT id FROM search_fragment_keys WHERE fragment_id = NEW.id);
END;
CREATE TRIGGER IF NOT EXISTS search_document_update AFTER UPDATE OF filename, directorate ON documents BEGIN
    DELETE FROM fragment_fts WHERE rowid IN (SELECT k.id FROM search_fragment_keys k
      JOIN fragments f ON f.id = k.fragment_id WHERE f.document_id = NEW.id);
    INSERT INTO fragment_fts (rowid, body, titles, filename, directorate, numbers,
                              body_stems, title_stems, filename_stems, directorate_stems)
    SELECT fragment_rowid, body, titles, filename, directorate, numbers,
           body_stems, title_stems, filename_stems, directorate_stems
      FROM search_index_source WHERE document_id = NEW.id;
END;
INSERT INTO search_fragment_keys (fragment_id)
SELECT id FROM fragments WHERE NOT EXISTS (SELECT 1 FROM search_index_versions WHERE version = 1);
INSERT INTO fragment_fts (rowid, body, titles, filename, directorate, numbers,
                              body_stems, title_stems, filename_stems, directorate_stems)
SELECT fragment_rowid, body, titles, filename, directorate, numbers,
       body_stems, title_stems, filename_stems, directorate_stems
  FROM search_index_source WHERE NOT EXISTS (SELECT 1 FROM search_index_versions WHERE version = 1);
INSERT OR IGNORE INTO search_index_versions VALUES (1);
COMMIT;
"""


def configure(connection: sqlite3.Connection) -> None:
    connection.create_function("search_literal", 1, literal, deterministic=True)
    connection.create_function("search_stems", 1, stemmed, deterministic=True)


def initialize(connection: sqlite3.Connection) -> None:
    try:
        connection.executescript(SCHEMA)
    except sqlite3.OperationalError as exc:
        if "no such module: fts5" in str(exc):
            raise RuntimeError("Search requires SQLite built with FTS5 support") from exc
        raise
