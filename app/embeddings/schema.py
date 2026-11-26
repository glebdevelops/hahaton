import hashlib


def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


SCHEMA = """
CREATE TABLE IF NOT EXISTS fragment_embeddings (
    fragment_id TEXT NOT NULL REFERENCES fragments(id) ON DELETE CASCADE,
    document_id TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dimension INTEGER NOT NULL CHECK (dimension > 0),
    vector BLOB NOT NULL CHECK (typeof(vector) = 'blob' AND length(vector) = 4 * dimension),
    text_hash TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (fragment_id, model)
);
CREATE INDEX IF NOT EXISTS fragment_embeddings_model ON fragment_embeddings(model, dimension);
CREATE INDEX IF NOT EXISTS fragment_embeddings_document ON fragment_embeddings(document_id);
CREATE TRIGGER IF NOT EXISTS invalidate_embedding_on_text_change
AFTER UPDATE OF text ON fragments WHEN OLD.text <> NEW.text BEGIN
    DELETE FROM fragment_embeddings WHERE fragment_id = OLD.id;
END;
"""


def preserve_current(connection, document_id):
    # The existing importer replaces all blocks; retain vectors whose input is identical.
    connection.execute("""
        CREATE TEMP TABLE retained_embeddings AS
        SELECT e.* FROM fragment_embeddings e
        JOIN fragments f ON f.id = e.fragment_id
        WHERE e.document_id = ? AND e.text_hash = embedding_text_hash(f.text)
    """, (document_id,))


def restore_current(connection):
    connection.execute("""
        INSERT INTO fragment_embeddings
        SELECT e.* FROM retained_embeddings e
        JOIN fragments f ON f.id = e.fragment_id AND f.document_id = e.document_id
        WHERE e.text_hash = embedding_text_hash(f.text)
    """)
