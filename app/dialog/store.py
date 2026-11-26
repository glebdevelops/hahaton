import hashlib
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID, uuid4

from app.database.repository import Repository
from app.dialog.models import ChatHistory, ChatResponse, DialogState, HistoryMessage

SCHEMA = """
CREATE TABLE IF NOT EXISTS dialog_sessions (
    id TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    last_message_at TEXT NOT NULL,
    revision INTEGER NOT NULL,
    state TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS dialog_messages (
    session_id TEXT NOT NULL REFERENCES dialog_sessions (id) ON DELETE CASCADE,
    sequence INTEGER NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    response TEXT,
    PRIMARY KEY (session_id, sequence)
);
"""


class SessionNotFound(Exception):
    pass


class SessionChanged(Exception):
    pass


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Session:
    id: UUID
    revision: int
    state: DialogState
    new_token: str | None = None


class DialogStore:
    def __init__(self, repository: Repository):
        self.repository = repository

    def initialize(self):
        with self.repository.connection() as connection:
            connection.executescript(SCHEMA)

    def open(self, session_id: UUID | None, token: str | None) -> Session:
        if session_id is None:
            return Session(uuid4(), 0, DialogState(), secrets.token_urlsafe(32))
        with self.repository.connection() as connection:
            row = self._authorized(connection, session_id, token)
        return Session(session_id, row["revision"], DialogState.model_validate_json(row["state"]))

    def history(self, session_id: UUID, token: str | None) -> ChatHistory:
        with self.repository.connection() as connection:
            connection.execute("BEGIN")
            row = self._authorized(connection, session_id, token)
            messages = connection.execute("""
                SELECT role, message, created_at, response FROM dialog_messages
                 WHERE session_id = ? ORDER BY sequence
            """, (str(session_id),)).fetchall()
        return ChatHistory(
            session_id=session_id, created_at=row["created_at"], last_message_at=row["last_message_at"],
            state=DialogState.model_validate_json(row["state"]),
            messages=[
                HistoryMessage(
                    role=message["role"], message=message["message"], created_at=message["created_at"],
                    response=ChatResponse.model_validate_json(message["response"]) if message["response"] else None,
                )
                for message in messages
            ],
        )

    def save(self, session: Session, message: str, response: ChatResponse, received_at: datetime) -> None:
        session_id = str(session.id)
        received = received_at.isoformat()
        completed = datetime.now(UTC).isoformat()
        state = response.state.model_dump_json()
        stored_response = response.model_dump_json(exclude={"session_token"})
        with self.repository.connection() as connection:
            if session.new_token is not None:
                connection.execute("""
                    INSERT INTO dialog_sessions (id, token_hash, created_at, last_message_at, revision, state)
                    VALUES (?, ?, ?, ?, 1, ?)
                """, (session_id, token_hash(session.new_token), received, completed, state))
            else:
                result = connection.execute("""
                    UPDATE dialog_sessions SET state = ?, last_message_at = ?, revision = revision + 1
                    WHERE id = ? AND revision = ?
                """, (state, completed, session_id, session.revision))
                if result.rowcount != 1:
                    raise SessionChanged
            connection.executemany("""
                INSERT INTO dialog_messages (session_id, sequence, role, message, created_at, response)
                VALUES (?, ?, ?, ?, ?, ?)
            """, [
                (session_id, session.revision * 2 + 1, "user", message, received, None),
                (session_id, session.revision * 2 + 2, "assistant", response.message, completed, stored_response),
            ])

    @staticmethod
    def _authorized(connection, session_id: UUID, token: str | None):
        if token is None or not 1 <= len(token) <= 128:
            raise SessionNotFound
        row = connection.execute("SELECT * FROM dialog_sessions WHERE id = ?", (str(session_id),)).fetchone()
        if row is None or not secrets.compare_digest(row["token_hash"], token_hash(token)):
            raise SessionNotFound
        return row
