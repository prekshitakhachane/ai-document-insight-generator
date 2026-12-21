"""Conversation session history persistence service."""

import json
import logging
import os
import uuid
from pathlib import Path
from tempfile import NamedTemporaryFile

from app.core.exceptions import SessionNotFoundError
from app.models.schemas import SessionTurn, SourceReference

logger = logging.getLogger(__name__)


class SessionService:
    """Manages Q&A session turns with atomic JSON persistence."""

    def __init__(self, sessions_path: Path) -> None:
        self._sessions_path = sessions_path
        self._sessions_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_all(self) -> dict[str, list[dict]]:
        if not self._sessions_path.exists():
            return {}
        raw = self._sessions_path.read_text(encoding="utf-8").strip()
        if not raw:
            return {}
        return json.loads(raw)

    def _save_all(self, data: dict[str, list[dict]]) -> None:
        self._sessions_path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=self._sessions_path.parent,
            delete=False,
            suffix=".tmp",
        ) as tmp:
            json.dump(data, tmp, indent=2, default=str)
            tmp_path = Path(tmp.name)
        os.replace(tmp_path, self._sessions_path)

    def get_turns(self, session_id: str) -> list[SessionTurn]:
        """Return turns for a session, or raise SessionNotFoundError."""
        all_sessions = self._load_all()
        if session_id not in all_sessions:
            raise SessionNotFoundError(session_id)
        return [SessionTurn.model_validate(item) for item in all_sessions[session_id]]

    def get_turns_or_empty(self, session_id: str | None) -> tuple[str, list[SessionTurn]]:
        """Return (session_id, existing_turns) creating a new session ID if omitted."""
        if not session_id:
            return str(uuid.uuid4()), []
        all_sessions = self._load_all()
        raw_turns = all_sessions.get(session_id, [])
        return session_id, [SessionTurn.model_validate(item) for item in raw_turns]

    def add_turn(
        self,
        session_id: str,
        question: str,
        answer: str,
        sources: list[SourceReference],
    ) -> SessionTurn:
        """Append a Q&A turn to the specified session."""
        turn = SessionTurn(question=question, answer=answer, sources=sources)
        all_sessions = self._load_all()
        all_sessions.setdefault(session_id, []).append(turn.model_dump(mode="json"))
        self._save_all(all_sessions)
        return turn

    def delete_session(self, session_id: str) -> None:
        """Delete a session's conversation history or raise SessionNotFoundError."""
        all_sessions = self._load_all()
        if session_id not in all_sessions:
            raise SessionNotFoundError(session_id)
        del all_sessions[session_id]
        self._save_all(all_sessions)
        logger.info("Deleted session %s", session_id)
