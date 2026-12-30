"""Conversation history in memory."""

from collections import OrderedDict, deque
from threading import Lock
from typing import Any
from uuid import UUID

from assistant.agent.citations import remove_citations
from assistant.history.base import to_messages
from assistant.providers.base import Message


class MemorySessionStore:
    """For the demo and for one process. The history is lost after a restart."""

    def __init__(self, max_turns: int, max_sessions: int) -> None:
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[UUID, deque[tuple[str, str]]] = OrderedDict()
        self._lock = Lock()

    def history(self, session_id: UUID) -> list[Message]:
        with self._lock:
            turns = list(self._sessions.get(session_id, ()))
        return to_messages(turns)

    def add_turn(
        self, session_id: UUID, question: str, answer: str, details: dict[str, Any] | None = None
    ) -> None:
        answer = remove_citations(answer)
        with self._lock:
            self._sessions.setdefault(session_id, deque(maxlen=self._max_turns)).append((question, answer))
            self._sessions.move_to_end(session_id)
            if len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)  # the session that was not used for the longest time
