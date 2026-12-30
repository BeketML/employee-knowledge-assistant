from uuid import uuid4

from assistant.history.memory import MemorySessionStore
from assistant.providers.base import Message


def test_only_the_last_turns_are_kept_without_citations():
    sessions = MemorySessionStore(max_turns=2, max_sessions=10)
    session_id = uuid4()
    for number in range(3):
        sessions.add_turn(session_id, f"question {number}", f"answer {number} [1, 2].")

    assert sessions.history(session_id) == [
        Message("user", "question 1"),
        Message("assistant", "answer 1."),
        Message("user", "question 2"),
        Message("assistant", "answer 2."),
    ]


def test_oldest_session_is_removed():
    sessions = MemorySessionStore(max_turns=2, max_sessions=1)
    first, second = uuid4(), uuid4()
    sessions.add_turn(first, "q", "a")
    sessions.add_turn(second, "q", "a")

    assert sessions.history(first) == []
    assert len(sessions.history(second)) == 2
