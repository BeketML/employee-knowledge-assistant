"""The interface of the conversation history.

Search results are not stored for the model, only questions and answers. The answers are stored without
citations: passage numbers start again in each answer, so old numbers would confuse the model.
"""

from typing import Any, Protocol
from uuid import UUID

from assistant.providers.base import Message


class SessionStore(Protocol):
    def history(self, session_id: UUID) -> list[Message]: ...

    def add_turn(
        self, session_id: UUID, question: str, answer: str, details: dict[str, Any] | None = None
    ) -> None:
        """Save a turn. Only the DynamoDB store keeps the details."""
        ...


def to_messages(turns: list[tuple[str, str]]) -> list[Message]:
    return [
        message
        for question, answer in turns
        for message in (Message("user", question), Message("assistant", answer))
    ]
