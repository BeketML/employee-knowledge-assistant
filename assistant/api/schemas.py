"""Data types of the chat endpoint."""

from dataclasses import dataclass
from typing import Annotated
from uuid import UUID

from pydantic import BaseModel, StringConstraints

from assistant.search.filters import Role

MAX_MESSAGE_CHARS = 2000


class ChatRequest(BaseModel):
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS)
    ]
    session_id: UUID | None = None
    role: Role = "employee"


@dataclass(frozen=True)
class AnswerUsage:
    """Data of the `usage` event."""

    input_tokens: int
    output_tokens: int
    embedding_tokens: int
    cost_usd: float | None
