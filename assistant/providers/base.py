"""The two interfaces that a model provider implements, and their data types."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, Literal, Protocol


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class ToolResult:
    call_id: str
    text: str


@dataclass(frozen=True)
class Message:
    role: Literal["user", "assistant"]
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()


@dataclass(frozen=True)
class Usage:
    input_tokens: int
    output_tokens: int


class OutputLimitReached:
    """The model stopped at the output limit, so its text is not complete."""


StreamItem = str | ToolCall | Usage | OutputLimitReached


@dataclass(frozen=True)
class Embedding:
    vector: list[float]  # unit length, so the dot product is the cosine similarity
    tokens: int


class ProviderError(Exception):
    """A call to a model or to another cloud service failed. The code is safe for logs."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class ChatModel(Protocol):
    model_id: str

    def stream(self, system: str, messages: list[Message], tools: list[Tool]) -> Iterator[StreamItem]:
        """Yield pieces of text, complete tool calls, the token usage and a sign that the text was cut."""
        ...


class Embedder(Protocol):
    model_id: str

    def embed(self, text: str) -> Embedding: ...
