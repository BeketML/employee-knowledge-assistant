"""The interface of a search, and its data types."""

from dataclasses import dataclass
from typing import Protocol

from assistant.search.filters import EMPLOYEE, Filters


@dataclass(frozen=True)
class Passage:
    chunk_id: int | str
    path: str
    title: str
    section: str
    language: str
    text: str
    score: float


@dataclass(frozen=True)
class SearchResult:
    passages: list[Passage]
    embedding_tokens: int


class Searcher(Protocol):
    """What the agent needs from a search. The local index and the knowledge base implement it."""

    model_id: str

    def is_ready(self) -> bool: ...

    def search(self, query: str, filters: Filters = EMPLOYEE) -> SearchResult: ...
