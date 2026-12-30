"""Search in the language of the query first, then in all languages."""

from dataclasses import dataclass
from typing import Protocol

from assistant.filters import EMPLOYEE, Filters
from assistant.language import detect_language
from assistant.providers.base import Embedder
from assistant.store import Passage, VectorStore


@dataclass(frozen=True)
class SearchResult:
    passages: list[Passage]
    embedding_tokens: int


class Searcher(Protocol):
    """What the agent needs from a search. The local index and the knowledge base implement it."""

    model_id: str

    def is_ready(self) -> bool: ...

    def search(self, query: str, filters: Filters = EMPLOYEE) -> SearchResult: ...


class Retriever:
    def __init__(self, store: VectorStore, embedder: Embedder, top_k: int, min_score: float) -> None:
        self.store = store
        self.embedder = embedder
        self.model_id = embedder.model_id
        self._top_k = top_k
        self._min_score = min_score

    def is_ready(self) -> bool:
        return self.store.count_chunks(self.model_id) > 0

    def search(self, query: str, filters: Filters = EMPLOYEE) -> SearchResult:
        embedding = self.embedder.embed(query)
        for language in (detect_language(query), None):
            passages = self.store.search(
                embedding.vector, self.model_id, self._top_k, self._min_score, language, filters
            )
            if passages:
                break
        return SearchResult(passages, embedding.tokens)
