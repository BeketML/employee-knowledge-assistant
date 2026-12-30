from collections.abc import Iterator

import pytest

from assistant.providers.base import Embedding, Message, Tool, ToolCall, Usage
from assistant.search.filters import DocumentMetadata
from assistant.search.vector_store import IndexedDocument, NewChunk, VectorStore


class ScriptedModel:
    """Plays prepared steps. Each step is the list of items that the model streams."""

    model_id = "scripted"

    def __init__(self, *steps: list[str | ToolCall | Usage]) -> None:
        self.steps = list(steps)
        self.requests: list[list[Message]] = []

    def stream(self, system: str, messages: list[Message], tools: list[Tool]) -> Iterator:
        self.requests.append(list(messages))
        yield from self.steps.pop(0)


class MapEmbedder:
    """Returns a known vector for each text, so the scores in the tests are exact."""

    model_id = "map"

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = vectors

    def embed(self, text: str) -> Embedding:
        return Embedding(self.vectors[text], tokens=5)


@pytest.fixture
def store(tmp_path) -> VectorStore:
    """One English and one Russian document. Their vectors have the directions x and y."""
    store = VectorStore(tmp_path / "index.db")
    dogs = NewChunk("Dogs", "Dogs are welcome on Friday.", [1, 0, 0])
    lunch = NewChunk("Обед", "Обед в 13:00.", [0, 1, 0])
    store.replace_document(IndexedDocument("en/pets.md", "Pets", "en", "map", "1", [dogs]))
    store.replace_document(IndexedDocument("ru/food.md", "Питание", "ru", "map", "1", [lunch]))
    return store


@pytest.fixture
def restricted_store(tmp_path) -> VectorStore:
    """Documents for different roles and years. All of them have the same vector."""
    store = VectorStore(tmp_path / "index.db")
    for name, metadata in {
        "public": DocumentMetadata(),
        "secret": DocumentMetadata("manager"),
        "2024": DocumentMetadata("employee", 2024, 2024),
        "2025-2026": DocumentMetadata("employee", 2025, 2026),
    }.items():
        chunks = [NewChunk("S", name, [1, 0, 0])]
        store.replace_document(IndexedDocument(name, name, "en", "map", "1", chunks, metadata))
    return store
