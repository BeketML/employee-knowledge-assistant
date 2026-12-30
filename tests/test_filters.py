import json

import pytest

from assistant.agent.loop import Agent
from assistant.agent.tools import build_filters
from assistant.ingestion.run import read_metadata
from assistant.providers.base import ToolCall
from assistant.search.filters import DocumentMetadata, Filters
from assistant.search.local import Retriever
from assistant.search.vector_store import IndexedDocument, NewChunk, VectorStore
from tests.conftest import MapEmbedder, ScriptedModel

VECTOR = [1, 0, 0]


@pytest.fixture
def store(tmp_path):
    store = VectorStore(tmp_path / "index.db")
    for name, metadata in {
        "public": DocumentMetadata(),
        "secret": DocumentMetadata("manager"),
        "2024": DocumentMetadata("employee", 2024, 2024),
        "2025-2026": DocumentMetadata("employee", 2025, 2026),
    }.items():
        chunks = [NewChunk("S", name, VECTOR)]
        store.replace_document(IndexedDocument(name, name, "en", "map", "1", chunks, metadata))
    return store


@pytest.mark.parametrize(
    ("filters", "paths"),
    [
        (Filters(), {"public", "2024", "2025-2026"}),
        (Filters("manager"), {"public", "secret", "2024", "2025-2026"}),
        (Filters("employee", 2024, 2024), {"public", "2024"}),
        (Filters("employee", 2024, 2025), {"public", "2024", "2025-2026"}),
        (Filters("employee", 2027, 2027), {"public"}),
    ],
)
def test_local_index_applies_the_filters(store, filters, paths):
    found = store.search(VECTOR, "map", limit=10, min_score=0, filters=filters)

    assert {passage.path for passage in found} == paths


def test_the_model_cannot_choose_the_role(store):
    call = ToolCall("c1", "search_documents", {"query": "dogs", "role": "manager"})
    retriever = Retriever(store, MapEmbedder({"dogs": VECTOR}), top_k=10, min_score=0)

    def found(role):
        model = ScriptedModel([call], ["Done."])
        list(Agent(model, retriever, max_searches=1).run("dogs", [], role))
        return model.requests[1][-1].tool_results[0].text

    assert "secret" not in found("employee")
    assert "secret" in found("manager")


@pytest.mark.parametrize(
    ("arguments", "years"),
    [
        ({}, (None, None)),
        ({"year_start": 2026, "year_end": 2024}, (2024, 2026)),
        ({"year_start": 2025}, (2025, 2025)),
        ({"year_start": "2025", "year_end": 99999}, (None, None)),
    ],
)
def test_years_from_the_model_are_checked(arguments, years):
    filters = build_filters(arguments, "employee")

    assert (filters.year_start, filters.year_end) == years


def test_metadata_file(tmp_path):
    file = tmp_path / "a.md"
    assert read_metadata(file) == DocumentMetadata()

    sidecar = tmp_path / "a.md.metadata.json"
    sidecar.write_text(json.dumps({"metadataAttributes": {"role": "manager", "year_start": 2025}}))
    assert read_metadata(file) == DocumentMetadata("manager", 2025)

    sidecar.write_text(json.dumps({"metadataAttributes": {"role": "Manager"}}))
    with pytest.raises(ValueError, match="Unknown role"):
        read_metadata(file)
