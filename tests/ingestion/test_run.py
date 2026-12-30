import json

import pytest

from assistant.ingestion.run import ingest, main, read_metadata
from assistant.providers.fake import FakeEmbedder
from assistant.search.filters import DocumentMetadata
from assistant.search.vector_store import VectorStore


@pytest.fixture
def handbook(tmp_path):
    folder = tmp_path / "handbook"
    (folder / "en").mkdir(parents=True)
    (folder / "en" / "pets.md").write_text("# Pets\n\n## Dogs\n\nOn Friday.", encoding="utf-8")
    (folder / "en" / "food.md").write_text("# Food\n\n## Lunch\n\nAt noon.", encoding="utf-8")
    return folder


def test_second_run_changes_nothing(handbook, tmp_path):
    store = VectorStore(tmp_path / "index.db")

    first = ingest(handbook, store, FakeEmbedder(), max_chars=500)
    second = ingest(handbook, store, FakeEmbedder(), max_chars=500)

    assert (first.updated, first.unchanged) == (2, 0)
    assert (second.updated, second.unchanged) == (0, 2)
    assert store.count_chunks("fake-embeddings") == 2


def test_changed_and_deleted_documents(handbook, tmp_path):
    store = VectorStore(tmp_path / "index.db")
    ingest(handbook, store, FakeEmbedder(), max_chars=500)
    (handbook / "en" / "pets.md").write_text("# Pets\n\n## Cats\n\nNever.", encoding="utf-8")
    (handbook / "en" / "food.md").unlink()

    report = ingest(handbook, store, FakeEmbedder(), max_chars=500)

    assert (report.updated, report.unchanged, report.deleted) == (1, 0, 1)
    passages = store.search(FakeEmbedder().embed("cats").vector, "fake-embeddings", limit=5, min_score=-1)
    assert [passage.section for passage in passages] == ["Cats"]


def test_empty_folder_does_not_delete_the_index(handbook, tmp_path):
    store = VectorStore(tmp_path / "index.db")
    ingest(handbook, store, FakeEmbedder(), max_chars=500)

    with pytest.raises(SystemExit):
        ingest(tmp_path / "wrong", store, FakeEmbedder(), max_chars=500)

    assert store.count_chunks("fake-embeddings") == 2


def test_knowledge_base_needs_no_local_index(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PROVIDER", "bedrock")
    monkeypatch.setenv("BEDROCK_CHAT_MODEL_ID", "model")
    monkeypatch.setenv("KNOWLEDGE_BASE_ID", "kb")

    main()

    assert list(tmp_path.iterdir()) == []


def test_metadata_file(tmp_path):
    file = tmp_path / "a.md"
    assert read_metadata(file) == DocumentMetadata()

    sidecar = tmp_path / "a.md.metadata.json"
    sidecar.write_text(json.dumps({"metadataAttributes": {"role": "manager", "year_start": 2025}}))
    assert read_metadata(file) == DocumentMetadata("manager", 2025)

    sidecar.write_text(json.dumps({"metadataAttributes": {"role": "Manager"}}))
    with pytest.raises(ValueError, match="Unknown role"):
        read_metadata(file)
