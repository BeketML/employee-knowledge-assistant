import json
from pathlib import Path

import pytest

from assistant.ingestion.chunking import parse_markdown
from assistant.ingestion.run import ingest, main
from assistant.providers.fake import FakeEmbedder
from assistant.search.vector_store import VectorStore

ROOT = Path(__file__).parent.parent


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


def test_evaluation_questions_point_to_real_sections():
    for item in json.loads((ROOT / "evaluation" / "questions.json").read_text(encoding="utf-8")):
        if item["path"]:
            document = parse_markdown((ROOT / "handbook" / item["path"]).read_text(encoding="utf-8"))
            assert item["section"] in [section.heading for section in document.sections]
