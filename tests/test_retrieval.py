import pytest

from assistant.core.language import detect_language
from assistant.search.local import Retriever
from tests.conftest import MapEmbedder


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("How do I get a badge?", "en"),
        ("Как подключить VPN?", "ru"),
        ("Демалыс неше күн?", "kk"),
        ("12345", "en"),
    ],
)
def test_detect_language(text, language):
    assert detect_language(text) == language


def search(store, query, vector):
    return Retriever(store, MapEmbedder({query: vector}), top_k=3, min_score=0.5).search(query)


def test_language_of_the_query_has_priority(store):
    # The Russian document is more similar, but the English one is also above the minimum score.
    result = search(store, "dogs", [0.6, 0.8, 0])

    assert [passage.path for passage in result.passages] == ["en/pets.md"]
    assert result.embedding_tokens == 5


def test_other_languages_are_used_when_the_first_has_no_result(store):
    result = search(store, "lunch", [0, 1, 0])

    assert [passage.path for passage in result.passages] == ["ru/food.md"]


def test_weak_matches_are_not_returned(store):
    assert search(store, "salary", [0, 0, 1]).passages == []


def test_vectors_of_another_model_are_ignored(store):
    assert store.search([1, 0, 0], "another-model", limit=3, min_score=0) == []
    assert store.count_chunks("another-model") == 0
