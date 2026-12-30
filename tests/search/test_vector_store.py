import pytest

from assistant.search.filters import Filters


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
def test_local_index_applies_the_filters(restricted_store, filters, paths):
    found = restricted_store.search([1, 0, 0], "map", limit=10, min_score=0, filters=filters)

    assert {passage.path for passage in found} == paths


def test_vectors_of_another_model_are_ignored(store):
    assert store.search([1, 0, 0], "another-model", limit=3, min_score=0) == []
    assert store.count_chunks("another-model") == 0
