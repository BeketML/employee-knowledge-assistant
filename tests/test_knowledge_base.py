import pytest
from botocore.exceptions import ClientError

from assistant.providers.base import ProviderError
from assistant.search.filters import Filters
from assistant.search.knowledge_base import KnowledgeBaseRetriever, build_filter

ERROR = ClientError({"Error": {"Code": "ThrottlingException", "Message": "secret"}}, "Retrieve")


def result(name, language="en"):
    return {
        "content": {"text": f"Text of {name}"},
        "score": 0.5,
        "metadata": {"x-amz-bedrock-kb-source-uri": f"s3://docs/{language}/{name}.md"},
    }


class StubClient:
    def __init__(self, *pages, rerank=None):
        self.pages = list(pages)
        self.reranked = rerank
        self.searches = []

    def retrieve(self, **request):
        self.searches.append(request["retrievalConfiguration"]["vectorSearchConfiguration"])
        page = self.pages.pop(0)
        if isinstance(page, Exception):
            raise page
        return {"retrievalResults": page}

    def rerank(self, **request):
        if isinstance(self.reranked, Exception):
            raise self.reranked
        return {"results": [{"index": index, "relevanceScore": 1.0} for index in self.reranked]}


def titles(found):
    return [passage.title for passage in found.passages]


def test_filter():
    assert build_filter(Filters("manager"), None) is None
    assert build_filter(Filters(), None) == {"equals": {"key": "role", "value": "employee"}}
    assert build_filter(Filters("employee", 2024, 2025), "s3://docs/en/") == {
        "andAll": [
            {"startsWith": {"key": "x-amz-bedrock-kb-source-uri", "value": "s3://docs/en/"}},
            {"equals": {"key": "role", "value": "employee"}},
            {"lessThanOrEquals": {"key": "year_start", "value": 2025}},
            {"greaterThanOrEquals": {"key": "year_end", "value": 2024}},
        ]
    }


def test_other_languages_are_the_fallback_and_keep_the_role_filter():
    client = StubClient([], [result("leave", "ru")])

    found = KnowledgeBaseRetriever(client, "kb", 4, "s3://docs/").search("leave")

    assert titles(found) == ["leave.md"]
    assert found.passages[0].path == "s3://docs/ru/leave.md"
    assert "s3://docs/en/" in str(client.searches[0]["filter"])
    assert client.searches[1]["filter"] == {"equals": {"key": "role", "value": "employee"}}


def test_rerank_changes_the_order_and_the_number():
    client = StubClient([result("a"), result("b"), result("c")], rerank=[2, 0])

    found = KnowledgeBaseRetriever(client, "kb", 2, rerank_model_arn="model").search("question")

    assert titles(found) == ["c.md", "a.md"]
    assert client.searches[0]["numberOfResults"] == 15


def test_rerank_never_gets_fewer_candidates_than_top_k():
    client = StubClient([result("a")])

    KnowledgeBaseRetriever(client, "kb", 20, rerank_model_arn="model").search("question")

    assert client.searches[0]["numberOfResults"] == 20


def test_failed_rerank_keeps_the_search_order():
    client = StubClient([result("a"), result("b"), result("c")], rerank=ERROR)

    found = KnowledgeBaseRetriever(client, "kb", 2, rerank_model_arn="model").search("question")

    assert titles(found) == ["a.md", "b.md"]


def test_search_error_keeps_only_the_code():
    with pytest.raises(ProviderError) as caught:
        KnowledgeBaseRetriever(StubClient(ERROR), "kb", 4).search("question")

    assert str(caught.value) == "ThrottlingException"
