"""Search in Amazon Bedrock Knowledge Bases, with an optional reranking model."""

import logging
from typing import Any

from assistant.core.language import detect_language
from assistant.providers.base import ProviderError
from assistant.providers.bedrock import provider_errors
from assistant.search.base import Passage, SearchResult
from assistant.search.filters import EMPLOYEE, Filters

logger = logging.getLogger(__name__)
SOURCE_URI = "x-amz-bedrock-kb-source-uri"
RERANK_CANDIDATES = 15


def build_filter(filters: Filters, language_uri: str | None) -> dict[str, Any] | None:
    """Translate the filters. A document without a role attribute is hidden from employees."""
    conditions: list[dict[str, Any]] = []
    if language_uri:
        conditions.append({"startsWith": {"key": SOURCE_URI, "value": language_uri}})
    if filters.role != "manager":
        conditions.append({"equals": {"key": "role", "value": "employee"}})
    if filters.year_start is not None and filters.year_end is not None:
        conditions.append({"lessThanOrEquals": {"key": "year_start", "value": filters.year_end}})
        conditions.append({"greaterThanOrEquals": {"key": "year_end", "value": filters.year_start}})
    if len(conditions) < 2:  # "andAll" needs at least two conditions
        return conditions[0] if conditions else None
    return {"andAll": conditions}


def to_passage(result: dict[str, Any], language: str) -> Passage:
    metadata = result.get("metadata", {})
    uri = str(metadata.get(SOURCE_URI) or result.get("location", {}).get("s3Location", {}).get("uri", ""))
    text = result["content"]["text"]
    title = str(metadata.get("title") or uri.rsplit("/", 1)[-1] or "Document")
    return Passage(f"{uri}\n{text}", uri, title, "", language, text, float(result.get("score", 0.0)))


class KnowledgeBaseRetriever:
    model_id = "knowledge-base"

    def __init__(
        self,
        client: Any,  # noqa: ANN401 (boto3 clients have no static type)
        knowledge_base_id: str,
        top_k: int,
        documents_uri: str = "",
        rerank_model_arn: str = "",
    ) -> None:
        self._client = client
        self._knowledge_base_id = knowledge_base_id
        self._top_k = top_k
        self._documents_uri = documents_uri.rstrip("/")
        self._rerank_model_arn = rerank_model_arn

    def is_ready(self) -> bool:
        return True  # AWS manages the index

    def search(self, query: str, filters: Filters = EMPLOYEE) -> SearchResult:
        language = detect_language(query)
        passages: list[Passage] = []
        if self._documents_uri:
            passages = self._retrieve(query, filters, f"{self._documents_uri}/{language}/", language)
        if not passages:
            passages = self._retrieve(query, filters, None, language)
        if self._rerank_model_arn and len(passages) > 1:
            try:
                passages = self.rerank(query, passages)
            except ProviderError:  # reranking only improves the order, so the order of the search is kept
                logger.warning("rerank_failed", exc_info=True)
        return SearchResult(passages[: self._top_k], embedding_tokens=0)

    def _retrieve(
        self, query: str, filters: Filters, language_uri: str | None, language: str
    ) -> list[Passage]:
        search: dict[str, Any] = {
            "numberOfResults": max(self._top_k, RERANK_CANDIDATES) if self._rerank_model_arn else self._top_k
        }
        condition = build_filter(filters, language_uri)
        if condition:
            search["filter"] = condition
        with provider_errors():
            response = self._client.retrieve(
                knowledgeBaseId=self._knowledge_base_id,
                retrievalQuery={"text": query},
                retrievalConfiguration={"vectorSearchConfiguration": search},
            )
        return [
            to_passage(result, language)
            for result in response["retrievalResults"]
            if result.get("content", {}).get("text", "").strip()
        ]

    def rerank(self, query: str, passages: list[Passage]) -> list[Passage]:
        with provider_errors():
            response = self._client.rerank(
                queries=[{"type": "TEXT", "textQuery": {"text": query}}],
                sources=[
                    {
                        "type": "INLINE",
                        "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": passage.text}},
                    }
                    for passage in passages
                ],
                rerankingConfiguration={
                    "type": "BEDROCK_RERANKING_MODEL",
                    "bedrockRerankingConfiguration": {
                        "numberOfResults": min(self._top_k, len(passages)),
                        "modelConfiguration": {"modelArn": self._rerank_model_arn},
                    },
                },
            )
        return [passages[result["index"]] for result in response["results"]]
