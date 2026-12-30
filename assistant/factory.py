"""Build the objects from the settings. The API, the ingestion and the evaluation use it."""

import boto3

from assistant.agent.loop import Agent
from assistant.core.config import Settings
from assistant.history.base import SessionStore
from assistant.history.dynamodb import DynamoSessionStore
from assistant.history.memory import MemorySessionStore
from assistant.providers.base import ChatModel, Embedder
from assistant.providers.bedrock import BedrockChatModel, BedrockEmbedder, create_client
from assistant.providers.fake import FakeChatModel, FakeEmbedder
from assistant.search.base import Searcher
from assistant.search.knowledge_base import KnowledgeBaseRetriever
from assistant.search.local import Retriever
from assistant.search.source_links import SourceLinks
from assistant.search.vector_store import VectorStore


def build_providers(settings: Settings) -> tuple[ChatModel, Embedder]:
    if settings.provider == "fake":
        return FakeChatModel(), FakeEmbedder()
    client = create_client("bedrock-runtime", settings.aws_region)
    return (
        BedrockChatModel(client, settings.bedrock_chat_model_id, settings.max_output_tokens),
        BedrockEmbedder(client, settings.bedrock_embedding_model_id),
    )


def build_agent(settings: Settings) -> Agent:
    model, embedder = build_providers(settings)
    return Agent(model, build_retriever(settings, embedder), settings.max_searches)


def build_retriever(settings: Settings, embedder: Embedder) -> Searcher:
    if settings.knowledge_base_id:
        return KnowledgeBaseRetriever(
            create_client("bedrock-agent-runtime", settings.aws_region),
            settings.knowledge_base_id,
            settings.top_k,
            settings.knowledge_base_documents_uri,
            settings.rerank_model_arn,
        )
    return Retriever(VectorStore(settings.index_path), embedder, settings.top_k, settings.min_score)


def build_sessions(settings: Settings) -> SessionStore:
    if settings.history_table:
        table = boto3.resource("dynamodb", region_name=settings.aws_region).Table(settings.history_table)
        return DynamoSessionStore(table, settings.max_history_turns, settings.history_ttl_days)
    return MemorySessionStore(settings.max_history_turns, settings.max_sessions)


def build_source_links(settings: Settings) -> SourceLinks | None:
    if settings.knowledge_base_id and settings.source_link_ttl_seconds:
        return SourceLinks(create_client("s3", settings.aws_region), settings.source_link_ttl_seconds)
    return None
