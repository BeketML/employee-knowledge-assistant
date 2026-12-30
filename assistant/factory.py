"""Build the objects from the settings. The API, the ingestion and the evaluation use it."""

import boto3

from assistant.agent import Agent
from assistant.config import Settings
from assistant.knowledge_base import KnowledgeBaseRetriever
from assistant.providers.base import ChatModel, Embedder
from assistant.providers.bedrock import BedrockChatModel, BedrockEmbedder, create_client
from assistant.providers.fake import FakeChatModel, FakeEmbedder
from assistant.retrieval import Retriever, Searcher
from assistant.sessions import DynamoSessionStore, SessionStore
from assistant.store import VectorStore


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


def build_sessions(settings: Settings) -> SessionStore | DynamoSessionStore:
    if settings.history_table:
        table = boto3.resource("dynamodb", region_name=settings.aws_region).Table(settings.history_table)
        return DynamoSessionStore(table, settings.max_history_turns, settings.history_ttl_days)
    return SessionStore(settings.max_history_turns, settings.max_sessions)
