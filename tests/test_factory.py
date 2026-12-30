import pytest

from assistant.core.config import Settings
from assistant.factory import build_agent, build_sessions, build_source_links
from assistant.history.dynamodb import DynamoSessionStore
from assistant.history.memory import MemorySessionStore
from assistant.providers.bedrock import BedrockChatModel
from assistant.providers.fake import FakeChatModel
from assistant.search.knowledge_base import KnowledgeBaseRetriever
from assistant.search.local import Retriever


def test_offline_objects(tmp_path):
    settings = Settings(_env_file=None, provider="fake", index_path=tmp_path / "index.db")

    agent = build_agent(settings)

    assert isinstance(agent.model, FakeChatModel)
    assert isinstance(agent.retriever, Retriever)
    assert isinstance(build_sessions(settings), MemorySessionStore)
    assert build_source_links(settings) is None


@pytest.mark.parametrize("ttl", [0, 300])
def test_aws_objects(ttl, monkeypatch):
    """Creating a boto3 client needs no network. The invented keys stop the search for real ones."""
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    settings = Settings(
        _env_file=None,
        provider="bedrock",
        bedrock_chat_model_id="chat",
        knowledge_base_id="kb",
        history_table="table",
        source_link_ttl_seconds=ttl,
    )

    agent = build_agent(settings)

    assert isinstance(agent.model, BedrockChatModel)
    assert isinstance(agent.retriever, KnowledgeBaseRetriever)
    assert isinstance(build_sessions(settings), DynamoSessionStore)
    assert (build_source_links(settings) is not None) is bool(ttl)
