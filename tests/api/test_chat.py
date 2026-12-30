import logging
from uuid import uuid4

import pytest

from assistant.agent.loop import Agent
from assistant.api.chat import ChatService
from assistant.api.schemas import ChatRequest
from assistant.core.pricing import Price
from assistant.providers.base import ToolCall, Usage
from assistant.search.local import Retriever
from tests.conftest import MapEmbedder, ScriptedModel


class RecordingSessions:
    def __init__(self):
        self.turns = []

    def history(self, session_id):
        return []

    def add_turn(self, session_id, question, answer, details=None):
        self.turns.append((question, answer, details))


@pytest.fixture
def make_service(store):
    def make(*steps, source_links=None):
        retriever = Retriever(store, MapEmbedder({"dogs": [1, 0, 0]}), top_k=3, min_score=0.5)
        sessions = RecordingSessions()
        prices = {"scripted": Price(1.0, 2.0), "map": Price(0.0)}
        agent = Agent(ScriptedModel(*steps), retriever, max_searches=2)
        return ChatService(agent, sessions, prices, source_links), sessions

    return make


def test_saved_turn_has_the_details(make_service):
    call = ToolCall("c1", "search_documents", {"query": "dogs"})
    service, sessions = make_service([call, Usage(10, 2)], ["On Friday [1].", Usage(20, 5)])

    list(service.stream(ChatRequest(message="When?", role="manager")))

    [(question, answer, details)] = sessions.turns
    assert (question, answer) == ("When?", "On Friday [1].")
    assert details.pop("duration_ms") >= 0
    assert details == {
        "sources": [{"number": 1, "title": "Pets", "section": "Dogs", "path": "en/pets.md"}],
        "input_tokens": 30,
        "output_tokens": 7,
        "embedding_tokens": 5,
        "cost_usd": 0.000044,
        "role": "manager",
        "model": "scripted",
    }


def test_link_is_sent_but_not_saved(make_service):
    class StubLinks:
        def url(self, path):
            return f"https://signed.example/{path}"

    call = ToolCall("c1", "search_documents", {"query": "dogs"})
    service, sessions = make_service([call], ["On Friday [1]."], source_links=StubLinks())

    events = "".join(service.stream(ChatRequest(message="When?")))

    assert '"url": "https://signed.example/en/pets.md"' in events
    assert "signed.example" not in str(sessions.turns)


def test_closed_connection_is_logged_and_not_saved(make_service, monkeypatch):
    names = []
    logger = logging.getLogger("assistant.api.chat")
    monkeypatch.setattr(logger, "info", lambda name, **_: names.append(name))
    monkeypatch.setattr(logger, "warning", lambda name, **_: names.append(name))
    service, sessions = make_service(["One ", "two"])

    events = service.stream(ChatRequest(message="Hi", session_id=uuid4()))
    next(events)
    events.close()

    assert names == ["chat_received", "chat_cancelled"]
    assert sessions.turns == []
