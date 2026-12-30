import json
import logging
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from assistant.agent.loop import Agent
from assistant.api.app import create_app
from assistant.core.config import Settings
from assistant.providers.base import ProviderError
from assistant.providers.fake import FakeChatModel, FakeEmbedder
from assistant.search.local import Retriever
from assistant.search.vector_store import IndexedDocument, NewChunk, VectorStore

QUESTION = "How many days of paid leave do I get?"
TEXT = "Employees get 26 days of paid leave."


class BrokenModel:
    model_id = "broken"

    def stream(self, system, messages, tools):
        yield "Partial"
        raise ProviderError("ThrottlingException")


@pytest.fixture
def make_client(tmp_path):
    store = VectorStore(tmp_path / "index.db")
    vector = FakeEmbedder().embed(TEXT).vector
    chunks = [NewChunk("Annual leave", TEXT, vector)]
    store.replace_document(
        IndexedDocument("en/leave.md", "Leave Policy", "en", FakeEmbedder.model_id, "1", chunks)
    )

    def make(model=None, **settings):
        retriever = Retriever(store, FakeEmbedder(), top_k=4, min_score=0.1)
        agent = Agent(model or FakeChatModel(), retriever, max_searches=2)
        return TestClient(create_app(Settings(_env_file=None, **settings), agent))

    return make


def read_events(response):
    """Parse the stream into (event, data) pairs."""
    events = []
    for block in response.text.strip().split("\n\n"):
        event, data = block.split("\n")
        events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_answer_with_sources_usage_and_end(make_client):
    response = make_client().post("/chat", json={"message": QUESTION})

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = read_events(response)
    text = "".join(data["text"] for event, data in events if event == "token")
    assert text == f"{TEXT} [1]"
    assert [event for event, _ in events if event != "token"] == ["sources", "usage", "done"]
    data = dict(events)
    assert data["sources"]["sources"] == [
        {"number": 1, "title": "Leave Policy", "section": "Annual leave", "path": "en/leave.md"}
    ]
    assert data["usage"]["input_tokens"] > 0
    assert data["usage"]["cost_usd"] == 0
    assert data["done"]["session_id"]


class RecordingModel(FakeChatModel):
    def __init__(self):
        self.message_counts = []

    def stream(self, system, messages, tools):
        self.message_counts.append(len(messages))
        yield from super().stream(system, messages, tools)


def test_session_history_reaches_the_model(make_client):
    model = RecordingModel()
    client = make_client(model)
    session_id = dict(read_events(client.post("/chat", json={"message": "Hello"})))["done"]["session_id"]
    client.post("/chat", json={"message": "Thanks", "session_id": session_id})

    assert model.message_counts == [1, 3]


def test_history_of_a_manager_is_hidden_from_employees(make_client):
    model = RecordingModel()
    client = make_client(model, trust_caller_role=True)
    body = {"message": "Hello", "session_id": str(uuid4())}

    for role in ("manager", "employee", "manager"):
        client.post("/chat", json={**body, "role": role})

    assert model.message_counts == [1, 1, 3]


@pytest.fixture
def log(monkeypatch):
    """The events of the chat as (name, fields). The project logger does not propagate, so caplog is empty."""
    entries = []

    class ListHandler(logging.Handler):
        def emit(self, record):
            entries.append((record.getMessage(), record.fields))

    logger = logging.getLogger("assistant.api")
    monkeypatch.setattr(logger, "handlers", [ListHandler()])
    return entries


def test_answered_question_has_one_final_log_event(make_client, log):
    response = make_client().post("/chat", json={"message": QUESTION})

    assert [name for name, _ in log] == ["chat_received", "chat_answered"]
    fields = log[-1][1]
    assert fields["request_id"] == dict(read_events(response))["done"]["request_id"]
    assert (fields["role"], fields["error_code"], fields["searches"]) == ("employee", None, 1)
    assert fields["duration_ms"] >= 0


def test_failed_question_has_one_final_log_event(make_client, log):
    make_client(BrokenModel()).post("/chat", json={"message": QUESTION})

    assert [name for name, _ in log] == ["chat_received", "chat_failed"]
    assert (log[-1][1]["role"], log[-1][1]["error_code"]) == ("employee", "ThrottlingException")
    assert log[-1][1]["duration_ms"] >= 0


@pytest.mark.parametrize(
    ("body", "error_code"), [({}, "HTTP422"), ({"message": "Hi", "role": "manager"}, "HTTP403")]
)
def test_rejected_request_has_one_final_log_event(make_client, log, body, error_code):
    make_client().post("/chat", json=body)

    assert [name for name, _ in log] == ["chat_rejected"]
    assert log[0][1]["error_code"] == error_code


def test_error_event_has_no_internal_details(make_client):
    events = read_events(make_client(BrokenModel()).post("/chat", json={"message": QUESTION}))

    assert [event for event, _ in events] == ["token", "error"]
    assert "Throttling" not in json.dumps(events)
    assert events[-1][1]["request_id"]


@pytest.mark.parametrize(
    "body", [{}, {"message": "   "}, {"message": "a" * 2001}, {"message": "Hi", "session_id": "1"}]
)
def test_invalid_input_is_rejected(make_client, body):
    assert make_client().post("/chat", json=body).status_code == 422


def test_token(make_client):
    client = make_client(api_token="correct")

    def status(headers):
        return client.post("/chat", json={"message": "Hello"}, headers=headers).status_code

    assert status({}) == 401
    assert status({"Authorization": "Bearer wrong"}) == 401
    assert status({"Authorization": "Bearer correct"}) == 200
    assert client.post("/invocations", json={"message": "Hello"}).status_code == 401


def test_role_is_accepted_only_from_trusted_callers(make_client):
    body = {"message": "Hello", "role": "manager"}

    assert make_client().post("/chat", json=body).status_code == 403
    assert make_client(trust_caller_role=True).post("/chat", json=body).status_code == 200
    assert make_client().post("/chat", json={"message": "Hello", "role": "admin"}).status_code == 422


def test_answer_is_complete_when_the_history_cannot_be_saved(make_client, monkeypatch):
    def fail(*args):
        raise OSError("no connection")

    monkeypatch.setattr("assistant.history.memory.MemorySessionStore.add_turn", fail)

    events = read_events(make_client().post("/chat", json={"message": QUESTION}))

    assert events[-1][0] == "done"


def test_health_and_page(make_client, tmp_path):
    client = make_client()

    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/ping").json() == {"status": "Healthy"}
    assert "Employee Knowledge Assistant" in client.get("/").text

    empty = Agent(FakeChatModel(), Retriever(VectorStore(tmp_path / "empty.db"), FakeEmbedder(), 4, 0.1), 2)
    assert TestClient(create_app(Settings(_env_file=None), empty)).get("/health").status_code == 503
