import io
import json

import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from assistant.agent.tools import SEARCH_TOOL
from assistant.providers.base import Message, OutputLimitReached, ProviderError, ToolCall, ToolResult, Usage
from assistant.providers.bedrock import BedrockChatModel, BedrockEmbedder, parse_arguments, to_bedrock_message


class StubClient:
    def __init__(self, events=()):
        self.events = events
        self.request = {}

    def converse_stream(self, **request):
        self.request = request
        return {"stream": iter(self.events)}

    def invoke_model(self, **request):
        self.request = request
        return {"body": io.BytesIO(b'{"embedding": [0.6, 0.8], "inputTextTokenCount": 3}')}


def test_messages_are_converted():
    call = ToolCall("c1", "search_documents", {"query": "dogs"})

    assert to_bedrock_message(Message("user", "Hi")) == {"role": "user", "content": [{"text": "Hi"}]}
    # Bedrock rejects a blank text block, so a call without text has only the toolUse block.
    assert to_bedrock_message(Message("assistant", " ", tool_calls=(call,))) == {
        "role": "assistant",
        "content": [{"toolUse": {"toolUseId": "c1", "name": "search_documents", "input": {"query": "dogs"}}}],
    }
    assert to_bedrock_message(Message("user", tool_results=(ToolResult("c1", "{}"),))) == {
        "role": "user",
        "content": [{"toolResult": {"toolUseId": "c1", "content": [{"text": "{}"}]}}],
    }


def test_stream_is_converted():
    client = StubClient(
        [
            {"messageStart": {"role": "assistant"}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "One "}}},
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "moment"}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {
                "contentBlockStart": {
                    "contentBlockIndex": 1,
                    "start": {"toolUse": {"toolUseId": "c1", "name": "search_documents"}},
                }
            },
            {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '{"query": '}}}},
            {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"toolUse": {"input": '"dogs"}'}}}},
            {"contentBlockStop": {"contentBlockIndex": 1}},
            {"messageStop": {"stopReason": "tool_use"}},
            {"metadata": {"usage": {"inputTokens": 12, "outputTokens": 4, "totalTokens": 16}}},
        ]
    )
    model = BedrockChatModel(client, "test-model", max_output_tokens=100)

    items = list(model.stream("Be short.", [Message("user", "Hi")], [SEARCH_TOOL]))

    assert items == [
        "One ",
        "moment",
        ToolCall("c1", "search_documents", {"query": "dogs"}),
        Usage(12, 4),
    ]
    assert client.request["modelId"] == "test-model"
    assert client.request["system"] == [{"text": "Be short."}]
    assert client.request["inferenceConfig"] == {"maxTokens": 100}
    tool = client.request["toolConfig"]["tools"][0]["toolSpec"]
    assert tool["name"] == "search_documents"
    assert tool["inputSchema"]["json"]["required"] == ["query"]


@pytest.mark.parametrize(
    ("reason", "is_cut"), [("max_tokens", True), ("model_context_window_exceeded", True), ("end_turn", False)]
)
def test_output_limit_is_reported(reason, is_cut):
    client = StubClient(
        [
            {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "You need to"}}},
            {"contentBlockStop": {"contentBlockIndex": 0}},
            {"messageStop": {"stopReason": reason}},
        ]
    )

    items = list(BedrockChatModel(client, "test-model", 5).stream("", [Message("user", "Hi")], [SEARCH_TOOL]))

    assert any(isinstance(item, OutputLimitReached) for item in items) is is_cut


def test_connection_error_keeps_only_the_type():
    class OfflineClient:
        def invoke_model(self, **request):
            raise EndpointConnectionError(endpoint_url="https://private.example")

    with pytest.raises(ProviderError) as caught:
        BedrockEmbedder(OfflineClient(), "titan").embed("dogs")

    assert str(caught.value) == "EndpointConnectionError"


@pytest.mark.parametrize("raw", ["", '{"query": "do', '["dogs"]'])
def test_broken_arguments_become_an_empty_call(raw):
    assert parse_arguments(raw) == {}


def test_error_during_the_stream_keeps_only_the_code():
    def events():
        yield {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"text": "One"}}}
        raise ClientError({"Error": {"Code": "ThrottlingException", "Message": "secret"}}, "ConverseStream")

    model = BedrockChatModel(StubClient(events()), "test-model", max_output_tokens=100)

    with pytest.raises(ProviderError) as caught:
        list(model.stream("", [Message("user", "Hi")], [SEARCH_TOOL]))

    assert str(caught.value) == "ThrottlingException"


def test_titan_embedding():
    client = StubClient()

    embedding = BedrockEmbedder(client, "titan").embed("dogs")

    assert (embedding.vector, embedding.tokens) == ([0.6, 0.8], 3)
    assert json.loads(client.request["body"]) == {"inputText": "dogs", "dimensions": 1024, "normalize": True}
