"""Amazon Bedrock: chat with the ConverseStream API, embeddings with Titan Text Embeddings V2."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from assistant.providers.base import (
    Embedding,
    Message,
    OutputLimitReached,
    ProviderError,
    StreamItem,
    Tool,
    ToolCall,
    Usage,
)

OUTPUT_LIMIT_REASONS = ("max_tokens", "model_context_window_exceeded")


def create_client(service: str, region: str) -> Any:  # noqa: ANN401 (boto3 clients have no static type)
    config = Config(
        connect_timeout=5,
        read_timeout=60,
        retries={"mode": "standard", "max_attempts": 3},
        # Only for S3: a signed link must have the regional address of the bucket.
        signature_version="s3v4" if service == "s3" else None,
        s3={"addressing_style": "virtual"},
    )
    return boto3.client(service, region_name=region, config=config)


@contextmanager
def provider_errors() -> Iterator[None]:
    """Turn an AWS error into a ProviderError, which has only the error code."""
    try:
        yield
    except ClientError as error:
        raise ProviderError(error.response["Error"]["Code"]) from error
    except BotoCoreError as error:
        raise ProviderError(type(error).__name__) from error


def to_bedrock_message(message: Message) -> dict[str, Any]:
    content: list[dict[str, Any]] = [
        {"toolResult": {"toolUseId": result.call_id, "content": [{"text": result.text}]}}
        for result in message.tool_results
    ]
    if message.text.strip():  # Bedrock rejects blank text blocks
        content.append({"text": message.text})
    content += [
        {"toolUse": {"toolUseId": call.id, "name": call.name, "input": call.arguments}}
        for call in message.tool_calls
    ]
    return {"role": message.role, "content": content}


def to_bedrock_tool(tool: Tool) -> dict[str, Any]:
    return {
        "toolSpec": {
            "name": tool.name,
            "description": tool.description,
            "inputSchema": {"json": tool.input_schema},
        }
    }


def parse_arguments(raw: str) -> dict[str, Any]:
    """The token limit can cut the JSON. The agent then sees a call without a query."""
    try:
        arguments = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return arguments if isinstance(arguments, dict) else {}


class BedrockChatModel:
    def __init__(self, client: Any, model_id: str, max_output_tokens: int) -> None:  # noqa: ANN401
        self.model_id = model_id
        self._client = client
        self._max_output_tokens = max_output_tokens

    def stream(self, system: str, messages: list[Message], tools: list[Tool]) -> Iterator[StreamItem]:
        with provider_errors():
            response = self._client.converse_stream(
                modelId=self.model_id,
                system=[{"text": system}],
                messages=[to_bedrock_message(message) for message in messages],
                toolConfig={"tools": [to_bedrock_tool(tool) for tool in tools]},
                inferenceConfig={"maxTokens": self._max_output_tokens},
            )
            yield from self._read(response["stream"])

    def _read(self, events: Any) -> Iterator[StreamItem]:  # noqa: ANN401
        tool_use: dict[str, str] | None = None
        arguments = ""
        for event in events:
            if "contentBlockStart" in event:
                tool_use = event["contentBlockStart"]["start"].get("toolUse")
                arguments = ""
            elif "contentBlockDelta" in event:
                delta = event["contentBlockDelta"]["delta"]
                if delta.get("text"):
                    yield delta["text"]
                elif "toolUse" in delta:
                    arguments += delta["toolUse"]["input"]
            elif "contentBlockStop" in event and tool_use:
                yield ToolCall(tool_use["toolUseId"], tool_use["name"], parse_arguments(arguments))
                tool_use = None
            elif "messageStop" in event:
                if event["messageStop"]["stopReason"] in OUTPUT_LIMIT_REASONS:
                    yield OutputLimitReached()
            elif "metadata" in event:
                usage = event["metadata"]["usage"]
                yield Usage(usage["inputTokens"], usage["outputTokens"])


class BedrockEmbedder:
    def __init__(self, client: Any, model_id: str) -> None:  # noqa: ANN401
        self.model_id = model_id
        self._client = client

    def embed(self, text: str) -> Embedding:
        with provider_errors():
            response = self._client.invoke_model(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({"inputText": text, "dimensions": 1024, "normalize": True}),
            )
            result = json.loads(response["body"].read())
        return Embedding(result["embedding"], result["inputTextTokenCount"])
