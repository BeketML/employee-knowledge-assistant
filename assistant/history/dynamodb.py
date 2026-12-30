"""Conversation history in a DynamoDB table."""

import json
import time
from decimal import Decimal
from typing import Any
from uuid import UUID

from boto3.dynamodb.conditions import Attr, Key

from assistant.agent.citations import remove_citations
from assistant.history.base import to_messages
from assistant.providers.base import Message
from assistant.providers.bedrock import provider_errors


class DynamoSessionStore:
    """Partition key: session_id (string). Sort key: created_at (number). TTL attribute: expires_at."""

    def __init__(self, table: Any, max_turns: int, ttl_days: int) -> None:  # noqa: ANN401 (boto3 table)
        self._table = table
        self._max_turns = max_turns
        self._ttl_seconds = ttl_days * 24 * 60 * 60

    def history(self, session_id: UUID) -> list[Message]:
        if not self._max_turns:
            return []
        with provider_errors():
            response = self._table.query(
                KeyConditionExpression=Key("session_id").eq(str(session_id)),
                # DynamoDB can delete an expired item some days late.
                FilterExpression=Attr("expires_at").gt(int(time.time())),
                ScanIndexForward=False,  # the newest turns first
                Limit=self._max_turns,
            )
        return to_messages([(item["question"], item["answer"]) for item in reversed(response["Items"])])

    def add_turn(
        self, session_id: UUID, question: str, answer: str, details: dict[str, Any] | None = None
    ) -> None:
        now = time.time()
        with provider_errors():
            self._table.put_item(
                Item={
                    "session_id": str(session_id),
                    "created_at": int(now * 1000),
                    "question": question,
                    "answer": remove_citations(answer),
                    # DynamoDB does not accept float values.
                    "details": json.loads(json.dumps(details or {}), parse_float=Decimal),
                    "expires_at": int(now) + self._ttl_seconds,
                }
            )
