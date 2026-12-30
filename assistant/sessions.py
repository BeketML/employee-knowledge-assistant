"""Conversation history, in memory or in DynamoDB.

Search results are not stored for the model, only questions and answers.
"""

import json
import time
from collections import OrderedDict, deque
from decimal import Decimal
from threading import Lock
from typing import Any
from uuid import UUID

from boto3.dynamodb.conditions import Attr, Key

from assistant.agent import remove_citations
from assistant.providers.base import Message


def to_messages(turns: list[tuple[str, str]]) -> list[Message]:
    return [
        message
        for question, answer in turns
        for message in (Message("user", question), Message("assistant", answer))
    ]


class SessionStore:
    """For the demo and for one process. The history is lost after a restart."""

    def __init__(self, max_turns: int, max_sessions: int) -> None:
        self._max_turns = max_turns
        self._max_sessions = max_sessions
        self._sessions: OrderedDict[UUID, deque[tuple[str, str]]] = OrderedDict()
        self._lock = Lock()

    def history(self, session_id: UUID) -> list[Message]:
        with self._lock:
            turns = list(self._sessions.get(session_id, ()))
        return to_messages(turns)

    def add_turn(
        self, session_id: UUID, question: str, answer: str, details: dict[str, Any] | None = None
    ) -> None:
        """Save a turn. Only the DynamoDB store keeps the details."""
        # Passage numbers start again in each answer, so old numbers would confuse the model.
        answer = remove_citations(answer).strip() or answer
        with self._lock:
            self._sessions.setdefault(session_id, deque(maxlen=self._max_turns)).append((question, answer))
            self._sessions.move_to_end(session_id)
            if len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)  # the session that was not used for the longest time


class DynamoSessionStore:
    """Partition key: session_id (string). Sort key: created_at (number). TTL attribute: expires_at."""

    def __init__(self, table: Any, max_turns: int, ttl_days: int) -> None:  # noqa: ANN401 (boto3 table)
        self._table = table
        self._max_turns = max_turns
        self._ttl_seconds = ttl_days * 24 * 60 * 60

    def history(self, session_id: UUID) -> list[Message]:
        if not self._max_turns:
            return []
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
        self._table.put_item(
            Item={
                "session_id": str(session_id),
                "created_at": int(now * 1000),
                "question": question,
                "answer": remove_citations(answer).strip() or answer,
                # DynamoDB does not accept float values.
                "details": json.loads(json.dumps(details or {}), parse_float=Decimal),
                "expires_at": int(now) + self._ttl_seconds,
            }
        )
