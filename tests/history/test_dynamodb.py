from decimal import Decimal
from uuid import uuid4

import pytest
from botocore.exceptions import ClientError

from assistant.history.dynamodb import DynamoSessionStore
from assistant.providers.base import ProviderError


class StubTable:
    def __init__(self):
        self.items = []

    def put_item(self, Item):
        self.items.append(Item)

    def query(self, KeyConditionExpression, FilterExpression, ScanIndexForward, Limit):
        assert ScanIndexForward is False
        attribute, minimum = FilterExpression.get_expression()["values"]
        return {"Items": [item for item in self.items[::-1][:Limit] if item[attribute.name] > minimum]}


def test_dynamodb_store():
    table = StubTable()
    sessions = DynamoSessionStore(table, max_turns=2, ttl_days=1)
    session_id = uuid4()
    for number in range(3):
        sessions.add_turn(session_id, f"question {number}", f"answer {number} [1].", {"cost_usd": 0.5})

    assert [message.text for message in sessions.history(session_id)] == [
        "question 1",
        "answer 1.",
        "question 2",
        "answer 2.",
    ]
    assert table.items[0]["session_id"] == str(session_id)
    assert table.items[0]["details"] == {"cost_usd": Decimal("0.5")}
    assert table.items[0]["expires_at"] == table.items[0]["created_at"] // 1000 + 86400


def test_expired_turns_are_not_returned():
    table = StubTable()
    sessions = DynamoSessionStore(table, max_turns=2, ttl_days=1)
    sessions.add_turn(uuid4(), "question", "answer")
    table.items[0]["expires_at"] -= 2 * 86400

    assert sessions.history(uuid4()) == []


def test_error_keeps_only_the_code():
    class ForbiddenTable:
        def query(self, **request):
            raise ClientError({"Error": {"Code": "AccessDeniedException", "Message": "secret"}}, "Query")

    with pytest.raises(ProviderError) as caught:
        DynamoSessionStore(ForbiddenTable(), max_turns=2, ttl_days=1).history(uuid4())

    assert str(caught.value) == "AccessDeniedException"
