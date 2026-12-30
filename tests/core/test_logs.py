import json
import logging

from assistant.core.logs import JsonFormatter


def test_exception_message_is_not_logged():
    try:
        raise ValueError("PRIVATE".lower())
    except ValueError as error:
        info = (type(error), error, error.__traceback__)
    record = logging.LogRecord("assistant", logging.ERROR, __file__, 1, "chat_failed", None, info)

    entry = json.loads(JsonFormatter().format(record))

    assert entry["event"] == "chat_failed"
    assert entry["error_type"] == "ValueError"
    assert "private" not in json.dumps(entry)
