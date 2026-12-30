"""Send real requests to a running offline service: python -m scripts.smoke_test [URL]

CI runs it against the Docker container. It needs only the standard library.
"""

import json
import sys
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

LEAVE_QUESTION = "How many days of paid annual leave do I get?"

Events = list[tuple[str, dict[str, Any]]]


def post_chat(url: str, body: dict[str, Any]) -> tuple[int, Events]:
    request = Request(f"{url}/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=30) as response:
            text = response.read().decode()
            status = response.status
    except HTTPError as error:
        return error.code, []
    events = []
    for block in text.strip().split("\n\n"):
        event, data = block.split("\n")
        events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return status, events


def check(name: str, passed: bool, details: object = "") -> None:
    print(f"{'OK  ' if passed else 'FAIL'}  {name}")
    if not passed:
        raise SystemExit(f"Unexpected result: {details}")


def ask(url: str, message: str, session_id: str | None = None) -> dict[str, Any]:
    """Send a question, check the order of the events and return their data by name."""
    status, events = post_chat(url, {"message": message, "session_id": session_id})
    names = [name for name, _ in events if name != "token"]
    complete = status == 200 and names == ["sources", "usage", "done"]
    check(f"complete stream: {message}", complete, (status, events))
    text = "".join(data["text"] for name, data in events if name == "token")
    check("  the answer has text", bool(text.strip()), events)
    return dict(events)


def source_paths(events: dict[str, Any]) -> list[str]:
    return [source["path"] for source in events["sources"]["sources"]]


def main() -> None:
    url = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8080").rstrip("/")

    english = ask(url, LEAVE_QUESTION)
    check("  the source is the English document", source_paths(english) == ["en/leave.md"], english)
    russian = ask(url, "Сколько дней оплачиваемого отпуска в год?")
    check("  the source is the Russian document", source_paths(russian) == ["ru/leave.md"], russian)
    unknown = ask(url, "Who won the football championship?")
    check("  an unanswerable question has no source", source_paths(unknown) == [], unknown)

    session_id = english["done"]["session_id"]
    follow_up = ask(url, LEAVE_QUESTION, session_id)
    check("  the session continues", follow_up["done"]["session_id"] == session_id, follow_up)
    # The same question has more input tokens, because the model also gets the first turn.
    tokens = [events["usage"]["input_tokens"] for events in (english, follow_up)]
    check("  the model gets the history", tokens[1] > tokens[0], tokens)

    status, _ = post_chat(url, {"message": "Hello", "role": "manager"})
    check("the role manager is rejected", status == 403, status)
    status, _ = post_chat(url, {"message": "  "})
    check("an empty message is rejected", status == 422, status)

    with urlopen(f"{url}/", timeout=30) as response:
        page = response.read().decode()
    check("the chat page is served", "<title>Employee Knowledge Assistant</title>" in page, page[:200])


if __name__ == "__main__":
    main()
