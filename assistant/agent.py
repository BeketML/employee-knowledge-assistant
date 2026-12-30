"""The agent loop: the model answers, or asks for a search and continues with the result."""

import json
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from assistant.filters import Filters, Role
from assistant.language import NO_ANSWER, detect_language
from assistant.prompts import SEARCH_TOOL, SYSTEM_PROMPT
from assistant.providers.base import ChatModel, Message, ToolCall, ToolResult, Usage
from assistant.retrieval import Searcher
from assistant.store import Passage

CITATION = re.compile(r"\s*\[(\d+(?:\s*,\s*\d+)*)\]")
MAX_QUERY_CHARS = 500


@dataclass(frozen=True)
class Source:
    number: int
    title: str
    section: str
    path: str


@dataclass
class Answer:
    """Filled during the loop. The agent yields it last, after the text."""

    text: str = ""
    sources: list[Source] = field(default_factory=list)
    searches: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    embedding_tokens: int = 0


class Agent:
    def __init__(self, model: ChatModel, retriever: Searcher, max_searches: int) -> None:
        self.model = model
        self.retriever = retriever
        self._max_searches = max_searches

    def run(self, question: str, history: list[Message], role: Role = "employee") -> Iterator[str | Answer]:
        """Yield the answer text in pieces, then one Answer object."""
        system = f"{SYSTEM_PROMPT}\nToday is {date.today().isoformat()}."
        answer = Answer()
        passages: list[Passage] = []  # passage number 1 is at index 0, for all searches of this answer
        messages = [*history, Message("user", question)]

        # One extra step tells the model about the limit, and one more lets it answer.
        for _ in range(self._max_searches + 2):
            text = ""
            calls: list[ToolCall] = []
            for item in self.model.stream(system, messages, [SEARCH_TOOL]):
                if isinstance(item, ToolCall):
                    calls.append(item)
                elif isinstance(item, Usage):
                    answer.input_tokens += item.input_tokens
                    answer.output_tokens += item.output_tokens
                else:
                    piece = "\n\n" + item if answer.text and not text else item
                    text += item
                    answer.text += piece
                    yield piece
            if not calls:
                break
            results = tuple(self._run_tool(call, answer, passages, role) for call in calls)
            messages.append(Message("assistant", text, tool_calls=tuple(calls)))
            messages.append(Message("user", tool_results=results))

        if calls or not text.strip():  # the model still wants to search, or it wrote nothing
            piece = ("\n\n" if answer.text else "") + NO_ANSWER[detect_language(question)]
            answer.text += piece
            yield piece
        answer.sources = cited_sources(answer.text, passages)
        yield answer

    def _run_tool(self, call: ToolCall, answer: Answer, passages: list[Passage], role: Role) -> ToolResult:
        query = str(call.arguments.get("query", "")).strip()[:MAX_QUERY_CHARS]
        if call.name != SEARCH_TOOL.name:
            result = {"error": "Unknown tool."}
        elif not query:
            result = {"error": "The query is empty."}
        elif answer.searches >= self._max_searches:
            result = {"error": "Search limit reached. Answer from the passages that you already have."}
        else:
            answer.searches += 1
            found = self.retriever.search(query, build_filters(call.arguments, role))
            answer.embedding_tokens += found.embedding_tokens
            result = {"passages": [number_passage(passage, passages) for passage in found.passages]}
        return ToolResult(call.id, json.dumps(result, ensure_ascii=False))


def build_filters(arguments: dict[str, Any], role: Role) -> Filters:
    """Take the years from the model, but never the role: the model must not choose the access."""
    years = [
        year
        for year in (arguments.get("year_start"), arguments.get("year_end"))
        if isinstance(year, int) and 1900 <= year <= 2100
    ]
    return Filters(role, min(years), max(years)) if years else Filters(role)


def number_passage(passage: Passage, passages: list[Passage]) -> dict[str, str | int]:
    """Give the passage a number. A passage that was found before keeps its number."""
    chunk_ids = [known.chunk_id for known in passages]
    if passage.chunk_id not in chunk_ids:
        passages.append(passage)
        chunk_ids.append(passage.chunk_id)
    return {
        "number": chunk_ids.index(passage.chunk_id) + 1,
        "document": passage.title,
        "section": passage.section,
        "text": passage.text,
    }


def cited_sources(text: str, passages: list[Passage]) -> list[Source]:
    """Return only the passages that the answer cites. A number that was invented is ignored."""
    numbers = {int(number) for group in CITATION.findall(text) for number in group.split(",")}
    return [
        Source(number, passage.title, passage.section, passage.path)
        for number, passage in enumerate(passages, start=1)
        if number in numbers
    ]


def remove_citations(text: str) -> str:
    return CITATION.sub("", text)
