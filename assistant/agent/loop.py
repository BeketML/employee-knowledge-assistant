"""The agent loop: the model answers, or asks for a search and continues with the result."""

import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import date

from assistant.agent.citations import Source, cited_sources, number_passage
from assistant.agent.prompts import SYSTEM_PROMPT
from assistant.agent.tools import SEARCH_TOOL, build_filters
from assistant.core.language import INCOMPLETE_ANSWER, NO_ANSWER, detect_language
from assistant.providers.base import ChatModel, Message, OutputLimitReached, ToolCall, ToolResult, Usage
from assistant.search.base import Passage, Searcher
from assistant.search.filters import Role

MAX_QUERY_CHARS = 500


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
            is_cut = False
            calls: list[ToolCall] = []
            for item in self.model.stream(system, messages, [SEARCH_TOOL]):
                if isinstance(item, ToolCall):
                    calls.append(item)
                elif isinstance(item, Usage):
                    answer.input_tokens += item.input_tokens
                    answer.output_tokens += item.output_tokens
                elif isinstance(item, OutputLimitReached):
                    is_cut = True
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

        ending = None
        if is_cut and not calls:
            ending = INCOMPLETE_ANSWER
        elif calls or not text.strip():  # the model still wants to search, or it wrote nothing
            ending = NO_ANSWER
        if ending:
            piece = ("\n\n" if answer.text else "") + ending[detect_language(question)]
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
