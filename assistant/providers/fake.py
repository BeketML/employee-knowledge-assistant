"""Offline provider for the demo and the tests. It matches words and has no real language model."""

import json
import math
import re
from collections.abc import Iterator
from zlib import crc32

from assistant.core.language import NO_ANSWER, detect_language
from assistant.providers.base import Embedding, Message, Tool, ToolCall, Usage

DIMENSIONS = 4096
STOP_WORDS = set(
    re.findall(
        r"\w+",
        "the and are for you your can how what when who which does with from this that have has not our "
        "much many must get will как что где кто для или при это мне могу можно нужно сколько какой какие",
    )
)
GREETINGS = [
    ("Hello! Ask me about the company documents.", {"hi", "hello", "hey", "thanks", "thank you"}),
    ("Здравствуйте! Задайте вопрос о документах компании.", {"привет", "здравствуйте", "спасибо"}),
]


class FakeEmbedder:
    """Hashed bag of words. The first five letters are used, so "expense" matches "expenses"."""

    model_id = "fake-embeddings"

    def embed(self, text: str) -> Embedding:
        words = re.findall(r"\w+", text.lower())
        vector = [0.0] * DIMENSIONS
        for word in words:
            if len(word) > 2 and word not in STOP_WORDS:
                vector[crc32(word[:5].encode()) % DIMENSIONS] += 1.0
        length = math.hypot(*vector) or 1.0
        return Embedding([value / length for value in vector], tokens=len(words))


class FakeChatModel:
    """Searches once with the question, then returns the best passage word for word."""

    model_id = "fake-chat"

    def stream(
        self, system: str, messages: list[Message], tools: list[Tool]
    ) -> Iterator[str | ToolCall | Usage]:
        question = next(message.text for message in reversed(messages) if message.text)
        output = self._respond(question, messages[-1], tools)
        if isinstance(output, ToolCall):
            yield output
            output_tokens = len(question.split())
        else:
            yield from re.findall(r"\s*\S+", output)
            output_tokens = len(output.split())
        yield Usage(sum(len(message.text.split()) for message in messages), output_tokens)

    def _respond(self, question: str, last: Message, tools: list[Tool]) -> str | ToolCall:
        language = detect_language(question)
        if last.tool_results:
            passages = json.loads(last.tool_results[0].text).get("passages")
            if not passages:
                return NO_ANSWER[language]
            return f"{passages[0]['text']} [{passages[0]['number']}]"
        for greeting, phrases in GREETINGS:
            if question.lower().strip(" .,!") in phrases:
                return greeting
        return ToolCall("fake-call", tools[0].name, {"query": question})
