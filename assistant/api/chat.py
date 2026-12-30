"""One chat turn as server-sent events: run the agent, save the turn and log the result."""

import json
import logging
import time
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from typing import Any
from uuid import UUID, uuid4, uuid5

from assistant.agent.loop import Agent, Answer
from assistant.api.schemas import AnswerUsage, ChatRequest
from assistant.core.pricing import Price, cost_usd
from assistant.history.base import SessionStore
from assistant.search.filters import Role

logger = logging.getLogger(__name__)


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@dataclass(frozen=True)
class Turn:
    session_id: UUID
    role: Role
    request_id: str = field(default_factory=lambda: uuid4().hex)
    started: float = field(default_factory=time.perf_counter)

    @property
    def history_id(self) -> UUID:
        """An employee must not see the history of a manager, even with the same session ID."""
        return uuid5(self.session_id, self.role)

    def duration_ms(self) -> int:
        return round((time.perf_counter() - self.started) * 1000)


class ChatService:
    def __init__(self, agent: Agent, sessions: SessionStore, prices: dict[str, Price]) -> None:
        self._agent = agent
        self._sessions = sessions
        self._prices = prices

    def stream(self, request: ChatRequest) -> Iterator[str]:
        """Yield the events. The turn is saved only after a complete answer."""
        turn = Turn(request.session_id or uuid4(), request.role)
        answer = Answer()
        try:
            history = self._sessions.history(turn.history_id)
            for item in self._agent.run(request.message, history, request.role):
                if isinstance(item, Answer):
                    answer = item
                else:
                    yield sse("token", {"text": item})
        except Exception as error:
            # The status 200 is already sent, so the error is an event. The details are only in the log.
            fields = {"request_id": turn.request_id, "error_code": getattr(error, "code", None)}
            logger.error("chat_failed", exc_info=True, extra={"fields": fields})
            message = "The answer could not be completed."
            yield sse("error", {"message": message, "request_id": turn.request_id})
            return

        usage = self._usage(answer)
        self._save(turn, request.message, answer, usage)
        self._log_answer(turn, answer, usage)
        yield sse("sources", {"sources": [asdict(source) for source in answer.sources]})
        yield sse("usage", asdict(usage))
        yield sse("done", {"session_id": str(turn.session_id), "request_id": turn.request_id})

    def _usage(self, answer: Answer) -> AnswerUsage:
        cost = cost_usd(
            self._prices,
            [
                (self._agent.model.model_id, answer.input_tokens, answer.output_tokens),
                (self._agent.retriever.model_id, answer.embedding_tokens, 0),
            ],
        )
        return AnswerUsage(answer.input_tokens, answer.output_tokens, answer.embedding_tokens, cost)

    def _save(self, turn: Turn, question: str, answer: Answer, usage: AnswerUsage) -> None:
        details = {"sources": [asdict(source) for source in answer.sources], **asdict(usage)}
        try:
            self._sessions.add_turn(turn.history_id, question, answer.text, details)
        except Exception:
            # The user already has the answer. Only the next question will not know about it.
            fields = {"request_id": turn.request_id}
            logger.error("history_not_saved", exc_info=True, extra={"fields": fields})

    def _log_answer(self, turn: Turn, answer: Answer, usage: AnswerUsage) -> None:
        fields = {
            "request_id": turn.request_id,
            "searches": answer.searches,
            "sources": len(answer.sources),
            "duration_ms": turn.duration_ms(),
            **asdict(usage),
        }
        logger.info("chat_answered", extra={"fields": fields})
