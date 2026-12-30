"""HTTP API: POST /chat streams server-sent events, GET / serves the chat page."""

import json
import logging
import secrets
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID, uuid4, uuid5

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, StringConstraints

from assistant.agent import Agent, Answer
from assistant.config import Settings
from assistant.factory import build_agent, build_sessions
from assistant.filters import Role
from assistant.logs import configure_logging
from assistant.pricing import Price, cost_usd, load_prices
from assistant.sessions import DynamoSessionStore, SessionStore

logger = logging.getLogger(__name__)
PAGE = Path(__file__).parent / "static" / "index.html"
MAX_MESSAGE_CHARS = 2000


class ChatRequest(BaseModel):
    message: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS)
    ]
    session_id: UUID | None = None
    role: Role = "employee"


def sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def stream_answer(
    agent: Agent,
    sessions: SessionStore | DynamoSessionStore,
    prices: dict[str, Price],
    request: ChatRequest,
) -> Iterator[str]:
    """Run the agent and turn its output into events. The turn is saved only after a complete answer."""
    request_id = uuid4().hex
    session_id = request.session_id or uuid4()
    # An employee must not see the history of a manager, even with the same session ID.
    history_id = uuid5(session_id, request.role)
    started = time.perf_counter()
    answer = Answer()
    try:
        for item in agent.run(request.message, sessions.history(history_id), request.role):
            if isinstance(item, Answer):
                answer = item
            else:
                yield sse("token", {"text": item})
    except Exception as error:
        # The status 200 is already sent, so the error is an event. The details are only in the log.
        fields = {"request_id": request_id, "error_code": getattr(error, "code", None)}
        logger.error("chat_failed", exc_info=True, extra={"fields": fields})
        yield sse("error", {"message": "The answer could not be completed.", "request_id": request_id})
        return

    usage = {
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "embedding_tokens": answer.embedding_tokens,
        "cost_usd": cost_usd(
            prices,
            [
                (agent.model.model_id, answer.input_tokens, answer.output_tokens),
                (agent.retriever.model_id, answer.embedding_tokens, 0),
            ],
        ),
    }
    sources = [asdict(source) for source in answer.sources]
    try:
        sessions.add_turn(history_id, request.message, answer.text, {"sources": sources, **usage})
    except Exception:
        # The user already has the answer. Only the next question will not know about it.
        logger.error("history_not_saved", exc_info=True, extra={"fields": {"request_id": request_id}})
    fields = {
        "request_id": request_id,
        "searches": answer.searches,
        "sources": len(answer.sources),
        "duration_ms": round((time.perf_counter() - started) * 1000),
        **usage,
    }
    logger.info("chat_answered", extra={"fields": fields})
    yield sse("sources", {"sources": sources})
    yield sse("usage", usage)
    yield sse("done", {"session_id": str(session_id), "request_id": request_id})


def create_app(settings: Settings | None = None, agent: Agent | None = None) -> FastAPI:
    configure_logging()
    settings = settings or Settings()
    agent = agent or build_agent(settings)
    prices = load_prices(settings.prices_path)
    sessions = build_sessions(settings)
    api_token = settings.api_token.get_secret_value() if settings.api_token else ""
    bearer = HTTPBearer(auto_error=False)
    app = FastAPI(title="Employee Knowledge Assistant")

    def check_token(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> None:
        given = credentials.credentials if credentials else ""
        if api_token and not secrets.compare_digest(given.encode(), api_token.encode()):
            raise HTTPException(401, "Invalid or missing token", {"WWW-Authenticate": "Bearer"})

    # The endpoints are plain functions, because boto3 and sqlite3 block. FastAPI runs them in threads.
    @app.post("/chat", dependencies=[Depends(check_token)])
    @app.post("/invocations", dependencies=[Depends(check_token)], include_in_schema=False)
    def chat(request: ChatRequest) -> StreamingResponse:
        if request.role != "employee" and not settings.trust_caller_role:
            raise HTTPException(403, "This service does not accept a role from the caller")
        return StreamingResponse(
            stream_answer(agent, sessions, prices, request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        if not agent.retriever.is_ready():
            raise HTTPException(503, "The index is empty. Run: python -m assistant.ingest")
        return {"status": "ok"}

    # /invocations and /ping are the container contract of Amazon Bedrock AgentCore Runtime.
    @app.get("/ping", include_in_schema=False)
    def ping() -> dict[str, str]:
        return {"status": "Healthy"}

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(PAGE)

    return app
