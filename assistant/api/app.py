"""HTTP API: POST /chat streams server-sent events, GET / serves the chat page."""

import logging
import secrets
from pathlib import Path
from typing import Annotated
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler, request_validation_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from assistant.agent.loop import Agent
from assistant.api.chat import ChatService
from assistant.api.schemas import ChatRequest
from assistant.core.config import Settings
from assistant.core.logs import configure_logging
from assistant.core.pricing import load_prices
from assistant.factory import build_agent, build_sessions, build_source_links

logger = logging.getLogger(__name__)
PAGE = Path(__file__).parent / "static" / "index.html"


def log_rejection(status: int) -> None:
    """The final event of a request that never reached the agent. Its role was not accepted, so it is null."""
    fields = {"request_id": uuid4().hex, "role": None, "duration_ms": 0, "error_code": f"HTTP{status}"}
    logger.warning("chat_rejected", extra={"fields": fields})


def create_app(settings: Settings | None = None, agent: Agent | None = None) -> FastAPI:
    configure_logging()
    settings = settings or Settings()
    agent = agent or build_agent(settings)
    service = ChatService(
        agent, build_sessions(settings), load_prices(settings.prices_path), build_source_links(settings)
    )
    api_token = settings.api_token.get_secret_value() if settings.api_token else ""
    bearer = HTTPBearer(auto_error=False)
    app = FastAPI(title="Employee Knowledge Assistant")

    def check_token(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)]) -> None:
        given = credentials.credentials if credentials else ""
        if api_token and not secrets.compare_digest(given.encode(), api_token.encode()):
            raise HTTPException(401, "Invalid or missing token", {"WWW-Authenticate": "Bearer"})

    @app.exception_handler(HTTPException)
    async def log_rejected(request: Request, error: HTTPException) -> Response:
        if request.method == "POST":
            log_rejection(error.status_code)
        return await http_exception_handler(request, error)

    @app.exception_handler(RequestValidationError)
    async def log_invalid(request: Request, error: RequestValidationError) -> Response:
        log_rejection(422)
        return await request_validation_exception_handler(request, error)

    # The endpoints are plain functions, because boto3 and sqlite3 block. FastAPI runs them in threads.
    @app.post("/chat", dependencies=[Depends(check_token)])
    @app.post("/invocations", dependencies=[Depends(check_token)], include_in_schema=False)
    def chat(request: ChatRequest) -> StreamingResponse:
        if request.role != "employee" and not settings.trust_caller_role:
            raise HTTPException(403, "This service does not accept a role from the caller")
        return StreamingResponse(
            service.stream(request),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.get("/health")
    def health() -> dict[str, str]:
        if not agent.retriever.is_ready():
            raise HTTPException(503, "The index is empty. Run: python -m assistant.ingestion.run")
        return {"status": "ok"}

    # /invocations and /ping are the container contract of Amazon Bedrock AgentCore Runtime.
    @app.get("/ping", include_in_schema=False)
    def ping() -> dict[str, str]:
        return {"status": "Healthy"}

    @app.get("/", include_in_schema=False)
    def page() -> FileResponse:
        return FileResponse(PAGE)

    return app
