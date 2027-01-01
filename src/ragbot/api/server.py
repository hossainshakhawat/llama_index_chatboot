"""FastAPI server: a thin layer over RagApp (no RAG logic here).

POST /ask    {"question": "..."}  ->  {"answer": "...", "sources": [...], ...}
GET  /health
"""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import FastAPI, Request
from starlette.exceptions import HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.datastructures import Headers
from starlette.types import ASGIApp, Receive, Scope, Send
from pydantic import BaseModel, Field

from ragbot.app import RagApp
from ragbot.config import ConfigError

log = logging.getLogger("ragbot.api")


MAX_BODY = 65_536


class BodyLimit:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        length = Headers(scope=scope).get("content-length", "0")
        if not length.isascii() or not length.isdecimal():
            return await JSONResponse({"code": "invalid_request"}, 400)(scope, receive, send)
        if len(length) > 20 or int(length) > MAX_BODY:
            return await JSONResponse({"code": "body_too_large"}, 413)(scope, receive, send)

        remaining = MAX_BODY

        async def bounded_receive():
            nonlocal remaining
            message = await receive()
            remaining -= len(message.get("body", b""))
            if remaining < 0:
                raise HTTPException(413)
            return message

        await self.app(scope, bounded_receive, send)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=4096)
    collection: list[str] | None = Field(None, description="Collections to search (default: configured one)")
    top_k: int | None = Field(None, ge=1)
    mode: Literal["agent", "query"] | None = None
    session_id: str | None = Field(None, description="Reuse to keep conversation memory; omit for a stateless call")
    include_sources: bool = True


class Source(BaseModel):
    source: str
    collection: str
    score: float | None
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source] = []
    mode: str
    session_id: str | None = None


def create_app(rag: RagApp | None = None) -> FastAPI:
    """``rag`` defaults to ``RagApp.from_config()`` (profile via RAGBOT_PROFILE); built lazily on first use."""
    holder: dict[str, RagApp] = {}

    def get_rag() -> RagApp:
        if rag is not None:
            return rag
        if "app" not in holder:
            holder["app"] = RagApp.from_config()
        return holder["app"]

    api = FastAPI(title="ragbot API", version="0.1.0")

    api.add_middleware(BodyLimit)

    @api.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return JSONResponse({"code": "invalid_request"}, 422)

    @api.exception_handler(HTTPException)
    async def request_error(request: Request, exc: HTTPException):
        code = "body_too_large" if exc.status_code == 413 else "invalid_request"
        return JSONResponse({"code": code}, exc.status_code, headers=exc.headers)

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @api.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse | JSONResponse:
        try:
            ans = await get_rag().answerer.ask(
                req.question, session_id=req.session_id, collection=req.collection, top_k=req.top_k, mode=req.mode
            )
            sources = [Source(source=c.source, collection=c.collection, score=c.score, text=c.text) for c in ans.sources]
            return AskResponse(answer=ans.text, sources=sources if req.include_sources else [], mode=ans.mode,
                               session_id=ans.session_id)
        except ConfigError:
            return JSONResponse({"code": "configuration_error"}, 400)
        except Exception:
            log.error("ask failed")
            return JSONResponse({"code": "ask_failed"}, 500)

    return api
