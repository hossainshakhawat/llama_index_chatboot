"""FastAPI server: a thin layer over RagApp (no RAG logic here).

POST /ask    {"question": "..."}  ->  {"answer": "...", "sources": [...], ...}
GET  /health
"""

from __future__ import annotations

import logging
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from ragbot.app import RagApp
from ragbot.config import ConfigError

log = logging.getLogger("ragbot.api")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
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

    @api.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    @api.post("/ask", response_model=AskResponse)
    async def ask(req: AskRequest) -> AskResponse:
        try:
            ans = await get_rag().answerer.ask(
                req.question, session_id=req.session_id, collection=req.collection, top_k=req.top_k, mode=req.mode
            )
        except ConfigError as e:
            raise HTTPException(400, str(e))
        except Exception as e:
            log.exception("ask failed")
            raise HTTPException(500, f"{type(e).__name__}: {e}")
        sources = [Source(source=c.source, collection=c.collection, score=c.score, text=c.text) for c in ans.sources]
        return AskResponse(answer=ans.text, sources=sources if req.include_sources else [], mode=ans.mode,
                           session_id=ans.session_id)

    return api
