"""Metadata hygiene shared by all sources."""

from __future__ import annotations

import json
from typing import Any

from llama_index.core import Document

MAX_META_STR = 1000


def coerce_value(v: Any) -> str | int | float | bool | None:
    """Chroma accepts only scalar metadata. Coerce or drop everything else."""
    if v is None:
        return None
    if isinstance(v, (bool, int, float)):
        return v
    if isinstance(v, str):
        return v[:MAX_META_STR]
    try:
        return json.dumps(v, default=str, ensure_ascii=False)[:MAX_META_STR]
    except Exception:
        return str(v)[:MAX_META_STR]


def coerce_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for k, v in meta.items():
        cv = coerce_value(v)
        if cv is not None:
            out[str(k)] = cv
    return out


def make_document(text: str, doc_id: str, metadata: dict[str, Any]) -> Document:
    """Build a Document whose metadata is stored (for citations/filters) but never embedded or sent to the
    LLM as text. This keeps long metadata from eating the chunk budget (SentenceSplitter raises when
    metadata is longer than chunk_size)."""
    meta = coerce_metadata(metadata)
    return Document(
        text=text,
        id_=doc_id,
        metadata=meta,
        excluded_embed_metadata_keys=list(meta),
        excluded_llm_metadata_keys=list(meta),
    )
