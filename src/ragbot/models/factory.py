"""build_llm / build_embedding: the only entry points the rest of the app uses."""

from __future__ import annotations

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.llms import LLM

from ragbot.config import EmbeddingConfig, LLMConfig
from ragbot.models import huggingface, ollama, openai_like  # noqa: F401  (register providers)
from ragbot.models.base import get_embedding_builder, get_llm_builder


def build_llm(cfg: LLMConfig) -> LLM:
    return get_llm_builder(cfg.provider)(cfg)


def build_embedding(cfg: EmbeddingConfig) -> BaseEmbedding:
    return get_embedding_builder(cfg.provider)(cfg)
