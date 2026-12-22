"""Any OpenAI-compatible endpoint (OpenAI, Groq, OpenRouter, vLLM, LM Studio, ...)."""

from ragbot.config import ConfigError, EmbeddingConfig, LLMConfig
from ragbot.models.base import lazy_import, register_embedding, register_llm


def _key(cfg) -> str:
    # Local servers (LM Studio, vLLM) often need no key: fall back to a dummy value.
    secret = cfg.api_key(required=bool(cfg.api_key_env))
    return secret.get_secret_value() if secret else "not-needed"


@register_llm("openai_like")
def build_llm(cfg: LLMConfig):
    OpenAILike = lazy_import("llama_index.llms.openai_like", "OpenAILike", "openai-like")
    base = cfg.resolved_base_url()
    if not base:
        raise ConfigError("llm.base_url (or base_url_env) is required for provider 'openai_like'")
    kwargs = dict(
        model=cfg.model,
        api_base=base,
        api_key=_key(cfg),
        temperature=cfg.temperature,
        max_tokens=cfg.max_tokens,
        timeout=cfg.request_timeout,
        is_chat_model=cfg.is_chat_model,
        is_function_calling_model=cfg.is_function_calling_model,
    )
    if cfg.context_window:
        kwargs["context_window"] = cfg.context_window
    kwargs.update(cfg.extra)
    return OpenAILike(**kwargs)


@register_embedding("openai_like")
def build_embedding(cfg: EmbeddingConfig):
    OpenAILikeEmbedding = lazy_import("llama_index.embeddings.openai_like", "OpenAILikeEmbedding", "openai-like")
    base = cfg.resolved_base_url()
    if not base:
        raise ConfigError("embedding.base_url (or base_url_env) is required for provider 'openai_like'")
    kwargs = dict(
        model_name=cfg.model,
        api_base=base,
        api_key=_key(cfg),
        embed_batch_size=cfg.batch_size,
    )
    kwargs.update(cfg.extra)
    return OpenAILikeEmbedding(**kwargs)
