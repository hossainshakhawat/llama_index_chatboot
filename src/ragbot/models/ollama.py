from ragbot.config import EmbeddingConfig, LLMConfig
from ragbot.models.base import lazy_import, register_embedding, register_llm

DEFAULT_URL = "http://localhost:11434"


@register_llm("ollama")
def build_llm(cfg: LLMConfig):
    Ollama = lazy_import("llama_index.llms.ollama", "Ollama", "ollama")
    kwargs = dict(
        model=cfg.model,
        base_url=cfg.resolved_base_url() or DEFAULT_URL,
        temperature=cfg.temperature,
        request_timeout=cfg.request_timeout,
        is_function_calling_model=cfg.is_function_calling_model,
        context_window=cfg.context_window or -1,
    )
    kwargs.update(cfg.extra)
    return Ollama(**kwargs)


@register_embedding("ollama")
def build_embedding(cfg: EmbeddingConfig):
    OllamaEmbedding = lazy_import("llama_index.embeddings.ollama", "OllamaEmbedding", "ollama")
    kwargs = dict(
        model_name=cfg.model,
        base_url=cfg.resolved_base_url() or DEFAULT_URL,
        embed_batch_size=cfg.batch_size,
    )
    kwargs.update(cfg.extra)
    return OllamaEmbedding(**kwargs)
