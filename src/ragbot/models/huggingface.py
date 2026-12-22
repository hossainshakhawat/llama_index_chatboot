"""HuggingFace: local (transformers / sentence-transformers) and the hosted Inference API."""

from ragbot.config import EmbeddingConfig, LLMConfig
from ragbot.models.base import lazy_import, register_embedding, register_llm


def _token(cfg) -> str | None:
    s = cfg.token(required=bool(cfg.token_env))
    return s.get_secret_value() if s else None


# ---- local
@register_llm("huggingface")
def build_local_llm(cfg: LLMConfig):
    HuggingFaceLLM = lazy_import("llama_index.llms.huggingface", "HuggingFaceLLM", "hf-local")
    kwargs = dict(
        model_name=cfg.model,
        tokenizer_name=cfg.model,
        context_window=cfg.context_window or 4096,
        max_new_tokens=cfg.max_tokens or 512,
        generate_kwargs={"temperature": max(cfg.temperature, 1e-3), "do_sample": cfg.temperature > 0},
        device_map="auto",
    )
    kwargs.update(cfg.extra)
    return HuggingFaceLLM(**kwargs)


@register_embedding("huggingface")
def build_local_embedding(cfg: EmbeddingConfig):
    HuggingFaceEmbedding = lazy_import("llama_index.embeddings.huggingface", "HuggingFaceEmbedding", "hf-local")
    kwargs = dict(model_name=cfg.model, embed_batch_size=cfg.batch_size)
    if cfg.max_input_tokens:
        kwargs["max_length"] = cfg.max_input_tokens
    kwargs.update(cfg.extra)
    return HuggingFaceEmbedding(**kwargs)


# ---- hosted Inference API
@register_llm("huggingface_api")
def build_api_llm(cfg: LLMConfig):
    HuggingFaceInferenceAPI = lazy_import("llama_index.llms.huggingface_api", "HuggingFaceInferenceAPI", "hf-api")
    kwargs = dict(
        model=cfg.model,
        token=_token(cfg),
        temperature=cfg.temperature,
        timeout=cfg.request_timeout,
        is_function_calling_model=cfg.is_function_calling_model,
    )
    if cfg.context_window:
        kwargs["context_window"] = cfg.context_window
    kwargs.update(cfg.extra)
    return HuggingFaceInferenceAPI(**kwargs)


@register_embedding("huggingface_api")
def build_api_embedding(cfg: EmbeddingConfig):
    Emb = lazy_import("llama_index.embeddings.huggingface_api", "HuggingFaceInferenceAPIEmbedding", "hf-api")
    kwargs = dict(model_name=cfg.model, token=_token(cfg), embed_batch_size=cfg.batch_size)
    kwargs.update(cfg.extra)
    return Emb(**kwargs)
