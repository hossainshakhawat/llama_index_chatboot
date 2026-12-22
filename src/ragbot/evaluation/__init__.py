"""Standalone RAG evaluation (LlamaIndex evaluators). Reads from the existing app; changes nothing in it."""

from ragbot.evaluation.dataset import EvalDatasetConfig, EvalSample, load_eval_samples
from ragbot.evaluation.metrics import evaluate

__all__ = ["EvalDatasetConfig", "EvalSample", "load_eval_samples", "evaluate"]
