import pytest
from llama_index.core.llms import MockLLM

from ragbot.app import RagApp
from ragbot.config import ConfigError
from ragbot.evaluation import EvalDatasetConfig, evaluate, load_eval_samples
from ragbot.evaluation import dataset as ds_mod
from ragbot.retriever import RetrieverService

ROWS = [
    {"id": "a", "q": "tell me about apple", "ans": {"text": ["apple banana"]}, "ctx": "apple banana cherry " * 5},
    {"id": "b", "q": "my dog and cat", "ans": ["dog cat"], "ctx": "the dog and the cat play " * 5},
]


@pytest.fixture
def fake_hf(monkeypatch):
    monkeypatch.setattr(ds_mod, "_load_dataset", lambda **kw: iter(ROWS))


def test_dataset_fields_configurable(fake_hf):
    s = load_eval_samples(EvalDatasetConfig("org/name", question_field="q", answer_field="ans", id_field="id"))
    assert [x.question for x in s] == ["tell me about apple", "my dog and cat"]
    assert [x.reference_answer for x in s] == ["apple banana", "dog cat"]
    assert [x.doc_id for x in s] == ["a", "b"]


def test_dataset_bad_field_lists_columns(fake_hf):
    with pytest.raises(ConfigError, match="Available columns"):
        load_eval_samples(EvalDatasetConfig("org/name", question_field="nope", answer_field="ans"))


async def test_retrieval_metrics_end_to_end(fake_hf, settings, backend, embed, ingestor, monkeypatch):
    from ragbot.ingestion import sources as _s  # noqa: F401
    from ragbot.ingestion.sources import hf_dataset

    monkeypatch.setattr(hf_dataset, "_load_dataset", lambda **kw: iter(ROWS))
    ingestor.ingest({"type": "hf_dataset", "name": "t", "link": "org/name", "text_column": "ctx", "id_column": "id"},
                    collection="main")
    app = RagApp(settings)
    app.__dict__.update(backend=backend, embed_model=embed, llm=MockLLM(),
                        retriever=RetrieverService(backend, embed, settings.retrieval, settings.embedding, "main"))
    samples = load_eval_samples(EvalDatasetConfig("org/name", question_field="q", answer_field="ans", id_field="id"))
    rep = await evaluate(app, samples, do_response=False, top_k=2)
    assert rep["summary"]["retrieval"]["hit_rate"] == 1.0
    assert rep["summary"]["retrieval"]["mrr"] == 1.0
    assert rep["samples"][0]["retrieved_doc_ids"][0] == "a"


def test_summary_correctness_pass_rate_counts_scores_at_or_above_threshold():
    from ragbot.evaluation.metrics import SampleResult, _summarise

    def result(score):
        return SampleResult("q", "a", None, response={"correctness": score})

    results = [result(5.0), result(4.0), result(3.0), result(None)]
    out = _summarise(results, False, {"correctness": object()}, 4.0, len(results))
    assert out["response"]["correctness_pass_rate"] == round(2 / 3, 4)
    assert _summarise([result(None)], False, {"correctness": object()}, 4.0, 1)["response"][
        "correctness_pass_rate"
    ] is None
