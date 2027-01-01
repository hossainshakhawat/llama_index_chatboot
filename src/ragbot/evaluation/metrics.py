"""Run LlamaIndex evaluators against the existing RagApp (read-only use of retriever / answerer)."""

from __future__ import annotations

import asyncio
import logging
import statistics
import time
from dataclasses import asdict, dataclass, field
from typing import Any

from llama_index.core import QueryBundle
from llama_index.core.base.base_retriever import BaseRetriever
from llama_index.core.evaluation import (
    CorrectnessEvaluator,
    FaithfulnessEvaluator,
    RelevancyEvaluator,
    RetrieverEvaluator,
    SemanticSimilarityEvaluator,
)
from llama_index.core.schema import NodeWithScore, TextNode

from ragbot.app import RagApp
from ragbot.evaluation.dataset import EvalSample

log = logging.getLogger("ragbot.eval")

RETRIEVAL_METRICS = ["hit_rate", "mrr", "precision", "recall", "ap", "ndcg"]
RESPONSE_METRICS = ["correctness", "semantic_similarity", "faithfulness", "relevancy"]


def _doc_id(origin: str, fallback: str) -> str:
    """Ingested HF rows carry origin ``hf://repo/subset/split#<id>``; the part after '#' is the doc id."""
    return origin.rsplit("#", 1)[1] if "#" in origin else (origin or fallback)


class _DocLevelRetriever(BaseRetriever):
    """Adapts RetrieverService to a LlamaIndex retriever. Chunk hits are collapsed to document ids
    (first occurrence wins) so ranking metrics compare against document-level ground truth."""

    def __init__(self, app: RagApp, top_k: int | None, collection: str | None):
        super().__init__()
        self.app, self.top_k, self.collection = app, top_k, collection

    def _retrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        chunks = self.app.retriever.retrieve(query_bundle.query_str, top_k=self.top_k, collection=self.collection)
        seen, out = set(), []
        for c in chunks:
            did = _doc_id(c.metadata.get("origin", ""), c.node_id)
            if did not in seen:
                seen.add(did)
                out.append(NodeWithScore(node=TextNode(text=c.text, id_=did), score=c.score))
        log.debug("retriever: %r -> %d chunks -> %d unique docs %s", query_bundle.query_str[:100], len(chunks),
                  len(out), [(n.node.node_id, round(n.score or 0, 3)) for n in out])
        return out

    async def _aretrieve(self, query_bundle: QueryBundle) -> list[NodeWithScore]:
        chunks = await self.app.retriever.aretrieve(query_bundle.query_str, top_k=self.top_k, collection=self.collection)
        seen, out = set(), []
        for c in chunks:
            did = _doc_id(c.metadata.get("origin", ""), c.node_id)
            if did not in seen:
                seen.add(did)
                out.append(NodeWithScore(node=TextNode(text=c.text, id_=did), score=c.score))
        log.debug("retriever: %r -> %d chunks -> %d unique docs %s", query_bundle.query_str[:100], len(chunks),
                  len(out), [(n.node.node_id, round(n.score or 0, 3)) for n in out])
        return out


@dataclass
class SampleResult:
    question: str
    reference_answer: str
    expected_doc_id: str | None
    retrieved_doc_ids: list[str] = field(default_factory=list)
    retrieval: dict[str, float] = field(default_factory=dict)
    answer: str = ""
    contexts: list[str] = field(default_factory=list)
    response: dict[str, float | None] = field(default_factory=dict)
    feedback: dict[str, str] = field(default_factory=dict)
    error: str | None = None


def _mean(vals: list[float | None]) -> float | None:
    v = [x for x in vals if x is not None]
    return round(statistics.fmean(v), 4) if v else None


async def evaluate(
    app: RagApp,
    samples: list[EvalSample],
    *,
    do_retrieval: bool = True,
    do_response: bool = True,
    top_k: int | None = None,
    collection: str | None = None,
    mode: str | None = None,
    judge_llm: Any = None,
    concurrency: int = 2,
    response_metrics: list[str] | None = None,
    correctness_threshold: float = 4.0,
) -> dict:
    """Returns {"summary": {...}, "samples": [...]}."""
    judge = judge_llm or app.llm
    metrics = response_metrics or RESPONSE_METRICS
    retr_eval = RetrieverEvaluator.from_metric_names(
        RETRIEVAL_METRICS, retriever=_DocLevelRetriever(app, top_k, collection)
    )
    evaluators: dict[str, Any] = {}
    if "correctness" in metrics:
        evaluators["correctness"] = CorrectnessEvaluator(llm=judge, score_threshold=correctness_threshold)
    if "faithfulness" in metrics:
        evaluators["faithfulness"] = FaithfulnessEvaluator(llm=judge)
    if "relevancy" in metrics:
        evaluators["relevancy"] = RelevancyEvaluator(llm=judge)
    if "semantic_similarity" in metrics:
        evaluators["semantic_similarity"] = SemanticSimilarityEvaluator(embed_model=app.embed_model)

    log.info("Evaluating %d samples | retrieval=%s (%s) response=%s (%s) top_k=%s collection=%s mode=%s concurrency=%s judge=%s",
             len(samples), do_retrieval, ",".join(RETRIEVAL_METRICS), do_response, ",".join(evaluators), top_k,
             collection, mode, concurrency, type(judge).__name__)
    sem = asyncio.Semaphore(max(1, concurrency))
    total, done, t_start = len(samples), 0, time.perf_counter()

    async def one(s: EvalSample) -> SampleResult:
        nonlocal done
        r = SampleResult(s.question, s.reference_answer, s.doc_id)
        async with sem:
            t0 = time.perf_counter()
            tag = f"[row {s.row}]"
            log.info("%s START question=%r expected_doc_id=%s", tag, s.question[:200], s.doc_id)
            try:
                if do_retrieval and s.doc_id is None:
                    log.warning("%s retrieval skipped: sample has no expected doc id", tag)
                if do_retrieval and s.doc_id is not None:
                    res = await retr_eval.aevaluate(s.question, expected_ids=[s.doc_id])
                    r.retrieved_doc_ids = list(res.retrieved_ids)
                    r.retrieval = {k: float(v.score) for k, v in res.metric_dict.items()}
                    hit = s.doc_id in r.retrieved_doc_ids
                    log.info("%s RETRIEVAL expected=%s retrieved=%s rank=%s metrics=%s", tag, s.doc_id,
                             r.retrieved_doc_ids, r.retrieved_doc_ids.index(s.doc_id) + 1 if hit else "MISS",
                             {k: round(v, 3) for k, v in r.retrieval.items()})
                if do_response:
                    log.info("%s ANSWERING (mode=%s)", tag, mode)
                    ans = await app.answerer.ask(s.question, collection=collection, top_k=top_k, mode=mode)
                    r.answer, r.contexts = ans.text, [c.text for c in ans.sources]
                    log.info("%s ANSWER (%d chars, %d source chunks): %s", tag, len(r.answer), len(r.contexts), r.answer[:500])
                    log.info("%s REFERENCE: %s", tag, s.reference_answer[:500])
                    for name, ev in evaluators.items():
                        r.response[name], fb = await _run_one(name, ev, s, r)
                        if fb:
                            r.feedback[name] = fb
                        log.info("%s METRIC %s=%s | feedback: %s", tag, name, r.response[name], (fb or "")[:300])
            except Exception as e:  # keep going; report per-sample failure
                log.exception("%s FAILED: %s", tag, s.question)
                r.error = f"{type(e).__name__}: {e}"
            done += 1
            log.info("%s DONE in %.1fs (%d/%d completed, %.1fs elapsed)%s", tag, time.perf_counter() - t0, done, total,
                     time.perf_counter() - t_start, f" ERROR={r.error}" if r.error else "")
        return r

    results = await asyncio.gather(*(one(s) for s in samples))
    summary = _summarise(results, do_retrieval, evaluators, correctness_threshold, len(samples))
    log.info("Evaluation finished in %.1fs: %s", time.perf_counter() - t_start, summary)
    return {"summary": summary, "samples": [asdict(r) for r in results]}


async def _run_one(name: str, ev, s: EvalSample, r: SampleResult) -> tuple[float | None, str]:
    log.debug("[row %s] running %s evaluator", s.row, name)
    try:
        if name == "semantic_similarity":
            res = await ev.aevaluate(response=r.answer, reference=s.reference_answer)
        elif name == "correctness":
            res = await ev.aevaluate(query=s.question, response=r.answer, reference=s.reference_answer)
        else:  # faithfulness / relevancy need retrieved context
            if not r.contexts:
                log.warning("[row %s] %s skipped: no contexts retrieved", s.row, name)
                return None, "no contexts retrieved"
            res = await ev.aevaluate(query=s.question, response=r.answer, contexts=r.contexts)
        score = res.score
        if name in ("faithfulness", "relevancy"):
            score = 1.0 if res.passing else 0.0
        return (None if score is None else float(score)), (res.feedback or "")
    except Exception as e:
        log.warning("[row %s] %s evaluator failed: %s", s.row, name, e, exc_info=True)
        return None, f"evaluator error: {e}"


def _summarise(results: list[SampleResult], do_retrieval: bool, evaluators: dict, threshold: float, n: int) -> dict:
    out: dict[str, Any] = {"samples": n, "errors": sum(1 for r in results if r.error)}
    if do_retrieval:
        scored = [r for r in results if r.retrieval]
        out["retrieval"] = {"evaluated": len(scored),
                            **{m: _mean([r.retrieval.get(m) for r in scored]) for m in RETRIEVAL_METRICS}}
    if evaluators:
        resp: dict[str, Any] = {}
        for name in evaluators:
            vals = [r.response.get(name) for r in results if name in r.response]
            resp[name] = _mean(vals)
        if "correctness" in evaluators:
            scores = [v for v in (r.response.get("correctness") for r in results) if v is not None]
            resp["correctness_pass_rate"] = (
                round(sum(v >= threshold for v in scores) / len(scores), 4) if scores else None
            )
            resp["correctness_scale"] = "1-5"
        out["response"] = resp
    return out
