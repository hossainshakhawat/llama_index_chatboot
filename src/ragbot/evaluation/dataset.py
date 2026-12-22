"""Load an evaluation set from a HuggingFace dataset with configurable question/answer field names."""

from __future__ import annotations

import logging

from dataclasses import dataclass, field
from itertools import islice
from typing import Any

from ragbot.config import ConfigError
from ragbot.ingestion.sources.hf_dataset import _load_dataset, parse_hf_link  # reuse, don't modify


log = logging.getLogger("ragbot.eval.dataset")


@dataclass
class EvalSample:
    question: str
    reference_answer: str
    # Ground-truth id of the source document. Matches the id used at ingestion time
    # (the ``id_column`` value, or the row index when no id column was configured).
    doc_id: str | None = None
    row: int = 0


@dataclass
class EvalDatasetConfig:
    link: str                         # HF URL or repo id
    question_field: str = "question"
    answer_field: str = "answer"
    id_field: str | None = None       # optional: column holding the id of the relevant document
    subset: str | None = None
    split: str | None = None
    limit: int | None = None
    token: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def _as_text(v: Any) -> str:
    """Normalise answer cells: str | list | {"text": [...]} (SQuAD style) | other -> str."""
    if v is None:
        return ""
    if isinstance(v, dict):
        v = v.get("text", next(iter(v.values()), ""))
    if isinstance(v, (list, tuple)):
        return _as_text(v[0]) if v else ""
    return str(v).strip()


def load_eval_samples(cfg: EvalDatasetConfig) -> list[EvalSample]:
    p = parse_hf_link(cfg.link)
    kwargs: dict[str, Any] = dict(path=p.repo_id, split=cfg.split or p.split or "test", streaming=bool(cfg.limit))
    if cfg.subset or p.subset:
        kwargs["name"] = cfg.subset or p.subset
    if cfg.token:
        kwargs["token"] = cfg.token
    log.info("Loading eval dataset repo=%s subset=%s split=%s streaming=%s limit=%s",
             p.repo_id, kwargs.get("name"), kwargs["split"], kwargs["streaming"], cfg.limit)
    rows = iter(_load_dataset(**kwargs))
    first = list(islice(rows, 1))
    if not first:
        raise ConfigError(f"{p.repo_id}: dataset is empty")
    columns = list(first[0].keys())
    needed = [cfg.question_field, cfg.answer_field] + ([cfg.id_field] if cfg.id_field else [])
    log.info("Dataset columns: %s", columns)
    missing = [c for c in needed if c not in columns]
    if missing:
        raise ConfigError(f"{p.repo_id}: unknown field(s) {missing}. Available columns: {columns}")

    samples: list[EvalSample] = []
    skipped = 0
    for i, row in enumerate(islice(_chain(first, rows), cfg.limit)):
        q, a = _as_text(row.get(cfg.question_field)), _as_text(row.get(cfg.answer_field))
        if not q:
            skipped += 1
            log.debug("row %d skipped: empty question", i)
            continue
        rid = row.get(cfg.id_field) if cfg.id_field else i
        samples.append(EvalSample(q, a, None if rid is None else str(rid), i))
    if not samples:
        raise ConfigError("No usable rows (empty questions).")
    log.info("Loaded %d eval samples (%d skipped for empty question); id_field=%s, missing doc_id: %d",
             len(samples), skipped, cfg.id_field or "<row index>", sum(s.doc_id is None for s in samples))
    return samples


def _chain(*its):
    for it in its:
        yield from it
