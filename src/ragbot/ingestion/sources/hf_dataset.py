"""HuggingFace dataset source: link / repo id, column mapping, auto-detect."""

from __future__ import annotations

import hashlib
import re
import string
from dataclasses import dataclass
from itertools import islice
from typing import Any, Iterable, Iterator
from urllib.parse import parse_qs, urlparse

from llama_index.core import Document

from ragbot.config import ConfigError, DataSourceConfig
from ragbot.ingestion.metadata import make_document
from ragbot.ingestion.sources.base import SourceLoader, register_source

_RESERVED = {"viewer", "tree", "blob", "resolve", "raw", "discussions", "commits", "settings", "edit", "viewer-embed"}
SAMPLE_ROWS = 200


@dataclass
class ParsedLink:
    repo_id: str
    subset: str | None = None
    split: str | None = None


def parse_hf_link(link: str) -> ParsedLink:
    """Accepts https://huggingface.co/datasets/<org>/<name>[/viewer/<subset>/<split>][?config=..&split=..]
    or a bare repo id ("org/name" or "name")."""
    link = link.strip()
    if "huggingface.co" not in link and "hf.co" not in link:
        if not re.fullmatch(r"[\w.-]+(/[\w.-]+)?", link):
            raise ConfigError(f"Not a HuggingFace dataset link or repo id: {link!r}")
        return ParsedLink(link)
    u = urlparse(link if "://" in link else "https://" + link)
    parts = [p for p in u.path.split("/") if p]
    if not parts or parts[0] != "datasets" or len(parts) < 2:
        raise ConfigError(f"Expected a huggingface.co/datasets/... link, got {link!r}")
    rest = parts[1:]
    if len(rest) >= 2 and rest[1] not in _RESERVED:
        repo_id, tail = f"{rest[0]}/{rest[1]}", rest[2:]
    else:
        repo_id, tail = rest[0], rest[1:]
    q = parse_qs(u.query)

    def first(*keys: str) -> str | None:
        for key in keys:
            if q.get(key):
                return q[key][0]
        return None

    subset = first("config", "subset")
    split = first("split")
    if tail and tail[0] == "viewer":
        if len(tail) > 1:
            subset = subset or tail[1]
        if len(tail) > 2:
            split = split or tail[2]
    return ParsedLink(repo_id, subset, split)


def _load_dataset(**kwargs):  # indirection so tests can inject an in-memory dataset
    from datasets import load_dataset

    return load_dataset(**kwargs)


def _template_fields(template: str) -> list[str]:
    return [f for _, f, _, _ in string.Formatter().parse(template) if f]


@register_source("hf_dataset")
class HFDatasetSource(SourceLoader):
    """Config keys: link | repo_id, subset, split, revision, text_column (name | list | "{a}\\n{b}" template),
    metadata_columns, id_column, limit, dedupe_text, streaming, token_env."""

    def __init__(self, cfg: DataSourceConfig):
        super().__init__(cfg)
        x = cfg.options
        link = x.get("link") or x.get("repo_id")
        if not link:
            raise ConfigError(f"data source {cfg.name!r}: 'link' (or 'repo_id') is required")
        p = parse_hf_link(link)
        self.repo_id = p.repo_id
        self.subset = x.get("subset") or p.subset
        self.split = x.get("split") or p.split or "train"
        self.revision = x.get("revision")
        self.limit = x.get("limit")
        self.dedupe = bool(x.get("dedupe_text", False))
        self.id_column = x.get("id_column")
        self.metadata_columns = list(x.get("metadata_columns") or [])
        self.text_spec = x.get("text_column")
        self.streaming = x.get("streaming")
        self.token_env = x.get("token_env")

    # --- dataset access
    def _open(self, *, streaming: bool) -> Iterable[dict]:
        from ragbot.config import get_secret

        token = get_secret(self.token_env, required=bool(self.token_env))
        kwargs: dict[str, Any] = dict(path=self.repo_id, split=self.split, streaming=streaming)
        if self.subset:
            kwargs["name"] = self.subset
        if self.revision:
            kwargs["revision"] = self.revision
        if token:
            kwargs["token"] = token.get_secret_value()
        return _load_dataset(**kwargs)

    def _sample(self, n: int = SAMPLE_ROWS) -> list[dict]:
        return list(islice(iter(self._open(streaming=True)), n))

    # --- columns
    def _resolve_text(self, columns: list[str], sample: list[dict]) -> tuple[list[str], str]:
        """Return (columns used, template). Raises with the available columns on a bad name."""
        spec = self.text_spec
        if spec is None:
            col = self._autodetect(columns, sample)
            self.notes["text_column"] = col
            self.notes["text_column_autodetected"] = True
            return [col], "{" + col + "}"
        if isinstance(spec, list):
            template, used = "\n".join("{" + c + "}" for c in spec), list(spec)
        elif "{" in spec:
            template, used = spec, _template_fields(spec)
        else:
            template, used = "{" + spec + "}", [spec]
        self.notes["text_column"] = spec
        self.notes["text_column_autodetected"] = False
        return used, template

    def _autodetect(self, columns: list[str], sample: list[dict]) -> str:
        skip = {self.id_column, *self.metadata_columns}
        best, best_len = None, -1.0
        for c in columns:
            if c in skip:
                continue
            vals = [v for r in sample if isinstance(v := r.get(c), str)]
            if not vals:
                continue
            avg = sum(len(v) for v in vals) / len(vals)
            if avg > best_len:
                best, best_len = c, avg
        if best is None:
            raise ConfigError(
                f"{self.repo_id}: could not auto-detect a text column (no string columns). Columns: {columns}"
            )
        return best

    def _check_columns(self, names: list[str], columns: list[str]) -> None:
        missing = [n for n in names if n and n not in columns]
        if missing:
            raise ConfigError(f"{self.repo_id}: unknown column(s) {missing}. Available columns: {columns}")

    # --- public
    def load(self) -> Iterator[Document]:
        streaming = self.streaming if self.streaming is not None else bool(self.limit)
        ds = self._open(streaming=streaming)
        rows = iter(ds)
        first = list(islice(rows, 1))
        if not first:
            return
        columns = list(first[0].keys())
        sample = first + (list(islice(rows, SAMPLE_ROWS - 1)) if self.text_spec is None else [])
        used, template = self._resolve_text(columns, sample)
        self._check_columns(used + self.metadata_columns + ([self.id_column] if self.id_column else []), columns)
        self.notes.update(repo_id=self.repo_id, subset=self.subset, split=self.split, revision=self.revision)

        def all_rows() -> Iterator[dict]:
            yield from sample
            yield from rows

        seen: set[str] = set()
        emitted = skipped = 0
        for i, row in enumerate(all_rows()):
            if self.limit and i >= self.limit:
                break
            try:
                text = template.format(**{c: ("" if row.get(c) is None else row.get(c)) for c in used}).strip()
            except (KeyError, IndexError) as e:
                raise ConfigError(f"Bad text template {template!r}: {e}") from e
            if not text:
                continue
            if self.dedupe:
                h = hashlib.sha1(text.encode()).hexdigest()
                if h in seen:
                    skipped += 1
                    continue
                seen.add(h)
            rid = row.get(self.id_column) if self.id_column else i
            doc_id = f"{self.repo_id}:{self.subset or '-'}:{self.split}:{rid}"
            meta = {c: row.get(c) for c in self.metadata_columns}
            meta.update(
                source_name=self.name,
                source_type="hf_dataset",
                origin=f"hf://{self.repo_id}/{self.subset or '-'}/{self.split}#{rid}",
            )
            emitted += 1
            yield make_document(text, doc_id, meta)
        self.notes.update(documents=emitted, duplicates_skipped=skipped)

    def describe(self) -> dict:
        sample = self._sample()
        if not sample:
            return {"type": "hf_dataset", "repo_id": self.repo_id, "rows_sampled": 0}
        columns = list(sample[0].keys())
        info = []
        for c in columns:
            vals = [r.get(c) for r in sample if r.get(c) is not None]
            strs = [v for v in vals if isinstance(v, str)]
            info.append(
                {
                    "column": c,
                    "type": type(vals[0]).__name__ if vals else "None",
                    "avg_len": round(sum(map(len, strs)) / len(strs), 1) if strs else None,
                }
            )
        detected = None
        try:
            detected = self._autodetect(columns, sample)
        except ConfigError:
            pass
        return {
            "type": "hf_dataset",
            "repo_id": self.repo_id,
            "subset": self.subset,
            "split": self.split,
            "rows_sampled": len(sample),
            "columns": info,
            "auto_text_column": detected,
            "sample_rows": [{k: (v[:120] if isinstance(v, str) else v) for k, v in r.items()} for r in sample[:3]],
        }
