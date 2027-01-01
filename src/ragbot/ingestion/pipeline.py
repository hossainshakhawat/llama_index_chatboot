"""Ingestion: sources -> SentenceSplitter(chunk_size, chunk_overlap) -> embeddings -> vector store."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator

from llama_index.core import Document
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.ingestion import DocstoreStrategy, IngestionPipeline
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.node_parser.text.utils import split_by_sentence_tokenizer_internal
from llama_index.core.storage.docstore import SimpleDocumentStore
from nltk.tokenize import PunktSentenceTokenizer

from ragbot.config import ChunkingConfig, ConfigError, DataSourceConfig, Settings
from ragbot.ingestion.sources import build_loader
from ragbot.store.base import CollectionSignature, IncompatibleCollectionError, VectorStoreBackend

log = logging.getLogger("ragbot.ingest")
BATCH_SIZE = 500

SourceSpec = "str | Path | dict | DataSourceConfig | list | None"


@dataclass
class SourceReport:
    name: str
    type: str
    collection: str
    documents: int = 0
    notes: dict = field(default_factory=dict)


@dataclass
class IngestReport:
    collection: str
    chunk_size: int
    chunk_overlap: int
    sources: list[SourceReport] = field(default_factory=list)
    documents_loaded: int = 0
    documents_changed: int = 0
    nodes_added: int = 0
    total_in_collection: int = 0
    reset: bool = False
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _batched(it: Iterable[Document], n: int) -> Iterator[list[Document]]:
    it = iter(it)
    while batch := list(islice(it, n)):
        yield batch


def is_hf_reference(s: str) -> bool:
    return "huggingface.co/datasets" in s or "hf.co/datasets" in s


def resolve_sources(settings: Settings, source: Any) -> list[DataSourceConfig]:
    """Normalise whatever the caller passed into DataSourceConfig objects."""
    if source is None:
        if not settings.data_sources:
            raise ConfigError("No data_sources configured and no source given.")
        return list(settings.data_sources)
    if isinstance(source, (list, tuple)):
        return [s for item in source for s in resolve_sources(settings, item)]
    if isinstance(source, DataSourceConfig):
        return [source]
    if isinstance(source, dict):
        d = dict(source)
        d.setdefault("name", d.get("link") or d.get("path") or "adhoc")
        return [DataSourceConfig.model_validate(d)]
    s = str(source)
    for cfg in settings.data_sources:  # a configured name
        if cfg.name == s:
            return [cfg]
    if is_hf_reference(s):
        return [DataSourceConfig(type="hf_dataset", name=s.rstrip("/").split("/")[-1], link=s)]
    p = Path(s).expanduser()
    if p.exists():
        return [DataSourceConfig(type="file" if p.is_file() else "folder", name=p.name, path=str(p))]
    if "/" in s and not s.startswith((".", "/", "~")) and s.count("/") == 1:  # bare HF repo id "org/name"
        return [DataSourceConfig(type="hf_dataset", name=s.split("/")[-1], link=s)]
    names = [c.name for c in settings.data_sources]
    raise ConfigError(f"Cannot resolve source {s!r}: not a configured name {names}, existing path, or HF link.")


class Ingestor:
    def __init__(self, settings: Settings, backend: VectorStoreBackend, embed_model: BaseEmbedding):
        self.settings, self.backend, self.embed_model = settings, backend, embed_model

    # ------------------------------------------------------------ helpers
    def signature(self, chunk: ChunkingConfig | None = None, dim: int | None = None) -> CollectionSignature:
        e = self.settings.embedding
        return CollectionSignature(e.provider, e.model, dim, chunk.chunk_size if chunk else None,
                                   chunk.chunk_overlap if chunk else None)

    def _chunking(self, chunk_size: int | None, chunk_overlap: int | None) -> ChunkingConfig:
        base = self.settings.chunking
        return ChunkingConfig(
            chunk_size=chunk_size or base.chunk_size,
            chunk_overlap=base.chunk_overlap if chunk_overlap is None else chunk_overlap,
        )

    def inspect(self, source: Any) -> list[dict]:
        return [build_loader(c).describe() for c in resolve_sources(self.settings, source)]

    # ------------------------------------------------------------ main
    def ingest(
        self,
        source: Any = None,
        collection: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        reset: bool = False,
    ) -> list[IngestReport]:
        """Ingest one or many sources. Returns one IngestReport per target collection.

        Collection precedence: ``collection`` argument > the source's own ``collection:`` > store.collection.
        """
        chunking = self._chunking(chunk_size, chunk_overlap)
        by_collection: dict[str, list[DataSourceConfig]] = {}
        for cfg in resolve_sources(self.settings, source):
            target = collection or cfg.collection or self.settings.store.collection
            by_collection.setdefault(target, []).append(cfg)
        return [self._ingest_collection(c, cfgs, chunking, reset) for c, cfgs in by_collection.items()]

    def _ingest_collection(self, collection: str, cfgs: list[DataSourceConfig], chunking: ChunkingConfig,
                           reset: bool) -> IngestReport:
        report = IngestReport(collection, chunking.chunk_size, chunking.chunk_overlap, reset=reset)
        limit = self.settings.embedding.max_input_tokens
        if limit and chunking.chunk_size > limit:
            msg = (f"chunk_size={chunking.chunk_size} exceeds the embedding model's max input ({limit} tokens); "
                   f"chunks will be truncated when embedded.")
            log.warning(msg)
            report.warnings.append(msg)

        if reset:
            self.backend.delete_collection(collection)

        dim = len(self.embed_model.get_text_embedding("dimension probe"))
        sig = self.signature(chunking, dim)
        self.backend.check_compatible(collection, sig, ingesting=True)

        docstore_path = self.backend.docstore_path(collection)
        existing = self.backend.count(collection) if self.backend.exists(collection) else 0
        docstore = self._load_docstore(docstore_path)
        n_docs = len(docstore.get_all_document_hashes())
        if n_docs and existing == 0:
            msg = f"docstore for {collection!r} was stale (vector store empty); rebuilding it."
            log.warning(msg)
            report.warnings.append(msg)
            docstore_path.unlink(missing_ok=True)
            docstore = self._load_docstore(docstore_path)
        elif existing > 0 and n_docs == 0:
            raise IncompatibleCollectionError(
                f"Collection {collection!r} has {existing} vectors but no docstore, so re-ingesting would "
                f"create duplicates. Re-run with reset=True."
            )

        vector_store = self.backend.get_vector_store(collection)
        self.backend.register_signature(collection, sig)
        # Use the same Punkt spans without loading the unrelated stopword corpus,
        # which NLTK rejects on hard-linked installs.
        punkt = PunktSentenceTokenizer()
        splitter = SentenceSplitter(
            chunk_size=chunking.chunk_size,
            chunk_overlap=chunking.chunk_overlap,
            chunking_tokenizer_fn=lambda text: split_by_sentence_tokenizer_internal(text, punkt),
        )
        pipeline = IngestionPipeline(
            transformations=[splitter, self.embed_model],
            vector_store=vector_store,
            docstore=docstore,
            docstore_strategy=DocstoreStrategy.UPSERTS,
            disable_cache=True,
        )
        changed_docs: set[str] = set()
        for cfg in cfgs:
            loader = build_loader(cfg)
            sr = SourceReport(cfg.name, cfg.type, collection)
            for batch in _batched(loader.load(), BATCH_SIZE):
                nodes = pipeline.run(documents=batch)
                sr.documents += len(batch)
                report.nodes_added += len(nodes)
                changed_docs.update(n.ref_doc_id for n in nodes if n.ref_doc_id)
                docstore.persist(str(docstore_path))
                log.info("[%s] %s: %d docs, %d new chunks so far", collection, cfg.name, sr.documents,
                         report.nodes_added)
            sr.notes = loader.notes
            report.sources.append(sr)
            report.documents_loaded += sr.documents
        report.documents_changed = len(changed_docs)
        report.total_in_collection = self.backend.count(collection)
        return report

    @staticmethod
    def _load_docstore(path: Path) -> SimpleDocumentStore:
        path.parent.mkdir(parents=True, exist_ok=True)
        return SimpleDocumentStore.from_persist_path(str(path)) if path.exists() else SimpleDocumentStore()
