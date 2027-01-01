from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Iterable

from fsspec.implementations.local import LocalFileSystem
from llama_index.core import Document, SimpleDirectoryReader

from ragbot.config import ConfigError
from ragbot.ingestion.metadata import make_document
from ragbot.ingestion.sources.base import SourceLoader, register_source


class _FolderFS(LocalFileSystem):
    """Filter links during discovery, before the reader can descend or open a file."""

    cachable = False

    def __init__(self, root: Path):
        super().__init__()
        self.root = root.resolve()
        self.skipped: set[str] = set()

    def ls(self, path, detail=False, **kwargs):
        entries = []
        for item in super().ls(path, detail=True, **kwargs):
            if item["islink"]:
                link = Path(item["name"])
                try:
                    inside = link.resolve(strict=True).is_relative_to(self.root)
                except (OSError, RuntimeError):
                    inside = False
                if not inside:
                    name = str(link.parent.resolve().relative_to(self.root) / link.name)
                    if name not in self.skipped:
                        logging.getLogger(__name__).warning("Skipped link %s: outside source or unresolved", name)
                        self.skipped.add(name)
                    continue
            entries.append(item if detail else item["name"])
        return entries


def _stable_meta(path: str) -> dict:
    # SimpleDirectoryReader's defaults include last_accessed_date, which changes on every read and
    # would change the document hash -> every re-ingest would re-embed everything. Keep it stable.
    return {"file_name": os.path.basename(path), "file_path": str(path)}


@register_source("folder", "file")
class FolderSource(SourceLoader):
    """Config keys: path, recursive (folder), required_exts, exclude."""

    def _reader(self) -> SimpleDirectoryReader | None:
        path = self.cfg.model_extra.get("path")
        if not path:
            raise ConfigError(f"data source {self.name!r}: 'path' is required")
        p = Path(path).expanduser()
        if not p.exists():
            raise ConfigError(f"data source {self.name!r}: path does not exist: {p}")
        common = dict(filename_as_id=True, file_metadata=_stable_meta)
        if p.is_file():
            return SimpleDirectoryReader(input_files=[str(p)], **common)
        fs = _FolderFS(p)
        self.notes.pop("skipped_links", None)
        try:
            reader = SimpleDirectoryReader(
                input_dir=str(p), fs=fs,
                recursive=bool(self.cfg.model_extra.get("recursive", True)),
                required_exts=self.cfg.model_extra.get("required_exts"),
                exclude=self.cfg.model_extra.get("exclude"),
                **common,
            )
        except ValueError as exc:
            if not fs.skipped or not str(exc).startswith("No files found in "):
                raise
            reader = None
        if fs.skipped:
            self.notes["skipped_links"] = sorted(fs.skipped)
        return reader

    def load(self) -> Iterable[Document]:
        n = 0
        reader = self._reader()
        for docs in reader.iter_data() if reader else ():
            for d in docs:
                if not d.text or not d.text.strip():
                    continue
                n += 1
                meta = dict(d.metadata)
                meta.update(source_name=self.name, source_type=self.cfg.type, origin=meta.get("file_path", ""))
                yield make_document(d.text, d.doc_id, meta)
        self.notes["documents"] = n

    def describe(self) -> dict:
        r = self._reader()
        files = [Path(f).name for f in r.input_files] if r else []
        return {"type": self.cfg.type, "name": self.name, "files": len(files), "sample_files": files[:5]}
