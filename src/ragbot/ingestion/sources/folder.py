from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

from llama_index.core import Document, SimpleDirectoryReader

from ragbot.config import ConfigError
from ragbot.ingestion.metadata import make_document
from ragbot.ingestion.sources.base import SourceLoader, register_source


def _stable_meta(path: str) -> dict:
    # SimpleDirectoryReader's defaults include last_accessed_date, which changes on every read and
    # would change the document hash -> every re-ingest would re-embed everything. Keep it stable.
    return {"file_name": os.path.basename(path), "file_path": str(path)}


@register_source("folder", "file")
class FolderSource(SourceLoader):
    """Config keys: path, recursive (folder), required_exts, exclude."""

    def _reader(self) -> SimpleDirectoryReader:
        path = self.cfg.options.get("path")
        if not path:
            raise ConfigError(f"data source {self.name!r}: 'path' is required")
        p = Path(path).expanduser()
        if not p.exists():
            raise ConfigError(f"data source {self.name!r}: path does not exist: {p}")
        common: dict[str, Any] = dict(filename_as_id=True, file_metadata=_stable_meta)
        if p.is_file():
            return SimpleDirectoryReader(input_files=[str(p)], **common)
        return SimpleDirectoryReader(
            input_dir=str(p),
            recursive=bool(self.cfg.options.get("recursive", True)),
            required_exts=self.cfg.options.get("required_exts"),
            exclude=self.cfg.options.get("exclude"),
            **common,
        )

    def load(self) -> Iterable[Document]:
        n = 0
        for docs in self._reader().iter_data():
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
        files = [str(f) for f in r.input_files]
        return {"type": self.cfg.type, "name": self.name, "files": len(files), "sample_files": files[:5]}
