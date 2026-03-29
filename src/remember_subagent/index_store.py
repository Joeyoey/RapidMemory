from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

try:
    import faiss
except ImportError:  # pragma: no cover - optional dependency
    faiss = None

try:
    from sentence_transformers import SentenceTransformer
except ImportError:  # pragma: no cover - optional dependency
    SentenceTransformer = None

from .chunking import chunk_text, iter_search_files, locate_line_span


@dataclass
class ChunkRecord:
    chunk_id: int
    file: str
    start_line: int
    end_line: int
    text: str


class MemoryIndex:
    def __init__(self, index_dir: Path, embed_model_name: str):
        self.index_dir = index_dir
        self.embed_model_name = embed_model_name
        self.embedder: SentenceTransformer | None = None
        self.faiss_index: "faiss.IndexFlatIP | None" = None
        self.records: list[ChunkRecord] = []
        self.bm25: BM25Okapi | None = None

    @property
    def metadata_path(self) -> Path:
        return self.index_dir / "metadata.json"

    def _load_embedder(self, embed_model_name: str) -> SentenceTransformer:
        if SentenceTransformer is None:
            raise RuntimeError(
                "Semantic retrieval extras are not installed. "
                "Install with `pip install -e .[semantic]`."
            )
        candidates = [
            embed_model_name,
            "sentence-transformers/all-MiniLM-L6-v2",
            "sentence-transformers/paraphrase-MiniLM-L3-v2",
        ]
        last_error: Exception | None = None
        for candidate in candidates:
            try:
                model = SentenceTransformer(candidate)
                self.embed_model_name = candidate
                return model
            except Exception as exc:  # pragma: no cover - backend/library-specific
                last_error = exc

        raise RuntimeError(
            "Unable to initialize any embedding model candidate. "
            f"Last error: {last_error}"
        ) from last_error

    def _ensure_embedder(self) -> SentenceTransformer:
        if self.embedder is None:
            self.embedder = self._load_embedder(self.embed_model_name)
        return self.embedder

    @property
    def records_path(self) -> Path:
        return self.index_dir / "chunks.json"

    @property
    def faiss_path(self) -> Path:
        return self.index_dir / "memory.faiss"

    def _can_build_semantic(self) -> bool:
        return faiss is not None and SentenceTransformer is not None

    def build(
        self,
        memory_root: Path,
        chunk_size: int,
        overlap: int,
        include_globs: list[str] | None = None,
        exclude_globs: list[str] | None = None,
    ) -> int:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        include_globs = include_globs or ["**/*.md"]
        exclude_globs = exclude_globs or []

        records: list[ChunkRecord] = []
        idx = 0
        for src_file in iter_search_files(memory_root, include_globs, exclude_globs):
            content = src_file.read_text(encoding="utf-8", errors="ignore")
            for chunk in chunk_text(content, chunk_size, overlap):
                start, end = locate_line_span(content, chunk)
                records.append(
                    ChunkRecord(
                        chunk_id=idx,
                        file=str(src_file),
                        start_line=start,
                        end_line=end,
                        text=chunk,
                    )
                )
                idx += 1

        if not records:
            self.records = []
            self.faiss_index = None
            self.bm25 = None
            return 0

        semantic_available = self._can_build_semantic()
        faiss_index = None
        if semantic_available:
            vectors = self._ensure_embedder().encode(
                [r.text for r in records],
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=True,
            ).astype(np.float32)

            faiss_index = faiss.IndexFlatIP(vectors.shape[1])
            faiss_index.add(vectors)
            faiss.write_index(faiss_index, str(self.faiss_path))
            vector_dim = int(vectors.shape[1])
        else:
            if self.faiss_path.exists():
                self.faiss_path.unlink()
            vector_dim = None

        self.metadata_path.write_text(
            json.dumps(
                {
                    "embedding_model": self.embed_model_name,
                    "vector_dim": vector_dim,
                    "chunk_count": len(records),
                    "include_globs": include_globs,
                    "exclude_globs": exclude_globs,
                    "semantic_available": semantic_available,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        with self.records_path.open("w", encoding="utf-8") as f:
            json.dump([r.__dict__ for r in records], f, ensure_ascii=False, indent=2)

        self.records = records
        self.faiss_index = faiss_index
        self.bm25 = BM25Okapi([r.text.lower().split() for r in records])
        return len(records)

    def load(self, include_globs: list[str] | None = None, exclude_globs: list[str] | None = None) -> bool:
        if not self.records_path.exists() or not self.metadata_path.exists():
            return False

        metadata = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        index_model = metadata.get("embedding_model")
        if index_model and index_model != self.embed_model_name:
            return False

        if include_globs is not None:
            metadata_include = metadata.get("include_globs")
            if metadata_include is not None and list(metadata_include) != list(include_globs):
                return False

        if exclude_globs is not None:
            metadata_exclude = metadata.get("exclude_globs")
            if metadata_exclude is not None and list(metadata_exclude) != list(exclude_globs):
                return False

        raw = json.loads(self.records_path.read_text(encoding="utf-8"))
        self.records = [ChunkRecord(**item) for item in raw]
        self.bm25 = BM25Okapi([r.text.lower().split() for r in self.records])
        if metadata.get("semantic_available") and faiss is not None and self.faiss_path.exists():
            self.faiss_index = faiss.read_index(str(self.faiss_path))
        else:
            self.faiss_index = None
        return True

    def semantic_search(self, query: str, top_k: int) -> list[tuple[ChunkRecord, float]]:
        if faiss is None or not self.faiss_index or not self.records:
            return []

        qv = self._ensure_embedder().encode([query], convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        scores, indices = self.faiss_index.search(qv, top_k)
        out: list[tuple[ChunkRecord, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            out.append((self.records[idx], float(score)))
        return out

    def bm25_search(self, query: str, top_k: int) -> list[tuple[ChunkRecord, float]]:
        if not self.bm25 or not self.records:
            return []

        q_tokens = query.lower().split()
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1][:top_k]
        return [(self.records[int(i)], float(scores[int(i)])) for i in ranked_indices if scores[int(i)] > 0]
