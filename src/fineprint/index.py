"""Embeddings + persistent ChromaDB collection + BM25 index over the same chunk IDs."""

from __future__ import annotations

import re
from functools import lru_cache

from . import config
from .ingest import Chunk, load_chunks

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


@lru_cache(maxsize=1)
def embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.EMBED_MODEL, device="cpu")


def embed_passages(texts: list[str]) -> list[list[float]]:
    return embedder().encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False).tolist()


def embed_query(text: str) -> list[float]:
    return embedder().encode(config.QUERY_PREFIX + text, normalize_embeddings=True).tolist()


def chroma_collection(reset: bool = False):
    import chromadb
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    if reset:
        try:
            client.delete_collection(config.COLLECTION)
        except Exception:
            pass
    # cosine space: distance = 1 - cosine similarity (embeddings are normalised)
    return client.get_or_create_collection(config.COLLECTION, metadata={"hnsw:space": "cosine"})


def build_vector_index(chunks: list[Chunk], corpus_version: str) -> int:
    col = chroma_collection(reset=True)
    for start in range(0, len(chunks), 64):
        batch = chunks[start:start + 64]
        col.upsert(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            embeddings=embed_passages([c.text for c in batch]),
            metadatas=[{
                "source_id": c.source_id,
                "package_id": c.package_id or "POLICY",
                "source_type": c.source_type,
                "section": c.section,
                "corpus_version": corpus_version,
            } for c in batch],
        )
    return col.count()


class BM25Index:
    """Lexical index rebuilt from chunks.jsonl at load time (a few hundred chunks: milliseconds)."""

    def __init__(self, chunks: list[Chunk]):
        from rank_bm25 import BM25Okapi
        self.chunks = chunks
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, allowed: set[str] | None, k: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked:
            c = self.chunks[i]
            if scores[i] <= 0:
                break
            if allowed is None or (c.package_id or "POLICY") in allowed:
                out.append((c.chunk_id, float(scores[i])))
            if len(out) == k:
                break
        return out


@lru_cache(maxsize=64)
def scoped_bm25(package_ids: frozenset[str]) -> BM25Index:
    """BM25 over only the trips in scope (plus policies). Word statistics then come from the passages actually
    searched, so adding unrelated trips to the corpus cannot change how a question about one trip is ranked."""
    chunks, _ = load_all()
    return BM25Index([c for c in chunks.values() if (c.package_id or "POLICY") in package_ids])


@lru_cache(maxsize=1)
def load_all() -> tuple[dict[str, Chunk], BM25Index]:
    chunks = load_chunks()
    return {c.chunk_id: c for c in chunks}, BM25Index(chunks)
