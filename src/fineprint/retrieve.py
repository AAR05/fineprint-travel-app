"""Hybrid retrieval: dense (ChromaDB) + lexical (BM25), merged with Reciprocal Rank Fusion.

Scope: when packages are selected (or detected in the question), only their chunks plus the
operator-level policy chunks are searched, so one trip's facts cannot leak into another's answer.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from functools import lru_cache

from . import config
from .index import chroma_collection, embed_query, load_all, scoped_bm25
from .ingest import Chunk, load_registry


@dataclass
class Hit:
    chunk: Chunk
    rrf: float
    dense_rank: int | None
    bm25_rank: int | None
    similarity: float | None  # cosine similarity from the dense search, if found there
    rerank: float | None = None  # cross-encoder score, when reranking is on


@lru_cache(maxsize=2)
def reranker(name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name, max_length=config.RERANK_MAX_TOKENS)


def _per_package(question: str, package_ids: list[str], top_k: int, detected: list[str]) -> "Retrieval":
    """Comparison questions: search each trip separately, then interleave their best passages.

    One shared candidate pool tends to be dominated by whichever trip matches the wording best,
    so the other trip's key passage (e.g. its meal count) never reaches the final list.
    """
    subs = [retrieve(question, [pid], top_k) for pid in package_ids]
    per = max(config.PER_PACKAGE_MIN, top_k // len(package_ids))
    hits: list[Hit] = []
    seen: set[str] = set()
    for depth in range(top_k):  # round-robin: 1st of each trip, then 2nd of each trip, ...
        for sub in subs:
            if depth < min(per, len(sub.hits)) and sub.hits[depth].chunk.chunk_id not in seen:
                hits.append(sub.hits[depth])
                seen.add(sub.hits[depth].chunk.chunk_id)
    hits = hits[:top_k]
    return Retrieval(question, package_ids, hits, max(s.best_similarity for s in subs), detected)


@dataclass
class Retrieval:
    query: str
    package_ids: list[str]
    hits: list[Hit]
    best_similarity: float
    detected: list[str] = field(default_factory=list)


NAME_STOPWORDS = {"of", "the", "best", "and", "discovery", "experience", "highlights", "indias", "india",
                  # generic trip-name words: on their own they don't identify one trip
                  "adventure", "explorer", "family", "holiday", "teenagers", "premium", "real", "epic", "essential",
                  "ultimate", "complete", "short", "break", "independent", "trek", "trekking", "uncovered",
                  "traveller", "food", "rail", "railway", "walking", "hiking", "cycle", "city", "village", "route",
                  "coast", "garden", "valley", "islands", "mountains", "safari", "game", "parks", "carnival"}


@lru_cache(maxsize=1)
def _distinctive_words() -> dict[str, list[str]]:
    """Words that appear in exactly one trip name (so they identify that trip), per package."""
    names = {pid: set(re.findall(r"[a-z]+", r["package_name"].lower().replace("'", "")))
             for pid, r in load_registry().items()}
    df: dict[str, int] = {}
    for ws in names.values():
        for w in ws:
            df[w] = df.get(w, 0) + 1
    return {pid: [w for w in ws if df[w] == 1 and w not in NAME_STOPWORDS and len(w) > 2] for pid, ws in names.items()}


def detect_packages(question: str) -> list[str]:
    """Find packages named in the question by trip code, full name or a name word unique to one trip."""
    q = question.lower()
    found = []
    distinctive = _distinctive_words()
    for pid, row in load_registry().items():
        name = row["package_name"].lower().replace("'", "")
        if row["package_code"].lower() in re.findall(r"[a-z0-9]+", q) or name in q.replace("'", "") \
                or any(re.search(rf"\b{re.escape(w)}\b", q) for w in distinctive[pid]):
            found.append(pid)
    if not found and re.search(r"\bindia\b", q):
        found = [pid for pid, r in load_registry().items() if "india" in r["package_name"].lower()]
    return found


def retrieve(question: str, package_ids: list[str] | None = None, top_k: int = config.FINAL_TOP_K) -> Retrieval:
    chunks_by_id, bm25 = load_all()
    detected: list[str] = []
    if not package_ids:
        detected = detect_packages(question)
        package_ids = detected
    if config.PER_PACKAGE_MIN > 0 and package_ids and len(package_ids) >= 2:
        return _per_package(question, sorted(package_ids), top_k, detected)
    allowed = set(package_ids) | {"POLICY"} if package_ids else None

    col = chroma_collection()
    where = {"package_id": {"$in": sorted(allowed)}} if allowed else None
    k_dense = config.RERANK_CANDIDATES if config.RERANK_MODEL else config.DENSE_TOP_K
    k_lex = config.RERANK_CANDIDATES if config.RERANK_MODEL else config.BM25_TOP_K
    res = col.query(query_embeddings=[embed_query(question)], n_results=k_dense, where=where)
    dense = list(zip(res["ids"][0], [1.0 - d for d in res["distances"][0]]))
    lexical = (scoped_bm25(frozenset(allowed)) if allowed else bm25).search(question, None, k_lex)

    scores: dict[str, float] = {}
    for rank, (cid, _) in enumerate(dense, start=1):
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (config.RRF_K + rank)
    for rank, (cid, _) in enumerate(lexical, start=1):
        scores[cid] = scores.get(cid, 0.0) + config.BM25_WEIGHT / (config.RRF_K + rank)
    dense_rank = {cid: r for r, (cid, _) in enumerate(dense, start=1)}
    dense_sim = dict(dense)
    bm25_rank = {cid: r for r, (cid, _) in enumerate(lexical, start=1)}

    ordered = sorted(scores, key=scores.get, reverse=True)
    rer: dict[str, float] = {}
    if config.RERANK_MODEL and ordered:
        pool = ordered[:config.RERANK_POOL]
        ce_scores = reranker(config.RERANK_MODEL).predict([(question, chunks_by_id[c].text) for c in pool])
        rer = {c: float(s) for c, s in zip(pool, ce_scores)}
        ordered = sorted(pool, key=rer.get, reverse=True)
    final = ordered[:top_k]
    hits = [Hit(chunks_by_id[c], scores[c], dense_rank.get(c), bm25_rank.get(c), dense_sim.get(c), rer.get(c))
            for c in final]
    best = max((s for _, s in dense), default=0.0)
    return Retrieval(question, sorted(package_ids or []), hits, best, detected)
