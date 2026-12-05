"""All tunable settings in one place. Values can be overridden with environment variables / .env."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")
# Non-secret overrides shipped only with the cloud copy (deploy/streamlit_cloud/cloud.env): reranker off to fit
# free hosting memory, per-visit question cap. Never present locally, so local runs use the evaluated settings.
load_dotenv(ROOT / "cloud.env")
CLOUD_LITE = (ROOT / "cloud.env").exists()

DATA = ROOT / "data"
MANIFEST = DATA / "manifests" / "data_manifest.csv"
REGISTRY = DATA / "manifests" / "package_registry.csv"
CHUNKS = DATA / "processed" / "chunks.jsonl"
CHROMA_DIR = DATA / "chroma"
COLLECTION = "fineprint_chunks"
LOG_DIR = ROOT / "logs"

# Chunking. bge-small reads at most 512 tokens; ~300 English words is roughly 400 tokens,
# which leaves room for the heading prefix added to every chunk.
CHUNK_MAX_WORDS = int(os.getenv("CHUNK_MAX_WORDS", "300"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "50"))
CHUNK_MIN_WORDS = int(os.getenv("CHUNK_MIN_WORDS", "5"))  # smaller sections merge forward; 25 diluted meal summaries (dev ablation)

# Embeddings (local, no API cost)
EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "  # bge retrieval instruction

# Retrieval
DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "10"))
BM25_TOP_K = int(os.getenv("BM25_TOP_K", "10"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "6"))
RRF_K = int(os.getenv("RRF_K", "60"))
BM25_WEIGHT = float(os.getenv("BM25_WEIGHT", "1.0"))  # lexical vote weight in RRF (dense = 1.0)
# Cross-encoder reranking of the fused candidate pool ("" = off; dev ablation: hit@6 15->16/16, MRR .635->.781).
RERANK_MODEL = os.getenv("RERANK_MODEL", "BAAI/bge-reranker-base")
RERANK_CANDIDATES = int(os.getenv("RERANK_CANDIDATES", "20"))
RERANK_POOL = int(os.getenv("RERANK_POOL", "15"))
RERANK_MAX_TOKENS = int(os.getenv("RERANK_MAX_TOKENS", "256"))  # CPU cost grows with this
# When a question names 2+ trips, each gets at least this many of the final passages (0 = off).
PER_PACKAGE_MIN = int(os.getenv("PER_PACKAGE_MIN", "2"))
# Below this best cosine similarity the question is treated as unsupported and declined without an LLM call.
MIN_RELEVANCE = float(os.getenv("MIN_RELEVANCE", "0.55"))

# Generation
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v4")
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "1024"))
LLM_RETRIES = 2

# Public hosting: questions one browser session may ask (0 = unlimited; the cloud image sets it to protect the
# shared free-tier Gemini quota).
SESSION_QUESTION_LIMIT = int(os.getenv("SESSION_QUESTION_LIMIT", "0"))
# Live scraping: pages one browser session may add from links (keeps the public app light and polite).
LIVE_PAGE_LIMIT = int(os.getenv("LIVE_PAGE_LIMIT", "5"))
