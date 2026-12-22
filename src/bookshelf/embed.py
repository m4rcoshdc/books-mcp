"""Embeddings with Google's gemini-embedding-001 (multilingual, 768 dims, L2-normalized).

Uses the paid Gemini API (private, no training) so local CLI and Cloud Run produce
bit-for-bit identical vectors with no PyTorch or GPU cold start.

Vectors are cached by a hash of (model, dims, task_type, text) in
data/cache/embeddings.sqlite, so rebuilding the index only embeds changed chunks.
"""

import hashlib
import re
import sqlite3
import time
from collections.abc import Callable

import numpy as np

from .config import CACHE_DIR, get_secret

MODEL = "gemini-embedding-001"
REVISION = "768d"
DIMS = 768
MAX_TOKENS = 2048  # gemini-embedding-001 supports up to 2,048 tokens; chunks are ~400-633 words
CACHE_FILE = CACHE_DIR / "embeddings.sqlite"

# Paid Tier 1 pacing: ~0.8 s per 50-chunk batch stays smoothly under the TPM cap.
_BATCH_INTERVAL_S = 0.8

_client = None


def ready() -> bool:
    """True when GEMINI_API_KEY is available (no local model load needed)."""
    return bool(get_secret("GEMINI_API_KEY"))


def device() -> str:
    return "gemini-api"


def precision() -> str:
    return f"{DIMS}d"


def _get_client():
    global _client
    if _client is None:
        from google import genai

        key = get_secret("GEMINI_API_KEY")
        if not key:
            raise RuntimeError("No GEMINI_API_KEY: set it in the environment or in .env in the project root")
        _client = genai.Client(api_key=key)
    return _client


def load_model():
    """Backwards-compatible warm-up hook (used by `books serve`)."""
    return _get_client()


def _l2_normalize(arr: np.ndarray) -> np.ndarray:
    """gemini-embedding-001 returns non-unit vectors at truncated Matryoshka dims (768d); normalize."""
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return (arr / np.maximum(norms, 1e-12)).astype(np.float32)


def _embed_batch(texts: list[str], task_type: str) -> np.ndarray:
    from google.genai import types

    api = _get_client()
    # Wrap each string in its own Content so multimodal Gemini embedding models never merge parts.
    contents = [types.Content(parts=[types.Part.from_text(text=t)]) for t in texts]
    cfg = types.EmbedContentConfig(task_type=task_type, output_dimensionality=DIMS)
    for attempt in range(12):
        try:
            resp = api.models.embed_content(model=MODEL, contents=contents, config=cfg)
            if len(resp.embeddings) != len(texts):
                raise RuntimeError(f"Expected {len(texts)} embeddings, got {len(resp.embeddings)}")
            arr = np.array([e.values for e in resp.embeddings], dtype=np.float32)
            return _l2_normalize(arr)
        except Exception as exc:
            if attempt == 11:
                raise
            msg = str(exc)
            m = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.I)
            wait = min(65.0, float(m.group(1)) + 2.0) if m else min(60.0, 2.0 * (attempt + 1))
            time.sleep(wait)
    raise RuntimeError("unreachable")


def encode(texts: list[str], batch_size: int = 50, task_type: str = "RETRIEVAL_QUERY") -> np.ndarray:
    """Encode texts into L2-normalized float32 vectors of shape (len(texts), DIMS)."""
    if not texts:
        return np.zeros((0, DIMS), dtype=np.float32)
    parts = []
    for i in range(0, len(texts), batch_size):
        tb = time.time()
        parts.append(_embed_batch(texts[i : i + batch_size], task_type=task_type))
        if i + batch_size < len(texts):
            dt = time.time() - tb
            if dt < _BATCH_INTERVAL_S:
                time.sleep(_BATCH_INTERVAL_S - dt)
    return np.vstack(parts)


def text_hash(text: str) -> str:
    key = f"{MODEL}|{DIMS}|RETRIEVAL_DOCUMENT|{text}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def _cache() -> sqlite3.Connection:
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(CACHE_FILE)
    db.execute("CREATE TABLE IF NOT EXISTS vectors (hash TEXT PRIMARY KEY, vec BLOB NOT NULL)")
    return db


def cached_vectors(hashes: list[str]) -> dict[str, bytes]:
    db = _cache()
    out = {}
    for i in range(0, len(hashes), 500):
        part = hashes[i : i + 500]
        q = f"SELECT hash, vec FROM vectors WHERE hash IN ({','.join('?' * len(part))})"
        out.update(dict(db.execute(q, part).fetchall()))
    db.close()
    return out


def embed_missing(items: list[tuple[str, str]], progress: Callable[[int, int, float], None] | None = None,
                  batch: int = 50) -> int:
    """items: (hash, text). Embeds those not in the cache, saving every batch so an
    interrupted run resumes where it stopped. Returns how many were embedded."""
    have = cached_vectors([h for h, _ in items])
    todo = [(h, t) for h, t in items if h not in have]
    if not todo:
        return 0
    db = _cache()
    start = time.time()
    for i in range(0, len(todo), batch):
        tb = time.time()
        part = todo[i : i + batch]
        vecs = _embed_batch([t for _, t in part], task_type="RETRIEVAL_DOCUMENT")
        db.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?)",
                       [(h, v.tobytes()) for (h, _), v in zip(part, vecs)])
        db.commit()
        if progress:
            progress(i + len(part), len(todo), time.time() - start)
        if i + batch < len(todo):
            dt = time.time() - tb
            if dt < _BATCH_INTERVAL_S:
                time.sleep(_BATCH_INTERVAL_S - dt)
    db.close()
    return len(todo)
