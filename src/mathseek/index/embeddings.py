"""Pluggable dense embedding providers and vector similarity helpers.

Supports:
- `OpenAICompatibleEmbedder`: works with OpenAI, SiliconFlow, Ollama, vLLM, etc.
  via Python's standard library `urllib.request` (no extra SDK needed).
- `SentenceTransformersEmbedder`: optional local transformer models (e.g. `BAAI/bge-m3`,
  `tbs17/MathBERT`) via lazy import.
- `HashingEmbedder`: deterministic, zero-dependency local embedder for testing
  and offline experimentation.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import urllib.error
import urllib.request
from typing import Protocol, Sequence, runtime_checkable

from mathseek.config import Settings
from mathseek.index.tokenizer import tokenize_terms

try:
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover
    _np = None


@runtime_checkable
class Embedder(Protocol):
    model_name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        ...


def pack_vector(vec: Sequence[float]) -> bytes:
    """Pack a float vector as little-endian float32 bytes, L2-normalized."""
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    normalized = [float(v) / norm for v in vec]
    return struct.pack(f"<{len(normalized)}f", *normalized)


def unpack_vector(blob: bytes) -> list[float]:
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def cosine_similarity_packed(query_vec: Sequence[float], candidate_blob: bytes) -> float:
    """Compute cosine similarity between a normalized query vector and packed float32 blob."""
    if _np is not None:
        q = _np.asarray(query_vec, dtype=_np.float32)
        c = _np.frombuffer(candidate_blob, dtype=_np.float32)
        if q.shape != c.shape or q.size == 0:
            return 0.0
        return float(_np.dot(q, c))
    cand = unpack_vector(candidate_blob)
    if len(cand) != len(query_vec) or not cand:
        return 0.0
    return sum(a * b for a, b in zip(query_vec, cand))


def normalize_vector(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [float(v) / norm for v in vec]


class OpenAICompatibleEmbedder:
    """Calls any `/embeddings` endpoint following the OpenAI REST schema."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str = "text-embedding-3-small",
        timeout: float = 30.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model_name = model_name
        self.timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        url = f"{self.base_url}/embeddings"
        payload = json.dumps({
            "model": self.model_name,
            "input": list(texts),
        }).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "mathseek/0.1.0",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=payload, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise RuntimeError(f"Embedding API HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"Embedding API connection error: {exc.reason}") from exc

        items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
        return [normalize_vector(item["embedding"]) for item in items]


class SentenceTransformersEmbedder:
    """Optional local embedding model wrapper using `sentence-transformers`."""

    def __init__(self, model_name: str = "BAAI/bge-m3") -> None:
        self.model_name = model_name
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers is not installed. Run: pip install -e '.[dense]'"
                ) from exc
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._load()
        vecs = model.encode(list(texts), normalize_embeddings=True)
        return [list(map(float, v)) for v in vecs]


class HashingEmbedder:
    """Deterministic feature-hashing embedder (zero external deps, useful for tests/dev)."""

    def __init__(self, dim: int = 256, model_name: str = "hashing-256") -> None:
        self.dim = dim
        self.model_name = model_name

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        results: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dim
            terms = tokenize_terms(text, drop_stopwords=True)
            for term in terms:
                digest = hashlib.blake2b(term.encode("utf-8"), digest_size=8).digest()
                h = int.from_bytes(digest, "little")
                idx = h % self.dim
                sign = 1.0 if (h >> 63) == 0 else -1.0
                vec[idx] += sign
            results.append(normalize_vector(vec))
        return results


def create_embedder(settings: Settings, provider_override: str | None = None) -> Embedder | None:
    provider = (provider_override or settings.embed_provider or "none").strip().lower()
    if provider in ("", "none", "off", "disabled"):
        return None
    if provider in ("openai", "openai-compatible", "ollama", "vllm"):
        return OpenAICompatibleEmbedder(
            base_url=settings.embed_base_url,
            api_key=settings.embed_api_key,
            model_name=settings.embed_model,
        )
    if provider in ("sentence-transformers", "st", "local"):
        return SentenceTransformersEmbedder(model_name=settings.st_model)
    if provider in ("hashing", "hash"):
        return HashingEmbedder()
    raise ValueError(f"Unknown embedder provider: {provider!r}")
