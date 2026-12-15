"""Frozen L01 cache contract, separate from the historical MiniLM policy."""
import json
from pathlib import Path

import numpy as np
import torch

from src.baselines.b4_semantic_plm import EmbeddingStore, content_sha256, file_sha256

LLM_POLICY = {
    "model_id": "Qwen/Qwen3-Embedding-0.6B",
    "model_revision": "e692b5a16e45607c7e85d81c53e944ac90e6260a",
    "text": "title_dot_abstract_strip_outer", "max_seq_length": 256,
    "pooling": "last_token_with_appended_endoftext", "dimension": 384,
    "truncate_dimensions": "first_384_then_normalize", "normalize_news": True,
    "frozen": True, "instruction": None, "seed": 0,
}


def last_token_pool(hidden, mask):
    """Support both padding sides; reject empty sequences."""
    if mask.ndim != 2 or hidden.shape[:2] != mask.shape or not mask.bool().any(dim=1).all():
        raise ValueError("invalid token mask")
    positions = torch.arange(mask.shape[1], device=mask.device).expand_as(mask)
    positions = positions.masked_fill(~mask.bool(), -1).max(dim=1).values
    return hidden[torch.arange(len(hidden), device=hidden.device), positions]


def load_llm_cache(directory, news, *, data_kind):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text("utf-8"))
    if manifest.get("format_version") != 1 or manifest.get("status") != "completed":
        raise ValueError("LLM cache incomplete or partial")
    if manifest.get("embedding_policy") != LLM_POLICY:
        raise ValueError("LLM cache policy mismatch")
    if manifest.get("data_kind") != data_kind or manifest.get("content_sha256") != content_sha256(news):
        raise ValueError("LLM cache content/dataset mismatch")
    backend = manifest.get("backend")
    if backend != "transformers_qwen3" and not (data_kind == "synthetic" and backend == "synthetic_fixture"):
        raise ValueError("fixture/unknown LLM cache cannot serve real-data training")
    for name in ("news_ids.json", "embeddings.npy"):
        if manifest.get("files", {}).get(name) != file_sha256(directory / name):
            raise ValueError("LLM cache checksum mismatch: " + name)
    ids = json.loads((directory / "news_ids.json").read_text("utf-8"))
    store = EmbeddingStore(ids, np.load(directory / "embeddings.npy", allow_pickle=False))
    store.validate_coverage(news)
    if manifest.get("news_count") != len(news) or manifest.get("encoded_news") != len(ids):
        raise ValueError("LLM cache count mismatch")
    return store, manifest
