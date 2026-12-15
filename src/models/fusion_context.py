"""C01 MVP context derived from an already validated clean P-T graph snapshot."""

import hashlib

import numpy as np
import torch
from torch import nn

from src.models.checkpoints import graph_fingerprint, json_fingerprint

SCHEMA = "c01-mvp-v1"
NEWS_FEATURES = ("log1p_unique_r1_users", "log1p_unique_entities", "known_transe_ratio")
USER_FEATURES = ("log1p_effective_history_length",)
CONTEXT_MODES = ("none", "mvp", "news", "user", "constant")


def _unique_edges(values, sources, destinations):
    values = np.asarray(values)
    if values.ndim != 2 or values.shape[0] != 2 or not np.issubdtype(values.dtype, np.integer):
        raise ValueError("context edges must be an integer [2,E] array")
    if values.size and (values.min() < 0 or values[0].max() >= sources or values[1].max() >= destinations):
        raise ValueError("context edge index is out of range")
    return np.unique(values, axis=1)


def raw_news_context(snapshots, phase, entity_known):
    """Count distinct pairs/IDs, not interaction events or repeated JSON mentions."""
    if phase not in ("train", "score"):
        raise ValueError("unknown context phase")
    counts = {kind: len(ids) for kind, ids in snapshots.nodes.items()}
    known = np.asarray(entity_known, dtype=bool)
    if known.shape != (counts["entity"],):
        raise ValueError("entity_known is not aligned with entity nodes")
    edges = getattr(snapshots, phase)
    users, news = _unique_edges(edges[("user", "clicked", "news")], counts["user"], counts["news"])
    entities, mentioned_news = _unique_edges(
        edges[("entity", "mentioned_in", "news")], counts["entity"], counts["news"])
    degree = np.bincount(news, minlength=counts["news"])
    mentions = np.bincount(mentioned_news, minlength=counts["news"])
    covered = np.bincount(mentioned_news, weights=known[entities], minlength=counts["news"])
    ratio = np.divide(covered, mentions, out=np.zeros(counts["news"], dtype=np.float64), where=mentions > 0)
    result = np.column_stack((np.log1p(degree), np.log1p(mentions), ratio)).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("nonfinite context feature")
    return result


def _fit_scale(values):
    if len(values) == 0 or not np.isfinite(values).all():
        raise ValueError("context scaler needs finite nonempty source rows")
    values = np.asarray(values, dtype=np.float64)
    mean, std = values.mean(axis=0), values.std(axis=0, ddof=0)
    constant = std == 0
    return mean.astype(np.float32), np.where(constant, 1.0, std).astype(np.float32), constant.tolist()


class FusionContext(nn.Module):
    """Nontrainable buffers; included in model.state_dict and moved with the model."""

    def __init__(self, snapshots, source_rows, entity_known, *, history_size=50):
        super().__init__()
        if history_size != 50:
            raise ValueError("C01 MVP requires History cap50")
        if snapshots.cutoff is None or not source_rows or any(r.timestamp >= snapshots.cutoff for r in source_rows):
            raise ValueError("C01 context requires a clean source strictly before cutoff")
        news_index = snapshots.indices["news"]
        source_ids = {n for r in source_rows for ids in (r.history_ids, r.candidate_ids) for n in ids}
        if not source_ids or not source_ids.issubset(news_index):
            raise ValueError("context source news are missing from the graph")
        source_indices = np.array(sorted(news_index[n] for n in source_ids), dtype=np.int64)
        raw = {phase: raw_news_context(snapshots, phase, entity_known) for phase in ("train", "score")}
        mean, scale, constant = _fit_scale(raw["train"][source_indices, :2])
        self.register_buffer("news_mean", torch.from_numpy(mean))
        self.register_buffer("news_scale", torch.from_numpy(scale))
        # Source-impression History only, unweighted by clicks/labels; empty contexts stay zero.
        lengths = np.array([min(len(r.history_ids), 50) for r in source_rows if r.history_ids], dtype=np.float64)
        if len(lengths):
            user_mean, user_scale, user_constant = _fit_scale(np.log1p(lengths)[:, None])
        else:
            user_mean, user_scale, user_constant = np.zeros(1, np.float32), np.ones(1, np.float32), [True]
        self.register_buffer("user_mean", torch.from_numpy(user_mean))
        self.register_buffer("user_scale", torch.from_numpy(user_scale))
        for phase, array in raw.items():
            normalized = array.copy()
            normalized[:, :2] = (normalized[:, :2] - mean) / scale
            padded = np.concatenate((np.zeros((1, 3), dtype=np.float32), normalized), axis=0)
            self.register_buffer("news_" + phase, torch.from_numpy(padded))
        self.metadata = {
            "schema": SCHEMA, "news_features": list(NEWS_FEATURES), "user_features": list(USER_FEATURES),
            "history_cap": 50, "scaler_ddof": 0, "scaler_source": "source_impressions_without_label_weighting",
            "source_news_hash": json_fingerprint(sorted(source_ids)),
            "source_keys_hash": json_fingerprint([list(r.key) for r in source_rows]),
            "cutoff": snapshots.cutoff.isoformat(), "constant_news_logs": constant,
            "graph_hash": graph_fingerprint(snapshots),
            "constant_user_logs": user_constant,
        }

    def news(self, phase, *, constant=False):
        if phase not in ("train", "score"):
            raise ValueError("unknown context phase")
        values = getattr(self, "news_" + phase)
        if constant:
            values = torch.cat((torch.zeros_like(values[:1]), torch.ones_like(values[1:])))
        return values.detach()

    def user(self, valid, *, constant=False):
        if valid.ndim != 2 or valid.dtype != torch.bool or valid.shape[1] > 50:
            raise ValueError("C01 expects boolean valid History mask with width at most50")
        length = valid.sum(dim=1, keepdim=True).to(dtype=self.user_mean.dtype)
        value = (torch.log1p(length) - self.user_mean) / self.user_scale
        if constant:
            value = torch.ones_like(value)
        return torch.where(length > 0, value, torch.zeros_like(value)).detach()

    def fingerprints(self):
        buffers = {}
        for name, value in self.named_buffers():
            array = np.ascontiguousarray(value.detach().cpu().numpy(), dtype="<f4")
            buffers[name] = {"shape": list(array.shape), "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
        scalers = {key: value for key, value in buffers.items() if key.endswith(("mean", "scale"))}
        return {"schema": SCHEMA, "context_hash": json_fingerprint({"buffers": buffers, "metadata": self.metadata}),
                "scaler_hash": json_fingerprint({"buffers": scalers, "metadata": self.metadata}),
                "buffers": buffers, "metadata": self.metadata}
