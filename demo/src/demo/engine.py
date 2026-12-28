"""Numpy-only G5 scoring for the feed demo; reproduces THG-Rec scores from exported arrays.

News states come from the clean 15/11 score snapshot and stay frozen. After a click in the demo only
the reader's own node is recomputed (History, text mean and R1 edges). For readers without new
clicks this equals the original model; with new clicks it is an approximation, because other
nodes do not receive the new edge. The model does not learn from clicks.
"""

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

HISTORY_SIZE = 50
CLICKED_BY = "news__clicked_by__user"


@dataclass(frozen=True)
class Reader:
    """``history``: current impression. ``profile``: History behind the user node. ``edges``: R1 news."""

    history: tuple[int, ...] = ()
    profile: tuple[int, ...] = ()
    edges: tuple[int, ...] = ()

    def click(self, news) -> "Reader":
        news = tuple(news)
        return Reader(self.history + news, self.profile + news,
                      tuple(dict.fromkeys(self.edges + news)))


def _softmax(x):
    x = np.exp(x - x.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


class GraphScorer:
    """One trained THG-Rec variant: fused news vectors plus the weights that build a user vector."""

    def __init__(self, arrays: dict[str, np.ndarray], *, heads: int, layers: int):
        self.a, self.heads, self.layers = arrays, heads, layers

    def _linear(self, name, x):
        y = x @ self.a[name + ".weight"].T
        bias = self.a.get(name + ".bias")
        return y if bias is None else y + bias

    def _local(self, history):
        width = self.a["news"].shape[1]
        if not history:
            return np.zeros(width, dtype=np.float32)
        values = self.a["news"][list(history[-HISTORY_SIZE:])]
        qkv = self._linear("user_encoder.qkv", values).reshape(len(values), 3, self.heads, -1)
        q, k, v = qkv.transpose(1, 2, 0, 3)
        attended = _softmax(q @ k.transpose(0, 2, 1) / np.sqrt(q.shape[-1])) @ v
        attended = attended.transpose(1, 0, 2).reshape(len(values), width)
        pooled = np.tanh(self._linear("user_encoder.pool.0", attended))
        weights = _softmax(self._linear("user_encoder.pool.2", pooled)[:, 0])
        return weights @ attended

    def _node(self, reader):
        recent = list(dict.fromkeys(reader.profile[-HISTORY_SIZE:]))
        text = self.a["text"]
        state = text[recent].mean(axis=0) if recent else np.zeros(text.shape[1], dtype=np.float32)
        edges = list(reader.edges)
        for i in range(self.layers):
            message = self._linear(f"layers.{i}.self_loop.user", state)
            relation = f"layers.{i}.relation.{CLICKED_BY}"
            if edges and relation + ".weight" in self.a:
                message = message + self._linear(relation, self.a[f"state{i}"][edges].mean(axis=0))
            state = state + np.maximum(message, 0)
            state = (state - state.mean()) / np.sqrt(state.var() + 1e-5)
            norm = f"layers.{i}.norm.user"
            state = state * self.a[norm + ".weight"] + self.a[norm + ".bias"]
        return state

    def score(self, reader: Reader, candidates) -> np.ndarray:
        local, graph = self._local(reader.history), self._node(reader)
        gate = _sigmoid(self._linear("user_gate", np.concatenate((local, graph))))
        return self.a["news"][list(candidates)] @ (local + gate * graph)


def rank(scores) -> list[int]:
    """Positions by descending score; ties keep candidate order, as in the project evaluator."""
    return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)


class Demo:
    """News, sample readers and G5, loaded from one exported bundle."""

    def __init__(self, bundle: str | Path):
        bundle = Path(bundle)
        self.meta = json.loads((bundle / "meta.json").read_text(encoding="utf-8"))
        self.news, self.pool = self.meta["news"], self.meta["pool"]
        with np.load(bundle / "G5.npz", allow_pickle=False) as arrays:
            self.model = GraphScorer(dict(arrays), heads=self.meta["heads"], layers=self.meta["layers"])
        # "me" is the empty account of the person giving the demo.
        self.readers = {"me": Reader()}
        for item in self.meta["readers"]:
            self.readers[item["key"]] = Reader(*(tuple(item[k]) for k in ("history", "profile", "edges")))

    def unique(self, items, *, skip=()) -> list[int]:
        """Keep the first news of each title: MIND republishes some articles under several IDs."""
        seen, kept = {self.news[i]["title"] for i in skip}, []
        for i in items:
            if self.news[i]["title"] not in seen:
                seen.add(self.news[i]["title"])
                kept.append(i)
        return kept

    def feed(self, reader: Reader, *, top=10) -> list[int]:
        """The unread candidate news of 15/11 that G5 scores highest."""
        scores = self.model.score(reader, self.pool)
        return self.unique((self.pool[p] for p in rank(scores)), skip=reader.history)[:top]

    def topic(self, category: str, *, top=40) -> list[int]:
        """Candidate news of one topic, most clicked in the previous 24 hours first (no model)."""
        items = [i for i in self.pool if self.news[i]["category"] == category]
        return self.unique(sorted(items, key=lambda i: -self.news[i]["clicks24h"]))[:top]
