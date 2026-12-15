"""THG-Rec basic version: content encoder, relational GNN and fusion gates (proposal 6.1).

Differences from proposal 6.1-6.2 (docs/thg-rec.md):

* the GNN runs on the whole snapshot each step instead of sampled neighbourhoods;
* the GloVe text encoder is only available without a graph (G0);
* TransE entity features exist only when the graph has entity nodes (G3, G5).

Model news index ``i + 1`` is graph news node ``i``; index 0 pads histories.
"""

from collections.abc import Sequence
import math
import warnings

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from src.baselines.b6_nrms_glove import AttentionEncoder
from src.graphs.mind_graph import (
    ENTITY_DIMENSION, GraphSnapshots, active_node_types, select_edges,
)
from src.evaluation.metrics import auc_score, ndcg_score
from src.models.checkpoints import graph_fingerprint
from src.models.fusion_context import CONTEXT_MODES, FusionContext

# CSR matmul is the only sparse feature used; its "beta" notice adds nothing per run.
warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta state")


def edge_key(edge_type) -> str:
    return "__".join(edge_type)


def mean_adjacency(edges: np.ndarray, source_count: int, destination_count: int) -> torch.Tensor:
    """Sparse (destinations, sources): row v averages the sources of edges into v."""
    source = torch.from_numpy(np.ascontiguousarray(edges[0]))
    destination = torch.from_numpy(np.ascontiguousarray(edges[1]))
    degree = torch.bincount(destination, minlength=destination_count).float()
    values = degree[destination].reciprocal() if len(destination) else torch.zeros(0)
    return torch.sparse_coo_tensor(torch.stack((destination, source)), values,
                                   (destination_count, source_count), check_invariants=True).coalesce()


class _ConstantSpMM(torch.autograd.Function):
    """matrix @ dense with a precomputed transpose for the gradient (matrix is constant)."""

    @staticmethod
    def forward(ctx, dense, matrix, transpose):
        ctx.transpose = transpose
        return matrix @ dense

    @staticmethod
    def backward(ctx, grad):
        return ctx.transpose @ grad, None, None


class SparseOperator:
    """Constant sparse matrix stored as CSR, plus its CSR transpose for backward."""

    def __init__(self, matrix: torch.Tensor):
        matrix = matrix.coalesce()
        self.shape = tuple(matrix.shape)
        self.nnz = int(matrix._nnz())
        self.matrix = matrix.to_sparse_csr()
        self.transpose = matrix.t().coalesce().to_sparse_csr()

    def __call__(self, dense: torch.Tensor) -> torch.Tensor:
        if dense.shape[0] != self.shape[1]:
            raise ValueError(f"sparse operator {self.shape} cannot multiply {tuple(dense.shape)}")
        return _ConstantSpMM.apply(dense, self.matrix, self.transpose)

    def to(self, device) -> "SparseOperator":
        self.matrix, self.transpose = self.matrix.to(device), self.transpose.to(device)
        return self

    def to_dense(self) -> torch.Tensor:
        return self.matrix.to_dense()


def history_mean(user_history: Sequence[Sequence[int]], news_count: int, history_size: int) -> torch.Tensor:
    """Sparse (users, news): mean over each user's last ``history_size`` History items."""
    users, news, values = [], [], []
    for user, history in enumerate(user_history):
        recent = list(dict.fromkeys(history[-history_size:]))
        if not recent:
            continue  # Empty History: zero feature.
        users.extend([user] * len(recent))
        news.extend(recent)
        values.extend([1.0 / len(recent)] * len(recent))
    indices = torch.tensor([users, news], dtype=torch.long).reshape(2, -1)
    return torch.sparse_coo_tensor(indices, torch.tensor(values, dtype=torch.float32),
                                   (len(user_history), news_count), check_invariants=True).coalesce()


class GraphTensors:
    """Sparse operators of one graph configuration, for the train and score snapshots."""

    def __init__(self, snapshots: GraphSnapshots, graph: str, *, history_size: int,
                 entity_vectors: dict[str, np.ndarray] | None = None):
        self.graph = graph
        self.context = None
        self.snapshot_fingerprint = graph_fingerprint(snapshots)
        self.node_types = active_node_types(graph)
        self.counts = {t: len(snapshots.nodes[t]) for t in self.node_types}
        train, score = select_edges(snapshots.train, graph), select_edges(snapshots.score, graph)
        if not train:
            raise ValueError("G0 has no graph; build the model without GraphTensors")
        self.edge_types = tuple(train)
        self.adjacency = {phase: self._operators(edges) for phase, edges in (("train", train), ("score", score))}
        self.user_history = None
        if "user" in self.node_types:
            self.user_history = SparseOperator(
                history_mean(snapshots.user_history, self.counts["news"], history_size))
        self.news_entities = self.entity_vectors = self.entity_known = None
        if "entity" in self.node_types:
            if entity_vectors is None:
                raise ValueError(f"{graph} has entity nodes and needs TransE entity vectors")
            entity_ids = snapshots.nodes["entity"]
            matrix = np.zeros((len(entity_ids), ENTITY_DIMENSION), dtype=np.float32)
            known = np.zeros(len(entity_ids), dtype=bool)
            for i, entity in enumerate(entity_ids):
                if entity in entity_vectors:
                    matrix[i] = entity_vectors[entity]
                    known[i] = True
            self.entity_vectors = torch.from_numpy(matrix)
            self.entity_known = torch.from_numpy(known)
            mentions = snapshots.train[("entity", "mentioned_in", "news")]
            self.news_entities = SparseOperator(
                mean_adjacency(mentions, self.counts["entity"], self.counts["news"]))

    def _operators(self, edges):
        return {
            edge_key(edge): SparseOperator(mean_adjacency(edges[edge], self.counts[edge[0]], self.counts[edge[2]]))
            for edge in self.edge_types
        }

    def replace_scoring_edges(self, snapshots, device):
        """Replace the score operators while preserving the learned model and train operators."""
        if self.context is not None:
            raise ValueError("C01 forbids implicit scoring-edge replacement; rebuild a validated clean context")
        edges = select_edges(snapshots.score, self.graph)
        self.adjacency["score"] = {key: operator.to(device) for key, operator in self._operators(edges).items()}
        self.snapshot_fingerprint = graph_fingerprint(snapshots)

    def to(self, device) -> "GraphTensors":
        self.adjacency = {phase: {k: a.to(device) for k, a in ops.items()}
                          for phase, ops in self.adjacency.items()}
        for name in ("user_history", "news_entities", "entity_vectors", "entity_known"):
            value = getattr(self, name)
            if value is not None:
                setattr(self, name, value.to(device))
        if self.context is not None:
            self.context.to(device)
        return self

    def summary(self) -> dict:
        return {"graph": self.graph, "node_types": list(self.node_types), "nodes": self.counts,
                "edges": {phase: {k: a.nnz for k, a in ops.items()}
                          for phase, ops in self.adjacency.items()},
                "entities_with_transe": None if self.entity_known is None
                else int(self.entity_known.sum())}


class RelationalLayer(nn.Module):
    """h' = LayerNorm(h + ReLU(W0 h + sum_r mean_{w in N_r(v)} W_r h_w)), one W0 per node type."""

    def __init__(self, node_types, edge_types, dimension, dropout, relation_attention="none"):
        super().__init__()
        self.edge_types = tuple(edge_types)
        self.self_loop = nn.ModuleDict({t: nn.Linear(dimension, dimension) for t in node_types})
        self.relation = nn.ModuleDict({edge_key(e): nn.Linear(dimension, dimension, bias=False)
                                       for e in self.edge_types})
        self.norm = nn.ModuleDict({t: nn.LayerNorm(dimension) for t in node_types})
        self.dropout = nn.Dropout(dropout)
        if relation_attention not in ("none", "node", "global"):
            raise ValueError("unsupported relation attention mode")
        self.relation_attention = relation_attention
        self.relation_scale = nn.ParameterDict()
        self.relation_bias = nn.ParameterDict()
        if relation_attention != "none":
            # Allocate after every common block. Zero initialization consumes no
            # RNG and preserves the baseline initialization/dropout stream.
            for edge in self.edge_types:
                key = edge_key(edge)
                self.relation_scale[key] = nn.Parameter(torch.zeros(()))
                self.relation_bias[key] = nn.Parameter(torch.zeros(()))

    @staticmethod
    def relation_weights(logits, valid):
        """K_v*softmax on relations with at least one incoming edge at v.

        All-isolated rows are exactly zero. K_v rescales uniform attention to
        the original sum rather than silently changing it into a mean.
        """
        masked = logits.masked_fill(~valid, torch.finfo(logits.dtype).min)
        weights = torch.softmax(masked, dim=1) * valid.to(logits.dtype)
        return weights * valid.sum(dim=1, keepdim=True).to(logits.dtype)

    def forward(self, states, adjacency):
        messages = {t: self.self_loop[t](h) for t, h in states.items()}
        if self.relation_attention != "none":
            incoming = {t: [] for t in states}
            for edge_type in self.edge_types:
                source, destination, key = edge_type[0], edge_type[2], edge_key(edge_type)
                operator = adjacency[key]
                message = self.relation[key](operator(states[source]))
                valid = operator.matrix.crow_indices().diff().ne(0)
                feature = message.tanh().mean(dim=1) if self.relation_attention == "node" else torch.ones_like(message[:, 0])
                logit = self.relation_scale[key] * feature + self.relation_bias[key]
                incoming[destination].append((message, valid, logit))
            for destination, entries in incoming.items():
                if not entries:
                    continue
                valid = torch.stack([entry[1] for entry in entries], dim=1)
                logits = torch.stack([entry[2] for entry in entries], dim=1)
                weights = self.relation_weights(logits, valid)
                for position, (message, _, _) in enumerate(entries):
                    messages[destination] = messages[destination] + weights[:, position:position + 1] * message
            return {t: self.norm[t](states[t] + self.dropout(F.relu(messages[t]))) for t in states}
        for edge_type in self.edge_types:
            source, destination, key = edge_type[0], edge_type[2], edge_key(edge_type)
            # (A h) W equals A (h W); aggregate first, then project the destination rows.
            messages[destination] = messages[destination] + self.relation[key](
                adjacency[key](states[source]))
        return {t: self.norm[t](states[t] + self.dropout(F.relu(messages[t]))) for t in states}


class THGRec(nn.Module):
    def __init__(self, news_inputs: torch.Tensor, glove_weights: torch.Tensor | None,
                 graph: GraphTensors | None, *, dimension: int, heads: int, layers: int, dropout: float,
                 context_mode="none", context: FusionContext | None = None, relation_attention="none"):
        super().__init__()
        if context_mode not in CONTEXT_MODES:
            raise ValueError("unsupported fusion context mode")
        if context_mode != "none":
            if graph is None or graph.graph != "G5" or not isinstance(context, FusionContext):
                raise ValueError("C01 requires G5 and a prepared FusionContext")
            if context.metadata["graph_hash"] != graph.snapshot_fingerprint:
                raise ValueError("C01 context/graph fingerprint mismatch")
        self.context_mode = context_mode
        if relation_attention not in ("none", "node", "global"):
            raise ValueError("unsupported relation attention mode")
        if relation_attention != "none" and (graph is None or graph.graph != "G5" or context_mode != "none"):
            raise ValueError("C02 requires G5 and context OFF; combined variants are not in this plan")
        self.relation_attention = relation_attention
        self.fusion_context = context if context_mode != "none" else None
        self.register_parameter("news_context_weight", None)
        self.register_parameter("user_context_weight", None)
        if dimension % heads:
            raise ValueError("dimension must be divisible by heads")
        self.register_buffer("news_inputs", news_inputs)
        self.graph = graph
        self.words = None
        if glove_weights is None:
            self.text = nn.Linear(news_inputs.shape[1], dimension)
        else:
            if graph is not None:
                raise ValueError("the GloVe text encoder is only supported for G0")
            self.words = nn.Embedding.from_pretrained(glove_weights, freeze=False, padding_idx=0)
            self.text = AttentionEncoder(glove_weights.shape[1], dimension, heads, dropout)
        self.user_encoder = AttentionEncoder(dimension, dimension, heads, dropout)
        self.user_gate = None
        if graph is None:
            return
        types = graph.node_types
        entity = "entity" in types
        self.news_input = nn.Linear(dimension + (ENTITY_DIMENSION if entity else 0), dimension)
        if entity:
            self.entity_input = nn.Linear(ENTITY_DIMENSION, dimension)
            self.missing_entity = nn.Parameter(torch.randn(ENTITY_DIMENSION) * 0.1)
        self.embeddings = nn.ModuleDict({t: nn.Embedding(graph.counts[t], dimension)
                                         for t in ("subcategory", "category") if t in types})
        self.layers = nn.ModuleList(RelationalLayer(types, graph.edge_types, dimension, dropout, relation_attention)
                                    for _ in range(layers))
        self.news_gate = nn.Linear(2 * dimension, dimension)
        self.user_gate = nn.Linear(2 * dimension, dimension) if "user" in types else None
        # Zeros do not consume RNG: common block initialization and subsequent dropout RNG stay matched.
        if context_mode in ("mvp", "news", "constant"):
            self.news_context_weight = nn.Parameter(torch.zeros(dimension, 3))
        if context_mode in ("mvp", "user", "constant"):
            self.user_context_weight = nn.Parameter(torch.zeros(dimension, 1))
        if self.fusion_context is not None:
            if self.fusion_context.news_train.shape != (graph.counts["news"] + 1, 3):
                raise ValueError("C01 news context shape/index mismatch")
            graph.context = self.fusion_context

    def text_vectors(self, ids: torch.Tensor) -> torch.Tensor:
        inputs = self.news_inputs[ids]
        if self.words is None:
            return self.text(inputs)
        return self.text(self.words(inputs), inputs.ne(0))

    def graph_states(self, text: torch.Tensor, phase: str) -> dict[str, torch.Tensor]:
        """GNN outputs z_G for every node; ``text`` holds z_T of graph news nodes."""
        graph = self.graph
        states = {}
        features = text
        if graph.entity_vectors is not None:
            raw = torch.where(graph.entity_known[:, None], graph.entity_vectors, self.missing_entity)
            states["entity"] = self.entity_input(raw)
            features = torch.cat((text, graph.news_entities(raw)), dim=1)
        states["news"] = self.news_input(features)
        if graph.user_history is not None:
            # Inductive user node: mean z_T of the last History items, no user ID.
            states["user"] = graph.user_history(text)
        for node_type, embedding in self.embeddings.items():
            states[node_type] = embedding.weight
        for layer in self.layers:
            states = layer(states, graph.adjacency[phase])
        return states

    def encode_all(self, phase: str) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Fused news vectors h_n for every model index and z_G of users (if any)."""
        ids = torch.arange(len(self.news_inputs), device=self.news_inputs.device)
        if self.graph is None:
            return torch.cat([self.text_vectors(ids[i:i + 4096]) for i in range(0, len(ids), 4096)]), None
        text = self.text_vectors(ids)
        states = self.graph_states(text[1:], phase)
        graph_news = states["news"]
        logit = self.news_gate(torch.cat((text[1:], graph_news), dim=1))
        if self.news_context_weight is not None:
            q = self.fusion_context.news(phase, constant=self.context_mode == "constant")[1:]
            logit = logit + F.linear(q, self.news_context_weight)
        gate = torch.sigmoid(logit)
        fused = torch.cat((text[:1], text[1:] + gate * graph_news))
        return fused, states.get("user")

    def user_vectors(self, history_vectors, valid, graph_users):
        local = self.user_encoder(history_vectors, valid)
        if graph_users is None or self.user_gate is None:
            return local
        logit = self.user_gate(torch.cat((local, graph_users), dim=1))
        if self.user_context_weight is not None:
            q = self.fusion_context.user(valid, constant=self.context_mode == "constant")
            logit = logit + F.linear(q, self.user_context_weight)
        gate = torch.sigmoid(logit)
        return local + gate * graph_users

    def forward(self, histories, candidates, users, phase="train"):
        if self.context_mode != "none" and histories.shape[1] > 50:
            raise ValueError("C01 History input exceeds cap50")
        ids = torch.cat((histories, candidates), dim=1)
        if self.graph is None:
            unique, inverse = torch.unique(ids, return_inverse=True)
            vectors, graph_users = self.text_vectors(unique)[inverse], None
        else:
            news, user_states = self.encode_all(phase)
            vectors = news[ids]
            graph_users = None if user_states is None else user_states[users]
        border = histories.shape[1]
        user = self.user_vectors(vectors[:, :border], histories.ne(0), graph_users)
        return torch.einsum("bd,bcd->bc", user, vectors[:, border:])


def history_indices(history_ids, news_index, history_size):
    history = [news_index[item] for item in history_ids][-history_size:]
    return history + [0] * (history_size - len(history))


def training_examples(rows, news_index, user_index, history_size):
    """One example per click with >= 1 unclicked candidate; empty History skipped (as B6)."""
    examples, skipped = [], 0
    for row in rows:
        positives = [news_index[n] for n, label in zip(row.candidate_ids, row.labels) if label == 1]
        negatives = [news_index[n] for n, label in zip(row.candidate_ids, row.labels) if label == 0]
        if not positives or not negatives:
            continue
        if not row.history_ids:
            skipped += len(positives)
            continue
        history = history_indices(row.history_ids, news_index, history_size)
        user = user_index[row.user_id]
        examples.extend((history, user, positive, negatives) for positive in positives)
    if not examples:
        raise ValueError("THG-Rec needs training impressions with History, clicks and non-clicks")
    return examples, skipped


def train_epoch(model, examples, optimizer, rng, *, batch_size, negative_ratio, device):
    model.train()
    order = rng.permutation(len(examples))
    total, batches = 0.0, 0
    for start in range(0, len(order), batch_size):
        batch = [examples[i] for i in order[start:start + batch_size]]
        candidates = []
        for _, _, positive, negatives in batch:
            sampled = rng.choice(negatives, negative_ratio, replace=len(negatives) < negative_ratio)
            candidates.append([positive, *sampled.tolist()])
        logits = model(torch.tensor([e[0] for e in batch], device=device),
                       torch.tensor(candidates, device=device),
                       torch.tensor([e[1] for e in batch], device=device), phase="train")
        loss = F.cross_entropy(logits, torch.zeros(len(batch), dtype=torch.long, device=device))
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite training loss at batch starting {start}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item()
        batches += 1
    return total / batches


@torch.inference_mode()
def score_rows(model, rows, news_index, user_index, *, history_size, device, batch_size=512):
    """Scores in candidate order for every row, using the score snapshot."""
    if model.context_mode != "none" and history_size != 50:
        raise ValueError("C01 scoring requires History cap50")
    model.eval()
    news, user_states = model.encode_all("score")
    results = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        histories = torch.tensor([history_indices(r.history_ids, news_index, history_size) for r in batch],
                                 device=device)
        graph_users = None
        if user_states is not None:
            graph_users = user_states[torch.tensor([user_index[r.user_id] for r in batch], device=device)]
        users = model.user_vectors(news[histories], histories.ne(0), graph_users)
        lengths = [len(r.candidate_ids) for r in batch]
        candidates = torch.tensor([news_index[n] for r in batch for n in r.candidate_ids], device=device)
        owners = torch.arange(len(batch), device=device).repeat_interleave(
            torch.tensor(lengths, device=device), output_size=len(candidates))
        flat = (users[owners] * news[candidates]).sum(dim=1).cpu().tolist()
        offset = 0
        for row, length in zip(batch, lengths):
            scores = flat[offset:offset + length]
            offset += length
            if not all(math.isfinite(s) for s in scores):
                raise FloatingPointError(f"{row.source}/{row.impression_id}: nonfinite score")
            results.append(scores)
    return results


def mean_metrics(rows, scores) -> dict:
    """Impression-macro AUC and nDCG@10 (validation epoch selection only)."""
    auc = [v for r, s in zip(rows, scores, strict=True) if (v := auc_score(r.labels, s)) is not None]
    ndcg = [v for r, s in zip(rows, scores, strict=True) if (v := ndcg_score(r.labels, s, 10)) is not None]
    return {"auc": math.fsum(auc) / len(auc) if auc else None,
            "ndcg@10": math.fsum(ndcg) / len(ndcg) if ndcg else None}
