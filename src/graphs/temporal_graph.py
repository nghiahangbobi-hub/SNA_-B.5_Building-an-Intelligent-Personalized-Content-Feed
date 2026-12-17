"""Hourly prefix graphs for T01 and a batch-order-matched History control.

Only observed source-impression labels strictly before each hour may add edges.
The approved P-T node universe/static History/content relations stay unchanged.
Sparse operators are cached on disk; only the current training hour is on device.
"""
from collections import Counter, defaultdict
from copy import copy
from datetime import timedelta
import json
import math
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from src.graphs.mind_graph import _edge_array, _top_k_transitions
from src.models.checkpoints import file_fingerprint, graph_fingerprint, json_fingerprint
from src.models.thg_rec import SparseOperator, edge_key, mean_adjacency, train_epoch, training_examples

MODES = ("history", "history_hourly", "hourly")
DYNAMIC = (("user", "clicked", "news"), ("news", "clicked_by", "user"),
           ("news", "co_click_next", "news"), ("news", "co_click_prev", "news"))


def hour_start(timestamp):
    return timestamp.replace(minute=0, second=0, microsecond=0)


class HourlyGraphSchedule:
    def __init__(self, snapshots, source_rows, *, mode, r4_top_k=10, cache_dir=None):
        if mode not in ("history_hourly", "hourly"):
            raise ValueError("hourly schedule requires hourly or history_hourly mode")
        if not source_rows or snapshots.cutoff is None or any(r.timestamp >= snapshots.cutoff for r in source_rows):
            raise ValueError("temporal graph source must be strictly before evaluation cutoff")
        if len({r.key for r in source_rows}) != len(source_rows):
            raise ValueError("duplicate temporal source impression")
        if r4_top_k < 1:
            raise ValueError("r4_top_k must be positive")
        self.mode, self.snapshots, self.r4_top_k = mode, snapshots, r4_top_k
        self.rows = sorted(source_rows, key=lambda r: (r.timestamp, r.source, r.impression_id))
        self.groups = defaultdict(list)
        for row in self.rows:
            self.groups[hour_start(row.timestamp)].append(row)
        self.hours = sorted(self.groups)
        self.cache_dir = Path(cache_dir) if cache_dir else Path(tempfile.mkdtemp(prefix="thg-hourly-"))
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.records, self.examples = [], {}
        self.prepared = False
        self.base_fingerprint = graph_fingerprint(snapshots)
        self.source_hash = json_fingerprint([
            [*r.key, r.timestamp.isoformat(), r.user_id, list(r.candidate_ids), list(r.labels)] for r in self.rows])

    def _prefixes(self):
        """Incremental R1/R4 updates; no evaluation rows/labels are an input here."""
        s = self.snapshots
        users, news = s.indices["user"], s.indices["news"]
        count = len(news)
        r1 = set((s.train[DYNAMIC[0]][0] * count + s.train[DYNAMIC[0]][1]).tolist())
        transitions = Counter()
        last = {}
        for user, history in enumerate(s.user_history):
            last[user] = history[-1] if history else None
            for left, right in zip(history, history[1:]):
                if left != right:
                    transitions[(left, right)] += 1
        cursor = 0
        for hour in self.hours:
            while cursor < len(self.rows) and self.rows[cursor].timestamp < hour:
                row = self.rows[cursor]
                user = users[row.user_id]
                positive = [news[n] for n, label in zip(row.candidate_ids, row.labels, strict=True) if label == 1]
                r1.update(user * count + n for n in positive)
                if len(positive) == 1:
                    previous, current = last[user], positive[0]
                    if previous is not None and previous != current:
                        transitions[(previous, current)] += 1
                    last[user] = current
                elif len(positive) > 1:
                    last[user] = None  # Same-impression click order is unknown.
                cursor += 1
            keys = np.array(sorted(r1), dtype=np.int64)
            left, right = _top_k_transitions(transitions, s.nodes["news"], self.r4_top_k)
            edges = {
                DYNAMIC[0]: np.stack((keys // count, keys % count)),
                DYNAMIC[1]: _edge_array(keys % count, keys // count, len(users)),
                DYNAMIC[2]: _edge_array(left, right, count),
                DYNAMIC[3]: _edge_array(right, left, count),
            }
            yield hour, edges, cursor

    @staticmethod
    def _edge_identity(edges):
        import hashlib
        return json_fingerprint({edge_key(k): {"shape": list(v.shape),
            "sha256": hashlib.sha256(np.ascontiguousarray(v, dtype="<i8").tobytes()).hexdigest()}
            for k, v in edges.items()})

    def prepare(self, graph, *, history_size=50):
        """Build each hour once on CPU, before fitting; disk cache verified on load."""
        if self.prepared:
            raise ValueError("schedule already prepared")
        if graph.graph != "G5":
            raise ValueError("temporal schedule requires G5")
        if graph.snapshot_fingerprint != self.base_fingerprint:
            raise ValueError("temporal schedule and graph node/snapshot identity differ")
        started = time.perf_counter()
        model_news = {n: i + 1 for i, n in enumerate(self.snapshots.nodes["news"])}
        self.skipped = 0
        for hour in self.hours:
            rows = self.groups[hour]
            usable = [r for r in rows if r.history_ids and 0 < sum(r.labels) < len(r.labels)]
            self.examples[hour] = (training_examples(usable, model_news, self.snapshots.indices["user"], history_size)[0]
                                   if usable else [])
            self.skipped += sum(sum(r.labels) for r in rows if not r.history_ids and 0 < sum(r.labels) < len(r.labels))
        prefixes = self._prefixes() if self.mode == "hourly" else (
            (hour, {k: self.snapshots.train[k] for k in DYNAMIC}, 0) for hour in self.hours)
        for number, (hour, edges, cursor) in enumerate(prefixes, 1):
            path, digest = None, None
            if self.mode == "hourly" and self.examples[hour]:
                path = self.cache_dir / (hour.strftime("%Y%m%dT%H") + ".npz")
                if path.exists():
                    raise FileExistsError("preserve existing temporal cache: " + str(path))
                arrays = {}
                for i, edge in enumerate(DYNAMIC):
                    operator = SparseOperator(mean_adjacency(edges[edge], graph.counts[edge[0]], graph.counts[edge[2]]))
                    for label, matrix in (("m", operator.matrix), ("t", operator.transpose)):
                        arrays[f"{i}_{label}_row"] = matrix.crow_indices().numpy()
                        arrays[f"{i}_{label}_col"] = matrix.col_indices().numpy()
                        arrays[f"{i}_{label}_value"] = matrix.values().numpy()
                # Compressed CPU cache lives in scratch, not the exported experiment ZIP.
                np.savez_compressed(path, **arrays)
                digest = file_fingerprint(path)
            self.records.append({"hour": hour.isoformat(), "event_cutoff": hour.isoformat(),
                "max_event_time": self.rows[cursor - 1].timestamp.isoformat() if cursor else None,
                "source_impressions_used": cursor, "dynamic_edge_identity": self._edge_identity(edges),
                "edge_counts": {edge_key(k): int(v.shape[1]) for k, v in edges.items()},
                "training_examples": len(self.examples[hour]),
                "cache_file": None if path is None else path.name, "cache_sha256": digest})
            if number == 1 or number % 24 == 0 or number == len(self.hours):
                print(f"TEMPORAL_CACHE {number}/{len(self.hours)} hours; cutoff={hour.isoformat()}", flush=True)
        self.build_seconds = time.perf_counter() - started
        self.prepared = True
        self._history_operators = {edge_key(k): graph.adjacency["train"][edge_key(k)] for k in DYNAMIC}

    def contract(self):
        if not self.prepared:
            raise ValueError("prepare temporal schedule before creating contract")
        # Cache serialization/runtime paths/timing do not define the scientific identity.
        schedule = [{k: v for k, v in r.items() if k not in ("cache_file", "cache_sha256")} for r in self.records]
        return {"mode": self.mode, "bucket_hours": 1, "ordering": "chronological_hours_shuffle_examples_within_hour",
            "event_policy": "source_impression_events_strictly_before_hour_start;current_hour_labels_excluded",
            "static_history_policy": "approved_P-T_History_assumed_pre09;timestamps_not_invented",
            "node_content_policy": "same_fixed_transductive_universe_as_G5",
            "evaluation_policy": "fixed_pre_evaluation_day_graph;no_evaluation_day_updates",
            "base_graph_fingerprint": self.base_fingerprint, "source_events_hash": self.source_hash,
            "schedule_hash": json_fingerprint(schedule), "snapshots": schedule}

    def activate(self, graph, hour, device):
        if self.mode == "history_hourly":
            return
        record = self.records[self.hours.index(hour)]
        path = self.cache_dir / record["cache_file"]
        if file_fingerprint(path) != record["cache_sha256"]:
            raise ValueError("temporal cache checksum mismatch")
        keys = [edge_key(k) for k in DYNAMIC]
        # Drop the previous hour before allocating current-hour operators on the GPU.
        for key in keys:
            graph.adjacency["train"].pop(key, None)
        with np.load(path, allow_pickle=False) as arrays:
            for i, edge in enumerate(DYNAMIC):
                shape = (graph.counts[edge[2]], graph.counts[edge[0]])
                matrices = []
                for label, size in (("m", shape), ("t", shape[::-1])):
                    matrices.append(torch.sparse_csr_tensor(
                        torch.from_numpy(arrays[f"{i}_{label}_row"]),
                        torch.from_numpy(arrays[f"{i}_{label}_col"]),
                        torch.from_numpy(arrays[f"{i}_{label}_value"]), size=size, check_invariants=True).to(device))
                operator = copy(self._history_operators[edge_key(edge)])
                operator.matrix, operator.transpose = matrices
                operator.nnz = matrices[0]._nnz()
                graph.adjacency["train"][edge_key(edge)] = operator

    def train_epoch(self, model, optimizer, rng, *, batch_size, negative_ratio, device):
        if not self.prepared:
            raise ValueError("schedule has not been prepared")
        total, batches = 0.0, 0
        for hour in self.hours:
            examples = self.examples[hour]
            if not examples:
                continue
            self.activate(model.graph, hour, device)
            loss = train_epoch(model, examples, optimizer, rng, batch_size=batch_size,
                               negative_ratio=negative_ratio, device=device)
            count = math.ceil(len(examples) / batch_size)
            total += loss * count
            batches += count
        if not batches:
            raise ValueError("temporal schedule has no trainable examples")
        # Restore the declared History operator set for truthful graph summaries.
        if self.mode == "hourly":
            for key, op in self._history_operators.items():
                restored = copy(op)
                restored.matrix, restored.transpose = op.matrix.to(device), op.transpose.to(device)
                model.graph.adjacency["train"][key] = restored
        return total / batches
