"""Heterogeneous MIND graph for THG-Rec: relations R1-R5 and basic-version snapshots.

Proposal 3.4 and 6.2. One node set, two edge sets:

* ``train`` (Ghist): every user's static History (before 09/11), R4 from History order and
  the content relations. It holds no impression click, so no training label is an edge of
  the graph the model trains on.
* ``score``: Ghist plus clicks of impressions strictly before the cutoff (R1 and R4).

Under clean GTS, evaluation rows contribute their user, static History and candidate IDs.
The separate static E1 API deliberately adds evaluation clicks to the score edge set.
"""

from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
import csv
from dataclasses import dataclass
from datetime import datetime
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np

EdgeType = tuple[str, str, str]

NODE_TYPES = ("user", "news", "entity", "subcategory", "category")
ENTITY_DIMENSION = 100
# Each relation is message passing in both directions, one weight matrix per direction.
RELATION_EDGE_TYPES: dict[str, tuple[EdgeType, ...]] = {
    "R1": (("user", "clicked", "news"), ("news", "clicked_by", "user")),
    "R2": (("news", "mentions", "entity"), ("entity", "mentioned_in", "news")),
    "R3": (("news", "in", "subcategory"), ("subcategory", "contains", "news"),
           ("subcategory", "sub_of", "category"), ("category", "parent_of", "subcategory")),
    "R4": (("news", "co_click_next", "news"), ("news", "co_click_prev", "news")),
    "R5": (("entity", "co_occurs", "entity"),),
}
RELATIONS = tuple(RELATION_EDGE_TYPES)
GRAPH_CONFIGS: dict[str, tuple[str, ...]] = {
    "G0": (),
    "G1": ("R1",),
    "G2": ("R4",),
    "G3": ("R2", "R5"),
    "G5": RELATIONS,
}

E3_GRAPHS = tuple(GRAPH_CONFIGS)
GRAPH_CONFIGS.update({
    f"G5_without_{removed}": tuple(relation for relation in RELATIONS if relation != removed)
    for removed in ("R1", "R3", "R4")
})
GRAPH_CONFIGS["G5_without_R2_R5"] = ("R1", "R3", "R4")


@dataclass(frozen=True, slots=True)
class NewsContent:
    category: str | None
    subcategory: str | None
    entities: tuple[tuple[str, float], ...]  # (WikidataId, max confidence), sorted by ID

    @property
    def subcategory_id(self) -> str | None:
        """Category-qualified, so equal labels under different categories stay distinct."""
        if self.subcategory is None:
            return None
        return f"{self.category}::{self.subcategory}" if self.category else self.subcategory


def parse_entity_field(text: str) -> dict[str, float]:
    """One title/abstract entity column: a JSON list of {WikidataId, Confidence, ...}."""
    text = text.strip()
    if not text:
        return {}
    try:
        items = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid entity JSON: {exc}") from exc
    if not isinstance(items, list):
        raise ValueError("entity field must be a JSON list")
    found: dict[str, float] = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("entity item must be a JSON object")
        entity_id = item.get("WikidataId")
        if not isinstance(entity_id, str) or not entity_id.strip():
            raise ValueError("entity item without WikidataId")
        confidence = item.get("Confidence")
        if (isinstance(confidence, bool) or not isinstance(confidence, (int, float))
                or not isfinite(confidence) or not 0 <= confidence <= 1):
            raise ValueError(f"entity {entity_id}: Confidence must be a finite number in [0, 1]")
        entity_id = sys.intern(entity_id.strip())
        found[entity_id] = max(found.get(entity_id, 0.0), float(confidence))
    return found


def read_news_content(paths: Iterable[str | Path]) -> dict[str, NewsContent]:
    """Category, subcategory and entities; conflicting records across files are errors."""
    content: dict[str, NewsContent] = {}
    for path in paths:
        with Path(path).open(encoding="utf-8-sig", newline="") as handle:
            for line_number, fields in enumerate(csv.reader(handle, delimiter="\t",
                                                            quoting=csv.QUOTE_NONE), 1):
                try:
                    if len(fields) != 8 or not fields[0]:
                        raise ValueError("expected eight news columns and ID")
                    entities = parse_entity_field(fields[6])
                    for entity_id, confidence in parse_entity_field(fields[7]).items():
                        entities[entity_id] = max(entities.get(entity_id, 0.0), confidence)
                    item = NewsContent(sys.intern(fields[1].strip()) if fields[1].strip() else None,
                                       sys.intern(fields[2].strip()) if fields[2].strip() else None,
                                       tuple(sorted(entities.items())))
                    news_id = sys.intern(fields[0])
                    if news_id in content and content[news_id] != item:
                        raise ValueError(f"conflicting content for {news_id}")
                    content[news_id] = item
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not content:
        raise ValueError("news content is empty")
    return content


def read_entity_embeddings(paths: Iterable[str | Path], wanted: Iterable[str]) -> dict[str, np.ndarray]:
    """TransE vectors (100-d) for the wanted entities; files may repeat equal vectors."""
    wanted = set(wanted)
    vectors: dict[str, np.ndarray] = {}
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                parts = line.split()
                if not parts:
                    continue
                try:
                    if len(parts) != ENTITY_DIMENSION + 1:
                        raise ValueError(f"expected an ID and {ENTITY_DIMENSION} values")
                    entity_id = parts[0]
                    if entity_id not in wanted:
                        continue
                    vector = np.asarray(parts[1:], dtype=np.float32)
                    if not np.isfinite(vector).all():
                        raise ValueError(f"nonfinite vector for {entity_id}")
                    previous = vectors.get(entity_id)
                    if previous is not None and not np.allclose(previous, vector, rtol=0, atol=1e-6):
                        raise ValueError(f"conflicting vectors for {entity_id}")
                    vectors[entity_id] = vector
                except ValueError as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
    return vectors


@dataclass(frozen=True)
class GraphSnapshots:
    cutoff: datetime | None
    nodes: dict[str, tuple[str, ...]]
    indices: dict[str, dict[str, int]]
    train: dict[EdgeType, np.ndarray]  # int64 (2, E): source row 0, destination row 1
    score: dict[EdgeType, np.ndarray]
    user_history: tuple[tuple[int, ...], ...]  # news indices in History order, per user node
    diagnostics: dict[str, int]


def _edge_array(sources: Sequence[int], destinations: Sequence[int], destination_count: int) -> np.ndarray:
    """Unique edges sorted by (source, destination)."""
    if len(sources) != len(destinations):
        raise ValueError("edge endpoint lists differ in length")
    if not len(sources):
        return np.zeros((2, 0), dtype=np.int64)
    src = np.asarray(sources, dtype=np.int64)
    dst = np.asarray(destinations, dtype=np.int64)
    keys = np.unique(src * destination_count + dst)
    return np.stack((keys // destination_count, keys % destination_count))


def _top_k_transitions(counts: Counter, news_ids: Sequence[str], top_k: int) -> tuple[list[int], list[int]]:
    """Keep each source's top-k successors by count; ties broken by successor ID."""
    by_source: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for (source, destination), count in counts.items():
        by_source[source].append((count, destination))
    sources, destinations = [], []
    for source, neighbours in by_source.items():
        neighbours.sort(key=lambda item: (-item[0], news_ids[item[1]]))
        for _, destination in neighbours[:top_k]:
            sources.append(source)
            destinations.append(destination)
    return sources, destinations


def _count_transitions(sequences: Iterable[list[int | None]], counts: Counter) -> None:
    """Consecutive distinct clicks; None marks a break (ambiguous order)."""
    for sequence in sequences:
        for left, right in zip(sequence, sequence[1:]):
            if left is not None and right is not None and left != right:
                counts[(left, right)] += 1


def build_snapshots(source_rows: Sequence, eval_rows: Sequence, content: dict[str, NewsContent], *,
                    cutoff: datetime, r4_top_k: int = 10,
                    min_entity_confidence: float = 0.0) -> GraphSnapshots:
    """Build Ghist (train) and Ghist + pre-cutoff clicks (score) over one node set."""
    _check_temporal_boundary(source_rows, eval_rows, cutoff)
    return _build_snapshots(source_rows, eval_rows, content, cutoff=cutoff, click_rows=source_rows,
                            r4_top_k=r4_top_k, min_entity_confidence=min_entity_confidence)


def build_e1_snapshots(source_rows, eval_rows, content, *, protocol, cutoff, all_rows,
                       r4_top_k=10, min_entity_confidence=0.0):
    """Use the random fit partition or deliberately leak clicks into the static score graph."""
    if {row.key for row in source_rows} & {row.key for row in eval_rows}:
        raise ValueError("E1 training and evaluation impressions must be disjoint")
    if protocol == "random" and cutoff is None:
        click_rows = source_rows
    elif protocol == "gts_static" and cutoff is not None:
        _check_temporal_boundary(source_rows, eval_rows, cutoff)
        if not {row.key for row in eval_rows} <= {row.key for row in all_rows}:
            raise ValueError("static E1 requires the full evaluation split as a scoring graph source")
        click_rows = all_rows
    else:
        raise ValueError("invalid E1 scoring graph protocol/cutoff")
    return _build_snapshots(source_rows, eval_rows, content, cutoff=cutoff, click_rows=click_rows,
                            r4_top_k=r4_top_k, min_entity_confidence=min_entity_confidence)


def _check_temporal_boundary(source_rows, eval_rows, cutoff):
    for row in source_rows:
        if row.timestamp >= cutoff:
            raise ValueError(f"{row.source}/{row.impression_id}: source row is not before cutoff {cutoff}")
    for row in eval_rows:
        if row.timestamp < cutoff:
            raise ValueError(f"{row.source}/{row.impression_id}: evaluation row precedes cutoff {cutoff}")


def _build_snapshots(source_rows, eval_rows, content, *, cutoff, click_rows, r4_top_k,
                     min_entity_confidence):
    if r4_top_k < 1:
        raise ValueError("r4_top_k must be positive")
    if not 0 <= min_entity_confidence <= 1:
        raise ValueError("min_entity_confidence must be in [0, 1]")
    if not source_rows or not eval_rows:
        raise ValueError("graph needs nonempty source and evaluation rows")

    # Static History: the earliest row of each user, as in E0 and B5.
    earliest = {}
    news_set = set()
    for row in (*source_rows, *eval_rows):
        for news_id in (*row.history_ids, *row.candidate_ids):
            if news_id not in content:
                raise ValueError(f"{row.source}/{row.impression_id}: news {news_id} missing from news.tsv")
            news_set.add(news_id)
        previous = earliest.get(row.user_id)
        if previous is None or (row.timestamp, row.source, row.impression_id) < (
                previous.timestamp, previous.source, previous.impression_id):
            earliest[row.user_id] = row

    users = tuple(sorted(earliest))
    news = tuple(sorted(news_set))
    news_index = {news_id: i for i, news_id in enumerate(news)}
    user_index = {user: i for i, user in enumerate(users)}
    news_entities = {
        news_id: [entity for entity, confidence in content[news_id].entities
                  if confidence >= min_entity_confidence]
        for news_id in news
    }
    entities = tuple(sorted({entity for items in news_entities.values() for entity in items}))
    subcategories = tuple(sorted({content[n].subcategory_id for n in news} - {None}))
    categories = tuple(sorted({content[n].category for n in news} - {None}))
    nodes = {"user": users, "news": news, "entity": entities,
             "subcategory": subcategories, "category": categories}
    indices = {node_type: {node_id: i for i, node_id in enumerate(ids)} for node_type, ids in nodes.items()}
    entity_index, subcategory_index = indices["entity"], indices["subcategory"]
    category_index = indices["category"]
    count = {node_type: len(ids) for node_type, ids in nodes.items()}

    # Content relations R2, R3, R5: available from publication, shared by both snapshots.
    r2_news, r2_entity, r5_left, r5_right = [], [], [], []
    r3_news, r3_sub, r3_sub_parent, r3_category = [], [], [], []
    for i, news_id in enumerate(news):
        mentioned = [entity_index[e] for e in news_entities[news_id]]
        r2_news.extend([i] * len(mentioned))
        r2_entity.extend(mentioned)
        for a in range(len(mentioned)):
            for b in range(a + 1, len(mentioned)):
                r5_left.extend((mentioned[a], mentioned[b]))
                r5_right.extend((mentioned[b], mentioned[a]))
        item = content[news_id]
        if item.subcategory_id is not None:
            r3_news.append(i)
            r3_sub.append(subcategory_index[item.subcategory_id])
            if item.category is not None:
                r3_sub_parent.append(subcategory_index[item.subcategory_id])
                r3_category.append(category_index[item.category])
    shared = {
        ("news", "mentions", "entity"): _edge_array(r2_news, r2_entity, count["entity"]),
        ("entity", "mentioned_in", "news"): _edge_array(r2_entity, r2_news, count["news"]),
        ("news", "in", "subcategory"): _edge_array(r3_news, r3_sub, count["subcategory"]),
        ("subcategory", "contains", "news"): _edge_array(r3_sub, r3_news, count["news"]),
        ("subcategory", "sub_of", "category"): _edge_array(r3_sub_parent, r3_category, count["category"]),
        ("category", "parent_of", "subcategory"): _edge_array(r3_category, r3_sub_parent, count["subcategory"]),
        ("entity", "co_occurs", "entity"): _edge_array(r5_left, r5_right, count["entity"]),
    }

    # R1 and R4 from History (Ghist).
    user_history = tuple(tuple(news_index[n] for n in earliest[user].history_ids) for user in users)
    hist_users = [u for u, history in enumerate(user_history) for _ in history]
    hist_news = [n for history in user_history for n in history]

    click_users, click_news = [], []
    skipped_clicks = 0
    events: dict[int, list[tuple[tuple, list[int | None]]]] = defaultdict(list)
    for row in click_rows:
        # The static experiment projects future clicks onto the same node set as clean GTS.
        positives = [news_index.get(n) for n, label in zip(row.candidate_ids, row.labels) if label == 1]
        user = user_index.get(row.user_id)
        if user is None:
            skipped_clicks += len(positives)
            continue
        known = [news_id for news_id in positives if news_id is not None]
        skipped_clicks += len(positives) - len(known)
        click_users.extend([user] * len(known))
        click_news.extend(known)
        if positives:
            events[user].append(((row.timestamp, row.source, row.impression_id), positives))

    history_counts: Counter = Counter()
    _count_transitions((list(history) for history in user_history), history_counts)
    score_counts: Counter = Counter()
    breaks = 0
    sequences = []
    for user, history in enumerate(user_history):
        sequence: list[int | None] = list(history)
        for _, positives in sorted(events.get(user, ()), key=lambda event: event[0]):
            if len(positives) == 1:
                sequence.append(positives[0])
            else:
                # Several clicks in one impression have no known order: break the chain.
                sequence.append(None)
                breaks += 1
        sequences.append(sequence)
    _count_transitions(sequences, score_counts)

    def dynamic(r1_users, r1_news, transitions):
        r4_src, r4_dst = _top_k_transitions(transitions, news, r4_top_k)
        return {
            ("user", "clicked", "news"): _edge_array(r1_users, r1_news, count["news"]),
            ("news", "clicked_by", "user"): _edge_array(r1_news, r1_users, count["user"]),
            ("news", "co_click_next", "news"): _edge_array(r4_src, r4_dst, count["news"]),
            ("news", "co_click_prev", "news"): _edge_array(r4_dst, r4_src, count["news"]),
        }

    train = {**dynamic(hist_users, hist_news, history_counts), **shared}
    score = {**dynamic(hist_users + click_users, hist_news + click_news, score_counts), **shared}
    expected = {edge_type for types in RELATION_EDGE_TYPES.values() for edge_type in types}
    if set(train) != expected or set(score) != expected:
        raise AssertionError("snapshot edge types differ from RELATION_EDGE_TYPES")
    diagnostics = {"r4_multi_click_breaks": breaks, "source_impressions": len(source_rows),
                   "eval_impressions": len(eval_rows), "source_clicks": len(click_news)}
    if click_rows is not source_rows:
        evaluation_keys = {row.key for row in eval_rows}
        diagnostics.update(scoring_click_impressions=len(click_rows),
                           scoring_eval_impressions=sum(row.key in evaluation_keys for row in click_rows),
                           scoring_clicks_outside_node_set=skipped_clicks)
    return GraphSnapshots(cutoff, nodes, indices, train, score, user_history, diagnostics)


def select_edges(edges: dict[EdgeType, np.ndarray], graph: str) -> dict[EdgeType, np.ndarray]:
    if graph not in GRAPH_CONFIGS:
        raise ValueError(f"unknown graph {graph}; G4 needs R6, which is not implemented")
    return {edge_type: edges[edge_type] for relation in GRAPH_CONFIGS[graph]
            for edge_type in RELATION_EDGE_TYPES[relation]}


def active_node_types(graph: str) -> tuple[str, ...]:
    """Node types the GNN runs on; news is always present."""
    if graph not in GRAPH_CONFIGS:
        raise ValueError(f"unknown graph {graph}; G4 needs R6, which is not implemented")
    used = {"news"} | {node_type for relation in GRAPH_CONFIGS[graph]
                       for src, _, dst in RELATION_EDGE_TYPES[relation] for node_type in (src, dst)}
    return tuple(node_type for node_type in NODE_TYPES if node_type in used)


def summarize_snapshots(snapshots: GraphSnapshots, eval_rows: Sequence, graph: str) -> dict:
    """Node/edge counts and evaluation coverage of one graph configuration (label-free)."""
    types = active_node_types(graph)
    counts = {node_type: len(snapshots.nodes[node_type]) for node_type in types}
    result = {"graph": graph, "relations": list(GRAPH_CONFIGS[graph]), "cutoff": snapshots.cutoff.isoformat() if snapshots.cutoff else None,
              "nodes": counts}
    for phase, edges in (("train", snapshots.train), ("score", snapshots.score)):
        selected = select_edges(edges, graph)
        degree = {node_type: np.zeros(n, dtype=np.int64) for node_type, n in counts.items()}
        for (src, _, dst), array in selected.items():
            degree[dst] += np.bincount(array[1], minlength=counts[dst])
        result[phase] = {
            "edges": {"__".join(edge_type): int(array.shape[1]) for edge_type, array in selected.items()},
            "isolated_nodes": {node_type: int((d == 0).sum()) for node_type, d in degree.items()},
        }
        if "user" in types:
            users = {snapshots.indices["user"][row.user_id] for row in eval_rows}
            result[phase]["eval_users_with_edges"] = int(sum(degree["user"][u] > 0 for u in users))
        candidates = {snapshots.indices["news"][n] for row in eval_rows for n in row.candidate_ids}
        result[phase]["eval_candidates_with_edges"] = int(sum(degree["news"][n] > 0 for n in candidates))
    eval_users = {row.user_id for row in eval_rows}
    eval_candidates = {n for row in eval_rows for n in row.candidate_ids}
    result["coverage"] = {
        "eval_users": len(eval_users),
        "eval_user_node_rate": sum(u in snapshots.indices["user"] for u in eval_users) / len(eval_users),
        "eval_candidates": len(eval_candidates),
        "eval_candidate_node_rate": sum(n in snapshots.indices["news"] for n in eval_candidates)
        / len(eval_candidates),
        "eval_users_with_history": sum(bool(snapshots.user_history[snapshots.indices["user"][u]])
                                       for u in eval_users),
    }
    result["diagnostics"] = dict(snapshots.diagnostics)
    return result
