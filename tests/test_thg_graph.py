"""THG-Rec graph: R1-R5, snapshot timing rules and leakage guards (no torch needed)."""

from dataclasses import replace
from datetime import datetime
import json

import numpy as np
import pytest

from src.data_loader.mind_reader import Behavior
from src.graphs.mind_graph import (
    GRAPH_CONFIGS, NewsContent, active_node_types, build_e1_snapshots, build_snapshots, parse_entity_field,
    read_entity_embeddings, read_news_content, select_edges, summarize_snapshots,
)

CUTOFF = datetime(2019, 11, 14)


def entity(wikidata_id, confidence=1.0):
    return {"Label": wikidata_id, "Type": "P", "WikidataId": wikidata_id, "Confidence": confidence,
            "OccurrenceOffsets": [0], "SurfaceForms": [wikidata_id]}


CONTENT = {
    "N1": NewsContent("sports", "football", (("Q1", 1.0), ("Q2", 0.9))),
    "N2": NewsContent("sports", "tennis", (("Q2", 0.8),)),
    "N3": NewsContent("news", "world", (("Q1", 0.5), ("Q3", 1.0))),
    "N4": NewsContent("news", "world", ()),
    "N5": NewsContent("travel", None, (("Q3", 0.2),)),
    "N6": NewsContent(None, None, ()),
}


def behavior(impression_id, user, day, history, candidates, *, source="train", hour=12):
    ids = tuple(item.split("-")[0] for item in candidates.split())
    labels = tuple(int(item.split("-")[1]) for item in candidates.split())
    return Behavior(source, impression_id, user, datetime(2019, 11, day, hour), len(history.split()),
                    ids, labels, history_ids=tuple(history.split()))


SOURCE = [
    behavior("1", "U1", 10, "N1 N2", "N3-1 N4-0"),
    behavior("2", "U1", 11, "N1 N2", "N5-1 N4-0"),
    behavior("3", "U2", 12, "N2", "N3-1 N5-1 N4-0"),  # two clicks: R4 break
    behavior("4", "U2", 13, "N2", "N6-1 N4-0"),
]
EVAL = [
    behavior("5", "U3", 14, "N5", "N6-1 N4-0", source="dev"),
    behavior("6", "U1", 14, "N1 N2", "N4-1 N6-0", source="dev"),
]


def pairs(snapshot_edges, edge_type, snapshots):
    src_type, _, dst_type = edge_type
    src, dst = snapshot_edges[edge_type]
    return {(snapshots.nodes[src_type][a], snapshots.nodes[dst_type][b]) for a, b in zip(src, dst)}


@pytest.fixture
def snapshots():
    return build_snapshots(SOURCE, EVAL, CONTENT, cutoff=CUTOFF)



def test_e1_static_changes_only_score_edges_and_projects_unknown_nodes(snapshots):
    unknown = behavior("7", "U-future", 15, "N1", "N4-1 N6-0", source="dev")
    static = build_e1_snapshots(SOURCE, EVAL, CONTENT, protocol="gts_static", cutoff=CUTOFF,
                                all_rows=[*SOURCE, *EVAL, unknown])
    assert static.nodes == snapshots.nodes and static.user_history == snapshots.user_history
    for relation in snapshots.train:
        np.testing.assert_array_equal(static.train[relation], snapshots.train[relation])
    clicked = ("user", "clicked", "news")
    assert pairs(static.score, clicked, static) - pairs(snapshots.score, clicked, snapshots) == {
        ("U3", "N6"), ("U1", "N4"),
    }
    assert static.diagnostics["scoring_eval_impressions"] == 2
    assert static.diagnostics["scoring_clicks_outside_node_set"] == 1


def test_e1_random_admits_future_fit_rows_but_excludes_eval_clicks():
    random_graph = build_e1_snapshots([SOURCE[0], EVAL[1]], [SOURCE[1]], CONTENT, protocol="random",
                                     cutoff=None, all_rows=None)
    clicked = ("user", "clicked", "news")
    assert ("U1", "N4") in pairs(random_graph.score, clicked, random_graph)
    assert ("U1", "N5") not in pairs(random_graph.score, clicked, random_graph)
    with pytest.raises(ValueError, match="disjoint"):
        build_e1_snapshots(SOURCE, [SOURCE[0]], CONTENT, protocol="random", cutoff=None, all_rows=None)


def test_training_graph_has_history_only_and_score_graph_adds_pre_cutoff_clicks(snapshots):
    clicked = ("user", "clicked", "news")
    history = {("U1", "N1"), ("U1", "N2"), ("U2", "N2"), ("U3", "N5")}
    assert pairs(snapshots.train, clicked, snapshots) == history
    clicks = {("U1", "N3"), ("U1", "N5"), ("U2", "N3"), ("U2", "N5"), ("U2", "N6")}
    assert pairs(snapshots.score, clicked, snapshots) == history | clicks
    reverse = pairs(snapshots.score, ("news", "clicked_by", "user"), snapshots)
    assert reverse == {(n, u) for u, n in history | clicks}
    # Evaluation-day positives (U3-N6, U1-N4) are never edges.
    assert not {("U3", "N6"), ("U1", "N4")} & pairs(snapshots.score, clicked, snapshots)


def test_evaluation_labels_never_change_the_graph(snapshots):
    flipped = [replace(row, labels=tuple(1 - label for label in row.labels)) for row in EVAL]
    other = build_snapshots(SOURCE, flipped, CONTENT, cutoff=CUTOFF)
    assert other.nodes == snapshots.nodes and other.user_history == snapshots.user_history
    for phase in ("train", "score"):
        for edge_type, edges in getattr(snapshots, phase).items():
            np.testing.assert_array_equal(getattr(other, phase)[edge_type], edges)


def test_r4_follows_history_then_single_click_impressions_and_breaks_on_multi_click(snapshots):
    next_edge = ("news", "co_click_next", "news")
    assert pairs(snapshots.train, next_edge, snapshots) == {("N1", "N2")}
    # U1: N1 N2 | N3 | N5. U2: N2 | (N3, N5 ambiguous) | N6 gives no transition.
    assert pairs(snapshots.score, next_edge, snapshots) == {("N1", "N2"), ("N2", "N3"), ("N3", "N5")}
    assert pairs(snapshots.score, ("news", "co_click_prev", "news"), snapshots) == {
        ("N2", "N1"), ("N3", "N2"), ("N5", "N3")}
    assert snapshots.diagnostics["r4_multi_click_breaks"] == 1


def test_r4_keeps_top_k_successors_with_id_tie_break():
    rows = [behavior(str(i), f"U{i}", 10, history, "N4-0 N6-1")
            for i, history in enumerate(["N1 N2", "N1 N2", "N1 N3", "N1 N5"])]
    snapshots = build_snapshots(rows, EVAL, CONTENT, cutoff=CUTOFF, r4_top_k=2)
    successors = {b for a, b in pairs(snapshots.train, ("news", "co_click_next", "news"), snapshots)
                  if a == "N1"}
    assert successors == {"N2", "N3"}  # N2 has count 2; N3 beats N5 on ID.


def test_content_relations_r2_r3_r5(snapshots):
    assert pairs(snapshots.train, ("news", "mentions", "entity"), snapshots) == {
        ("N1", "Q1"), ("N1", "Q2"), ("N2", "Q2"), ("N3", "Q1"), ("N3", "Q3"), ("N5", "Q3")}
    assert pairs(snapshots.train, ("entity", "co_occurs", "entity"), snapshots) == {
        ("Q1", "Q2"), ("Q2", "Q1"), ("Q1", "Q3"), ("Q3", "Q1")}
    assert pairs(snapshots.train, ("news", "in", "subcategory"), snapshots) == {
        ("N1", "sports::football"), ("N2", "sports::tennis"), ("N3", "news::world"), ("N4", "news::world")}
    assert pairs(snapshots.train, ("subcategory", "sub_of", "category"), snapshots) == {
        ("sports::football", "sports"), ("sports::tennis", "sports"), ("news::world", "news")}
    for edge_type, edges in snapshots.train.items():
        if edge_type[1] not in ("clicked", "clicked_by", "co_click_next", "co_click_prev"):
            np.testing.assert_array_equal(snapshots.score[edge_type], edges)


def test_min_entity_confidence_filters_mentions():
    snapshots = build_snapshots(SOURCE, EVAL, CONTENT, cutoff=CUTOFF, min_entity_confidence=0.85)
    assert pairs(snapshots.train, ("news", "mentions", "entity"), snapshots) == {
        ("N1", "Q1"), ("N1", "Q2"), ("N3", "Q3")}


def test_eval_only_user_has_a_node_and_history_coverage_is_one(snapshots):
    assert snapshots.nodes["user"] == ("U1", "U2", "U3")
    assert snapshots.user_history[snapshots.indices["user"]["U3"]] == (snapshots.indices["news"]["N5"],)
    summary = summarize_snapshots(snapshots, EVAL, "G5")
    assert summary["coverage"]["eval_user_node_rate"] == 1
    assert summary["coverage"]["eval_candidate_node_rate"] == 1
    assert summary["train"]["eval_users_with_edges"] == 2
    assert summary["score"]["edges"]["user__clicked__news"] == 9


def test_news_nodes_come_only_from_rows_in_this_phase():
    content = {**CONTENT, "N9": NewsContent("future", "x", (("Q9", 1.0),))}
    snapshots = build_snapshots(SOURCE, EVAL, content, cutoff=CUTOFF)
    assert "N9" not in snapshots.nodes["news"] and "Q9" not in snapshots.nodes["entity"]


@pytest.mark.parametrize("source, rows, message", [
    ([behavior("9", "U1", 14, "", "N1-1 N2-0")], EVAL, "source row is not before cutoff"),
    (SOURCE, [behavior("9", "U1", 13, "", "N1-1 N2-0", source="dev")], "evaluation row precedes cutoff"),
    (SOURCE, [behavior("9", "U1", 14, "N7", "N1-1 N2-0", source="dev")], "dev/9: news N7 missing"),
])
def test_invalid_inputs_fail_with_location(source, rows, message):
    with pytest.raises(ValueError, match=message):
        build_snapshots(source, rows, CONTENT, cutoff=CUTOFF)


def test_graph_configs_select_their_relations(snapshots):
    expected = {"G0": set(), "G1": {"clicked", "clicked_by"}, "G2": {"co_click_next", "co_click_prev"},
                "G3": {"mentions", "mentioned_in", "co_occurs"}}
    for graph, relations in expected.items():
        assert {e[1] for e in select_edges(snapshots.score, graph)} == relations
    assert set(select_edges(snapshots.score, "G5")) == set(snapshots.score)
    assert active_node_types("G0") == ("news",)
    assert active_node_types("G1") == ("user", "news")
    assert active_node_types("G3") == ("news", "entity")
    assert active_node_types("G5") == ("user", "news", "entity", "subcategory", "category")
    assert "G4" not in GRAPH_CONFIGS
    with pytest.raises(ValueError, match="R6"):
        select_edges(snapshots.score, "G4")


def test_parse_entity_field_merges_duplicates_and_rejects_bad_input():
    text = json.dumps([entity("Q1", 0.3), entity("Q1", 0.7), entity("Q2")])
    assert parse_entity_field(text) == {"Q1": 0.7, "Q2": 1.0}
    assert parse_entity_field("") == {} and parse_entity_field("[]") == {}
    for bad in ("{oops", '{"WikidataId": "Q1"}', json.dumps([{"Confidence": 1.0}]),
                json.dumps([entity("Q1", 1.5)]), json.dumps([entity("Q1", True)])):
        with pytest.raises(ValueError):
            parse_entity_field(bad)


def news_line(news_id, category, subcategory, title_entities, abstract_entities=()):
    return "\t".join((news_id, category, subcategory, f"{news_id} title", "", "url",
                      json.dumps(list(title_entities)), json.dumps(list(abstract_entities)))) + "\n"


def test_read_news_content_unions_files_and_rejects_conflicts(tmp_path):
    first, second = tmp_path / "train.tsv", tmp_path / "dev.tsv"
    first.write_text(news_line("N1", "sports", "football", [entity("Q1", 0.4)], [entity("Q1", 0.9)]),
                     encoding="utf-8")
    second.write_text(news_line("N1", "sports", "football", [entity("Q1", 0.4)], [entity("Q1", 0.9)])
                      + news_line("N2", "", "", []), encoding="utf-8")
    content = read_news_content([first, second])
    assert content["N1"] == NewsContent("sports", "football", (("Q1", 0.9),))
    assert content["N2"] == NewsContent(None, None, ())
    second.write_text(news_line("N1", "sports", "tennis", []), encoding="utf-8")
    with pytest.raises(ValueError, match="dev.tsv:1: conflicting content for N1"):
        read_news_content([first, second])
    second.write_text("N3\tsports\tx\tt\t\turl\t[{bad\t[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="dev.tsv:1: invalid entity JSON"):
        read_news_content([first, second])


def test_read_entity_embeddings_filters_and_checks(tmp_path):
    path = tmp_path / "entity_embedding.vec"
    path.write_text("Q1\t" + "\t".join(["0.5"] * 100) + "\t\nQ2\t" + "\t".join(["1"] * 100) + "\n",
                    encoding="utf-8")
    vectors = read_entity_embeddings([path, path], {"Q1", "Q9"})
    assert set(vectors) == {"Q1"} and vectors["Q1"].shape == (100,) and vectors["Q1"][0] == 0.5
    other = tmp_path / "other.vec"
    other.write_text("Q1\t" + "\t".join(["0.25"] * 100) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="other.vec:1: conflicting vectors for Q1"):
        read_entity_embeddings([path, other], {"Q1"})
    other.write_text("Q1\t0.1\t0.2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="expected an ID and 100 values"):
        read_entity_embeddings([other], {"Q1"})
