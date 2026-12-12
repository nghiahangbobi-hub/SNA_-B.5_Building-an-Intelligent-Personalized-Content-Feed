"""THG-Rec model, training and E3 CLI on synthetic MIND-shaped data (torch CPU)."""

import csv
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.baselines.b4_semantic_plm import CACHE_POLICY_KEYS, CONTENT_POLICY, content_sha256, file_sha256
from src.data_loader.mind_reader import read_news
from src.models.thg_rec import (
    GraphTensors, SparseOperator, THGRec, history_mean, mean_adjacency, score_rows, train_epoch,
    training_examples,
)
# tests/ is not a package; pytest puts it on sys.path. Importing through `tests.` breaks when
# site-packages ships its own `tests` package (Kaggle image).
from test_thg_graph import CUTOFF, EVAL, SOURCE, CONTENT, news_line, entity
from src.graphs.mind_graph import GRAPH_CONFIGS, build_snapshots

GRAPHS = ("G0", "G1", "G2", "G3", "G5")


def test_mean_adjacency_averages_sources_per_destination():
    edges = np.array([[0, 1, 2, 0], [0, 0, 0, 1]])  # 3 sources into node 0, 1 into node 1
    matrix = mean_adjacency(edges, 3, 3).to_dense()
    torch.testing.assert_close(matrix, torch.tensor([[1 / 3, 1 / 3, 1 / 3], [1, 0, 0], [0, 0, 0]]))
    assert mean_adjacency(np.zeros((2, 0), dtype=np.int64), 2, 2).to_dense().abs().sum() == 0
    history = history_mean([(0, 1, 2), (), (2, 2)], 3, history_size=2).to_dense()
    torch.testing.assert_close(history, torch.tensor([[0, 0.5, 0.5], [0, 0, 0], [0, 0, 1.0]]))


def test_sparse_operator_matches_dense_values_and_gradients():
    edges = np.array([[0, 1, 2, 0, 2], [0, 0, 0, 1, 3]])
    operator = SparseOperator(mean_adjacency(edges, 3, 4))
    dense = operator.to_dense()
    x = torch.randn(3, 5, dtype=torch.float32, requires_grad=True)
    y = x.detach().clone().requires_grad_(True)
    weights = torch.randn(4, 5)
    (operator(x) * weights).sum().backward()
    (dense @ y * weights).sum().backward()
    torch.testing.assert_close(operator(x), dense @ x)
    torch.testing.assert_close(x.grad, y.grad)
    empty = SparseOperator(mean_adjacency(np.zeros((2, 0), dtype=np.int64), 3, 2))
    assert empty(x).abs().sum() == 0 and empty.nnz == 0
    with pytest.raises(ValueError, match="cannot multiply"):
        operator(torch.zeros(4, 5))


def small_model(graph_name, *, seed=0, glove=False):
    torch.manual_seed(seed)
    snapshots = build_snapshots(SOURCE, EVAL, CONTENT, cutoff=CUTOFF)
    count = len(snapshots.nodes["news"])
    vectors = {"Q1": np.ones(100, dtype=np.float32), "Q2": -np.ones(100, dtype=np.float32)}  # Q3 missing
    graph = None
    if graph_name != "G0":
        graph = GraphTensors(snapshots, graph_name, history_size=50, entity_vectors=vectors)
    if glove:
        inputs = torch.randint(1, 5, (count + 1, 4))
        inputs[0] = 0
        weights = torch.randn(5, 300)
    else:
        inputs, weights = torch.randn(count + 1, 384), None
        inputs[0] = 0
    model = THGRec(inputs, weights, graph, dimension=32, heads=4, layers=2, dropout=0.0)
    news_index = {n: i for i, n in enumerate(snapshots.nodes["news"], 1)}
    return model, snapshots, news_index


@pytest.mark.parametrize("graph_name", GRAPHS)
def test_forward_backward_and_scoring_for_every_graph(graph_name):
    model, snapshots, news_index = small_model(graph_name)
    users = snapshots.indices["user"]
    examples, skipped = training_examples(SOURCE, news_index, users, 50)
    assert len(examples) == 5 and skipped == 0
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss = train_epoch(model, examples, optimizer, np.random.default_rng(0), batch_size=2,
                       negative_ratio=4, device="cpu")
    assert np.isfinite(loss)
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    scores = score_rows(model, EVAL, news_index, users, history_size=50, device="cpu")
    assert [len(s) for s in scores] == [2, 2] and all(np.isfinite(s).all() for s in scores)
    assert (model.user_gate is not None) == (graph_name in ("G1", "G5"))
    if graph_name in ("G3", "G5"):
        assert model.missing_entity.grad is not None  # Q3 has no TransE vector


def test_graph_changes_news_vectors_and_score_snapshot_differs_from_train():
    model, _, _ = small_model("G1")
    model.eval()
    with torch.no_grad():
        text = model.text_vectors(torch.arange(len(model.news_inputs)))
        trained, _ = model.encode_all("train")
        scored, user_states = model.encode_all("score")
    assert not torch.allclose(trained[1:], text[1:])
    assert not torch.allclose(trained, scored)  # click edges only exist in the score snapshot
    assert user_states.shape == (3, 32)


def test_training_reduces_loss_on_a_fixed_toy_problem():
    model, snapshots, news_index = small_model("G5", seed=1)
    examples, _ = training_examples(SOURCE, news_index, snapshots.indices["user"], 50)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    rng = np.random.default_rng(0)
    losses = [train_epoch(model, examples, optimizer, rng, batch_size=5, negative_ratio=4, device="cpu")
              for _ in range(30)]
    assert losses[-1] < 0.5 * losses[0]


def test_glove_is_g0_only_and_dimension_must_split_into_heads():
    small_model("G0", glove=True)
    with pytest.raises(ValueError, match="only supported for G0"):
        small_model("G1", glove=True)
    with pytest.raises(ValueError, match="divisible"):
        THGRec(torch.zeros(2, 384), None, None, dimension=30, heads=4, layers=1, dropout=0.0)


def test_training_examples_skip_empty_history_like_b6():
    model, snapshots, news_index = small_model("G0")
    rows = [*SOURCE, replace(SOURCE[0], impression_id="x", history_ids=())]
    examples, skipped = training_examples(rows, news_index, snapshots.indices["user"], 50)
    assert len(examples) == 5 and skipped == 1


# ---------- CLI end to end ----------

NEWS = [("A", "sports", "football", [entity("Q1"), entity("Q2", 0.9)]),
        ("B", "travel", "travel", [entity("Q2")]),
        ("C", "sports", "tennis", [entity("Q3")]),
        ("D", "news", "world", [])]


def write_inputs(root: Path):
    root.mkdir()
    train, dev, news = root / "train.tsv", root / "dev.tsv", root / "news.tsv"
    lines = []
    for i in range(36):
        day = 9 + i % 6
        candidates = "A-1 B-0 C-1 D-0" if i % 3 else "A-0 B-1 C-0 D-1"
        history = ("A B", "C", "")[i % 3]
        lines.append(f"{i}\tU{i % 4}\t11/{day}/2019 0{1 + i % 8}:00:00 PM\t{history}\t{candidates}\n")
    train.write_text("".join(lines), encoding="utf-8")
    dev.write_text("100\tU0\t11/15/2019 12:00:00 PM\tA B\tB-1 D-0 A-0\n"
                   "101\tU-new\t11/15/2019 12:00:00 PM\tC\tA-1 D-0 B-0 C-0\n"
                   "102\tU-empty\t11/15/2019 01:00:00 PM\t\tA-0 C-1\n", encoding="utf-8")
    news.write_text("".join(news_line(*item) for item in NEWS), encoding="utf-8")
    vectors = root / "entity_embedding.vec"
    vectors.write_text("".join(f"{q}\t" + "\t".join([str(v)] * 100) + "\t\n" for q, v in (("Q1", 0.1), ("Q2", -0.2))),
                       encoding="utf-8")
    cache = root / "cache"
    cache.mkdir()
    np.save(cache / "embeddings.npy", np.eye(4, 384, dtype=np.float32), allow_pickle=False)
    (cache / "news_ids.json").write_text(json.dumps(["A", "B", "C", "D"]), encoding="utf-8")
    manifest = {
        "format_version": 1, "status": "completed", "data_kind": "synthetic",
        "backend": "synthetic_fixture", "news_count": 4, "encoded_news": 4,
        "embedding_policy": {k: CONTENT_POLICY[k] for k in CACHE_POLICY_KEYS},
        "content_sha256": content_sha256(read_news([news])),
        "files": {name: file_sha256(cache / name) for name in ("embeddings.npy", "news_ids.json")},
    }
    (cache / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    glove = root / "glove.txt"
    glove.write_text("".join(f"{w}" + f" {0.1 * (i + 1)}" * 300 + "\n"
                             for i, w in enumerate(("a", "b", "c", "title"))), encoding="utf-8")
    return dict(train=train, dev=dev, news=news, vectors=vectors, cache=cache, glove=glove)


def run_cli(inputs, output, *extra):
    command = [sys.executable, "-m", "scripts.run_thg_rec", "--output-dir", str(output),
               "--train-behaviors", str(inputs["train"]), "--dev-behaviors", str(inputs["dev"]),
               "--news", str(inputs["news"]), "--entity-embeddings", str(inputs["vectors"]),
               "--data-kind", "synthetic", "--dimension", "32", "--heads", "4", "--batch-size", "8",
               "--learning-rate", "0.01", *extra]
    return subprocess.run(command, capture_output=True, text=True)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    return write_inputs(tmp_path_factory.mktemp("thg") / "inputs")


@pytest.mark.parametrize("graph, split, encoder", [
    ("G0", "validation", "plm"), ("G0", "test", "glove"), ("G1", "test", "plm"),
    ("G2", "validation", "plm"), ("G3", "test", "plm"), ("G5", "validation", "plm"),
])
def test_cli_writes_scores_provenance_and_shared_metrics(inputs, tmp_path, graph, split, encoder):
    output = tmp_path / "run"
    extra = ["--embedding-cache", str(inputs["cache"])] if encoder == "plm" else ["--glove", str(inputs["glove"])]
    process = run_cli(inputs, output, "--graph", graph, "--split", split, "--encoder", encoder,
                      "--epochs", "3", *extra)
    assert process.returncode == 0, process.stderr
    with (output / "candidate_scores.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = 3 if split == "test" else 6
    assert len(rows) == expected
    assert all(len(json.loads(r["scores"])) == len(json.loads(r["candidate_ids"])) for r in rows)
    provenance = json.loads((output / "model_provenance.json").read_text(encoding="utf-8"))
    config = provenance["model_config"]
    assert provenance["model"] == f"THG-Rec_{graph}_{encoder}" and config["graph"] == graph
    log = json.loads((output / "epoch_log.json").read_text(encoding="utf-8"))
    assert [e["epoch"] for e in log] == [1, 2, 3]
    if split == "validation":
        best = max(log, key=lambda e: e["validation"]["ndcg@10"])["epoch"]
        assert config["chosen_epoch"] == best and config["epoch_selection"] == "best_validation_ndcg@10"
    else:
        assert config["chosen_epoch"] == 3 and all("validation" not in e for e in log)
    summary = json.loads((output / "graph_summary.json").read_text(encoding="utf-8"))
    assert summary["coverage"]["eval_user_node_rate"] == 1
    manifest = json.loads((output / "metrics/manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "completed" and manifest["split"] == split
    assert manifest["source_end"] == ("2019-11-14T00:00:00" if split == "validation" else "2019-11-15T00:00:00")





@pytest.mark.parametrize("graph,protocol", [
    ("G1", "gts_static"), ("G1", "random"),
    ("G5_without_R1", "gts_clean"), ("G5_without_R3", "gts_clean"), ("G5_without_R4", "gts_clean"),
    ("G5_without_R2_R5", "gts_clean"),
])
def test_e1_and_e4_cli(inputs, tmp_path, graph, protocol):
    output = tmp_path / "run"
    process = run_cli(inputs, output, "--graph", graph, "--split", "test", "--epochs", "1",
                      "--protocol", protocol, "--embedding-cache", str(inputs["cache"]))
    assert process.returncode == 0, process.stderr
    manifest = json.loads((output / "metrics/manifest.json").read_text(encoding="utf-8"))
    summary = json.loads((output / "graph_summary.json").read_text(encoding="utf-8"))
    assert manifest["protocol"] == protocol
    if protocol == "random":
        assert manifest["split_stats"]["impressions"] == 5
        assert summary["cutoff"] is None
        assert not manifest["model_declaration"]["model_config"]["e1"]["evaluation_labels_in_scoring"]
    elif protocol == "gts_static":
        assert manifest["intentional_leakage"]
        assert summary["diagnostics"]["scoring_eval_impressions"] == 3
        clean_output = output / "paired_clean"
        clean_manifest = json.loads((clean_output / "metrics/manifest.json").read_text(encoding="utf-8"))
        clean_summary = json.loads((clean_output / "graph_summary.json").read_text(encoding="utf-8"))
        assert clean_manifest["protocol"] == "gts_clean"
        assert clean_summary["train"] == summary["train"]
        assert clean_summary["score"]["edges"] != summary["score"]["edges"]
    else:
        removed = set(graph.split("_without_", 1)[1].split("_"))
        assert set(summary["relations"]) == set(GRAPH_CONFIGS["G5"]) - removed
        if "R2" in removed:
            assert "entity" not in summary["nodes"]


def test_cli_is_repeatable_for_a_seed(inputs, tmp_path):
    scores = []
    for name in ("a", "b"):
        process = run_cli(inputs, tmp_path / name, "--graph", "G5", "--split", "test", "--epochs", "2",
                          "--embedding-cache", str(inputs["cache"]))
        assert process.returncode == 0, process.stderr
        scores.append((tmp_path / name / "candidate_scores.csv").read_text(encoding="utf-8"))
    assert scores[0] == scores[1]


@pytest.mark.parametrize("extra, message", [
    (["--graph", "G1", "--encoder", "glove", "--glove", "missing.txt"], "only supported for G0"),
    (["--graph", "G4"], "invalid choice"),
    (["--graph", "G1"], "requires --embedding-cache"),
])
def test_cli_rejects_invalid_configurations(inputs, tmp_path, extra, message):
    process = run_cli(inputs, tmp_path / "run", "--split", "validation", *extra)
    assert process.returncode != 0 and message in process.stderr
    assert not (tmp_path / "run").exists()


def test_cli_requires_transe_files_for_entity_graphs(inputs, tmp_path):
    process = run_cli(inputs, tmp_path / "run", "--split", "validation", "--graph", "G3",
                      "--embedding-cache", str(inputs["cache"]), "--entity-embeddings", "nope.vec")
    assert process.returncode != 0 and "needs TransE files" in process.stderr


def test_summarize_e3_runs(inputs, tmp_path):
    runs = []
    for seed in ("0", "1"):
        output = tmp_path / f"G1-s{seed}"
        process = run_cli(inputs, output, "--graph", "G1", "--split", "test", "--epochs", "1",
                          "--seed", seed, "--embedding-cache", str(inputs["cache"]))
        assert process.returncode == 0, process.stderr
        runs.append(str(output))
    process = subprocess.run([sys.executable, "-m", "scripts.summarize_thg", *runs,
                              "--output-dir", str(tmp_path / "e3")], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    with (tmp_path / "e3/summary.csv").open(encoding="utf-8", newline="") as handle:
        summary = list(csv.DictReader(handle))
    assert len(summary) == 1 and summary[0]["seeds"] == "0 1" and summary[0]["graph"] == "G1"
    assert "| test | G1 | plm | 0 1 |" in (tmp_path / "e3/summary.md").read_text(encoding="utf-8")


def test_build_graph_snapshots_cli(inputs, tmp_path):
    output = tmp_path / "graph_summary.json"
    process = subprocess.run([sys.executable, "-m", "scripts.build_graph_snapshots", "--output", str(output),
                              "--train-behaviors", str(inputs["train"]), "--dev-behaviors", str(inputs["dev"]),
                              "--news", str(inputs["news"])], capture_output=True, text=True)
    assert process.returncode == 0, process.stderr
    summary = json.loads(output.read_text(encoding="utf-8"))
    test = summary["splits"]["test"]
    assert test["coverage"]["eval_user_node_rate"] == 1 and test["coverage"]["eval_candidate_node_rate"] == 1
    assert set(test["graphs"]) == {"G1", "G2", "G3", "G5"}
    # U-new only exists on the test day; its History still gives it an R1 edge.
    assert test["graphs"]["G1"]["train"]["eval_users_with_edges"] == 2

@pytest.mark.parametrize("split", ["validation", "test"])
def test_paired_history_export(inputs, tmp_path, split):
    output = tmp_path / "paired"
    process = run_cli(inputs, output, "--graph", "G0", "--paired-history", "--split", split,
                      "--epochs", "2", "--embedding-cache", str(inputs["cache"]))
    assert process.returncode == 0, process.stderr
    updated = output / "updated_history"
    original, changed = [
        json.loads((path / "model_provenance.json").read_text())["model_config"]
        for path in (output, updated)
    ]
    assert original["chosen_epoch"] == changed["chosen_epoch"]
    with (updated / "affected.csv").open() as f:
        affected = {row["impression_id"] for row in csv.DictReader(f)}
    with (output / "candidate_scores.csv").open() as a, (updated / "candidate_scores.csv").open() as b:
        for old, new in zip(csv.DictReader(a), csv.DictReader(b), strict=True):
            assert old["impression_id"] == new["impression_id"]
            assert old["candidate_ids"] == new["candidate_ids"]
            if old["impression_id"] not in affected:
                assert old["scores"] == new["scores"]

def test_updated_history_cutoff_order_and_limit():
    from scripts.run_thg_rec import updated_profiles

    rows, affected = updated_profiles(list(reversed(SOURCE)), EVAL, CUTOFF, 3)
    assert rows[0] == EVAL[0]
    assert rows[1].history_ids == ("N2", "N3", "N5")
    assert affected == [EVAL[1].key]
    with pytest.raises(ValueError, match="cutoff"):
        updated_profiles([*SOURCE, EVAL[0]], EVAL, CUTOFF, 3)
