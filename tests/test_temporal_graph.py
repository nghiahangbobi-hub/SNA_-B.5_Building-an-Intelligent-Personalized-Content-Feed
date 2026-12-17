"""T01 prefix isolation, incremental equivalence, cache integrity and CLI export."""
from dataclasses import replace
from datetime import datetime
import json

import numpy as np
import pytest
import torch

from src.graphs.mind_graph import build_snapshots, _build_snapshots
from src.graphs.temporal_graph import DYNAMIC, HourlyGraphSchedule, hour_start
from src.models.thg_rec import GraphTensors, mean_adjacency, edge_key, THGRec
from src.models.run_provenance import read_model_config
from test_thg_graph import SOURCE, EVAL, CONTENT, CUTOFF, behavior
from test_thg_rec import write_inputs, run_cli


def setup(mode="hourly", rows=SOURCE, evaluation=EVAL, cache=None):
    snapshots = build_snapshots(rows, evaluation, CONTENT, cutoff=CUTOFF)
    graph = GraphTensors(snapshots, "G5", history_size=50, entity_vectors={})
    schedule = HourlyGraphSchedule(snapshots, rows, mode=mode, cache_dir=cache)
    return snapshots, graph, schedule


def test_incremental_prefixes_match_independent_full_rebuild():
    snapshots, _, schedule = setup()
    for hour, edges, used in schedule._prefixes():
        prefix = [r for r in SOURCE if r.timestamp < hour]
        rebuilt = _build_snapshots(SOURCE, EVAL, CONTENT, cutoff=CUTOFF, click_rows=prefix,
                                  r4_top_k=10, min_entity_confidence=0.)
        assert used == len(prefix)
        for edge in DYNAMIC:
            np.testing.assert_array_equal(edges[edge], rebuilt.score[edge])
        assert rebuilt.nodes == snapshots.nodes


def test_current_hour_and_future_labels_cannot_affect_prefix():
    rows = [behavior("a", "U1", 10, "N1", "N2-1 N3-0", hour=0),
            behavior("b", "U1", 10, "N1", "N3-1 N4-0", hour=1),
            behavior("c", "U1", 10, "N1", "N5-1 N6-0", hour=2)]
    changed = [r if r.timestamp.hour == 0 else replace(r, labels=tuple(1-y for y in r.labels)) for r in rows]
    a = list(setup(rows=rows)[2]._prefixes())
    b = list(setup(rows=changed)[2]._prefixes())
    # Hour1 may use hour0 only; both hour1 and hour2 labels are absent.
    for edge in DYNAMIC:
        np.testing.assert_array_equal(a[1][1][edge], b[1][1][edge])
    assert a[1][2] == 1
    assert any(not np.array_equal(a[2][1][k], b[2][1][k]) for k in DYNAMIC)


def test_evaluation_label_flip_preserves_all_training_snapshots():
    a = list(setup()[2]._prefixes())
    flipped = [replace(r, labels=tuple(1-y for y in r.labels)) for r in EVAL]
    b = list(setup(evaluation=flipped)[2]._prefixes())
    for before, after in zip(a, b, strict=True):
        for edge in DYNAMIC:
            np.testing.assert_array_equal(before[1][edge], after[1][edge])


def test_same_hour_events_are_all_excluded_and_multiclick_break_matches_reference():
    rows = [replace(r, timestamp=datetime(2019, 11, 10, 12)) for r in SOURCE[:3]]
    rows.append(replace(SOURCE[3], timestamp=datetime(2019, 11, 10, 13)))
    _, _, schedule = setup(rows=rows)
    results = list(schedule._prefixes())
    assert [r[2] for r in results] == [0, 3]
    reference = _build_snapshots(rows, EVAL, CONTENT, cutoff=CUTOFF, click_rows=rows[:3],
                                r4_top_k=10, min_entity_confidence=0.)
    for edge in DYNAMIC:
        np.testing.assert_array_equal(results[1][1][edge], reference.score[edge])


def test_sparse_disk_cache_matches_dense_and_keeps_static_and_scoring_operators(tmp_path):
    _, graph, schedule = setup(cache=tmp_path / "cache")
    static = {k: op for k, op in graph.adjacency["train"].items() if k not in {edge_key(e) for e in DYNAMIC}}
    scoring = dict(graph.adjacency["score"])
    schedule.prepare(graph)
    for hour, edges, _ in schedule._prefixes():
        schedule.activate(graph, hour, "cpu")
        for edge in DYNAMIC:
            expected = mean_adjacency(edges[edge], graph.counts[edge[0]], graph.counts[edge[2]]).to_dense()
            torch.testing.assert_close(graph.adjacency["train"][edge_key(edge)].to_dense(), expected)
        assert all(graph.adjacency["train"][k] is op for k, op in static.items())
        assert all(graph.adjacency["score"][k] is op for k, op in scoring.items())
    c = schedule.contract()
    assert c["bucket_hours"] == 1 and c["mode"] == "hourly"
    assert all(r["max_event_time"] is None or r["max_event_time"] < r["event_cutoff"] for r in c["snapshots"])


def test_cache_tamper_is_rejected(tmp_path):
    _, graph, schedule = setup(cache=tmp_path / "cache")
    schedule.prepare(graph)
    path = schedule.cache_dir / schedule.records[0]["cache_file"]
    with path.open("ab") as f:
        f.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        schedule.activate(graph, schedule.hours[0], "cpu")


def test_hourly_control_has_same_examples_order_rng_and_no_extra_parameters(tmp_path):
    models, schedules = [], []
    for mode in ("history_hourly", "hourly"):
        snapshots, graph, schedule = setup(mode=mode, cache=tmp_path / mode)
        schedule.prepare(graph)
        torch.manual_seed(0)
        inputs = torch.randn(len(snapshots.nodes["news"]) + 1, 384)
        model = THGRec(inputs, None, graph, dimension=32, heads=4, layers=2, dropout=0.)
        models.append(model)
        schedules.append(schedule)
    assert list(models[0].state_dict()) == list(models[1].state_dict())
    for a, b in zip(models[0].parameters(), models[1].parameters(), strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert schedules[0].examples == schedules[1].examples
    states = []
    for model, schedule in zip(models, schedules, strict=True):
        rng = np.random.default_rng(0)
        loss = schedule.train_epoch(model, torch.optim.Adam(model.parameters(), lr=.001), rng,
                                    batch_size=2, negative_ratio=4, device="cpu")
        assert np.isfinite(loss)
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
        states.append(rng.bit_generator.state)
    assert states[0] == states[1]
    assert not list((tmp_path / "history_hourly").glob("*.npz"))


def test_rejects_cutoff_overlap_and_unsupported_config(tmp_path):
    snapshots, _, _ = setup()
    with pytest.raises(ValueError, match="strictly before"):
        HourlyGraphSchedule(snapshots, [*SOURCE, EVAL[0]], mode="hourly")
    with pytest.raises(ValueError, match="duplicate"):
        HourlyGraphSchedule(snapshots, [*SOURCE, SOURCE[0]], mode="hourly")
    config = tmp_path / "bad.yaml"
    config.write_text("format_version: 1\nconfiguration_id: bad\ndefaults:\n  graph_schedule: hourly\n  fusion_context: mvp\n")
    with pytest.raises(ValueError, match="baseline G5"):
        read_model_config(config)


@pytest.mark.parametrize("mode", ["hourly", "history_hourly"])
def test_cli_temporal_train_checkpoint_and_evaluator(tmp_path, mode):
    inputs = write_inputs(tmp_path / "inputs")
    output = tmp_path / "fit"
    result = run_cli(inputs, output, "--graph", "G5", "--split", "validation", "--epochs", "1",
                     "--graph-schedule", mode, "--embedding-cache", str(inputs["cache"]))
    assert result.returncode == 0, result.stderr
    contract = json.loads((output / "run_contract.json").read_text())
    assert contract["graph_schedule"]["mode"] == mode
    assert contract["model"]["split"] == "validation" and contract["model"]["protocol"] == "gts_clean"
    assert (output / "temporal_schedule.json").is_file()
    manifest = json.loads((output / "metrics/manifest.json").read_text())
    assert manifest["status"] == "completed" and manifest["split"] == "validation"
    for kind in ("best", "last"):
        cp = torch.load(output / f"checkpoints/{kind}.pt", map_location="cpu", weights_only=True)
        assert cp["contract"] == contract and cp["epoch"] == 1


def test_config_only_changes_schedule_and_declares_new_ids():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    baseline = read_model_config(root / "configs/g5_reference.yaml")[0]
    for name, mode in (("t01_hourly", "hourly"), ("t00_history_hourly", "history_hourly")):
        config, identifier, _ = read_model_config(root / f"configs/{name}.yaml")
        assert config == dict(baseline, relation_attention="none", graph_schedule=mode)
        assert identifier.startswith(name.split("_")[0] + "-")
