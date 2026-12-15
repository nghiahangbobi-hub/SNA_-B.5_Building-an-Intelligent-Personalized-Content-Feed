"""Numerical equivalence, gradients, cache boundaries and end-to-end research variants."""
from dataclasses import replace
import json
from pathlib import Path
import zipfile

import numpy as np
import pytest
import torch

from scripts.research_notebook import safe_extract
from scripts.run_research import validate_main_plan
from scripts.summarize_research import holm
from scripts.summarize_research import summarize
from scripts.freeze_research_plan import freeze
from scripts.run_research import source_identity
from src.models.checkpoints import file_fingerprint
from src.data_loader.mind_reader import read_news
from src.models.fusion_context import FusionContext, raw_news_context
from src.models.llm_cache import LLM_POLICY, last_token_pool, load_llm_cache
from src.models.thg_rec import THGRec, RelationalLayer, GraphTensors
from test_thg_rec import small_model, write_inputs, run_cli
from test_thg_graph import SOURCE, EVAL, CONTENT, CUTOFF
from src.graphs.mind_graph import build_snapshots


def variant(mode):
    base, snapshots, _ = small_model("G5")
    context = FusionContext(snapshots, SOURCE, base.graph.entity_known.numpy()) if mode == "C01" else None
    # Match the common block's initial state after the fixture input RNG draw.
    torch.manual_seed(42)
    baseline = THGRec(base.news_inputs.clone(), None, base.graph, dimension=32, heads=4, layers=2, dropout=0.)
    graph = GraphTensors(snapshots, "G5", history_size=50,
                         entity_vectors={"Q1": np.ones(100,np.float32), "Q2": -np.ones(100,np.float32)})
    torch.manual_seed(42)
    changed = THGRec(base.news_inputs.clone(), None, graph, dimension=32, heads=4, layers=2, dropout=0.,
                     context_mode="mvp" if mode == "C01" else "none", context=context,
                     relation_attention="node" if mode == "C02" else "none")
    return baseline, changed


@pytest.mark.parametrize("mode", ["C01", "C02"])
def test_zero_initialization_matches_reference_and_learns(mode):
    baseline, changed = variant(mode)
    baseline.eval(); changed.eval()
    for name, parameter in baseline.named_parameters():
        torch.testing.assert_close(dict(changed.named_parameters())[name], parameter, rtol=0, atol=0)
    expected, _ = baseline.encode_all("train")
    actual, _ = changed.encode_all("train")
    torch.testing.assert_close(expected, actual, rtol=1e-5, atol=1e-6)
    added = [p for n, p in changed.named_parameters() if n not in dict(baseline.named_parameters())]
    if mode == "C01":
        assert sum(p.numel() for p in added) == 32 * 4
    scores = changed(torch.ones(2, 50, dtype=torch.long), torch.tensor([[1, 2], [2, 3]]),
                     torch.zeros(2, dtype=torch.long))
    scores.square().sum().backward()
    # Last-layer category/entity outputs have no downstream use; their relation
    # parameters may correctly have no gradient. All participating ones must be finite.
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in added)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in added)
    if mode == "C01":
        assert all(p.grad is not None for p in added)


def test_relation_mask_handles_missing_and_isolated_nodes():
    logits = torch.tensor([[1., 9., 3.], [8., 4., 2.], [3., 7., 9.]], requires_grad=True)
    valid = torch.tensor([[True, False, True], [False, True, False], [False,False,False]])
    weights = RelationalLayer.relation_weights(logits, valid)
    torch.testing.assert_close(weights.sum(1), torch.tensor([2., 1., 0.]))
    assert weights[0,1] == 0 and weights[1,1] == 1 and not weights[2].any()
    weights.square().sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_context_deduplicates_edges_and_ignores_evaluation_labels():
    snapshots = build_snapshots(SOURCE, EVAL, CONTENT, cutoff=CUTOFF)
    changed = build_snapshots(SOURCE, [replace(r, labels=tuple(1-y for y in r.labels)) for r in EVAL], CONTENT, cutoff=CUTOFF)
    known = np.ones(len(snapshots.nodes['entity']), dtype=bool)
    np.testing.assert_array_equal(raw_news_context(snapshots, "score", known), raw_news_context(changed, "score", known))
    before = raw_news_context(snapshots, "train", known)
    key = ("user", "clicked", "news")
    snapshots.train[key] = np.concatenate((snapshots.train[key], snapshots.train[key]), axis=1)
    np.testing.assert_array_equal(before, raw_news_context(snapshots, "train", known))


@pytest.mark.parametrize("mask,expected", [
    ([[0,1,1],[1,1,1]], [2,2]), ([[1,1,0],[1,0,0]], [1,0])])
def test_last_token_pool_supports_both_padding_sides(mask, expected):
    hidden = torch.arange(12).reshape(2,3,2).float()
    result = last_token_pool(hidden, torch.tensor(mask))
    torch.testing.assert_close(result, hidden[torch.arange(2), torch.tensor(expected)])


def test_last_token_pool_rejects_empty_sequences():
    with pytest.raises(ValueError, match="mask"):
        last_token_pool(torch.zeros(1,3,2), torch.zeros(1,3))


def llm_fixture(tmp_path):
    inputs = write_inputs(tmp_path / "inputs")
    path = inputs["cache"] / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest["embedding_policy"] = LLM_POLICY
    path.write_text(json.dumps(manifest), "utf-8")
    return inputs, manifest


def test_llm_cache_checks_content_policy_completeness_and_bytes(tmp_path):
    inputs, manifest = llm_fixture(tmp_path)
    news = read_news([inputs["news"]])
    store, _ = load_llm_cache(inputs["cache"], news, data_kind="synthetic")
    assert len(store.indices) == 4
    for key, value, message in [("status", "partial", "incomplete"),
                                 ("encoded_news", 3, "count"),
                                 ("content_sha256", "changed", "content"),
                                 ("embedding_policy", {}, "policy")]:
        changed = dict(manifest, **{key:value})
        (inputs["cache"] / "manifest.json").write_text(json.dumps(changed))
        with pytest.raises(ValueError, match=message):
            load_llm_cache(inputs["cache"], news, data_kind="synthetic")
    (inputs["cache"] / "manifest.json").write_text(json.dumps(manifest))
    with (inputs["cache"] / "embeddings.npy").open("ab") as handle:handle.write(b"tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_llm_cache(inputs["cache"], news, data_kind="synthetic")


def test_synthetic_llm_cache_rejected_for_real_data(tmp_path):
    inputs, manifest = llm_fixture(tmp_path)
    manifest["data_kind"] = "MIND-small"
    (inputs["cache"] / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="fixture"):
        load_llm_cache(inputs["cache"], read_news([inputs["news"]]), data_kind="MIND-small")


@pytest.mark.parametrize("mode", ["C01", "C02", "L01"])
def test_variant_cli_trains_exports_and_reloads_checkpoint(tmp_path, mode):
    inputs = llm_fixture(tmp_path)[0] if mode == "L01" else write_inputs(tmp_path / "inputs")
    extra = {"C01":["--fusion-context","mvp"], "C02":["--relation-attention","node"], "L01":["--encoder","llm"]}[mode]
    output = tmp_path / "fit"
    result = run_cli(inputs, output, "--graph", "G5", "--split", "validation", "--epochs", "1",
                     "--embedding-cache", str(inputs["cache"]), *extra)
    assert result.returncode == 0, result.stderr
    assert (output / "checkpoints/best.pt").is_file()
    assert (output / "checkpoints/last.pt").is_file()
    config = json.loads((output / "model_provenance.json").read_text())["model_config"]
    assert config["chosen_epoch"] == 1
    assert config["fusion_context"] == ("mvp" if mode == "C01" else "none")
    assert config["relation_attention"] == ("node" if mode == "C02" else "none")


def test_main_rejects_unfrozen_or_changed_contract():
    receipt = {"source_identity":"source", "data_identity":"data", "cache_reference":{"identity_hash":"cache"}}
    plan = {"status":"FROZEN", "methods":["G5","C01","C02","L01"], "seeds":[0,1,2],
            "source_identity":"source", "data_identity":"data", "cache_identities":{"C02":"cache"}, "epochs":9}
    assert validate_main_plan(plan, receipt, "C02", 1) == 9
    for key, value in [("status","DRAFT"),("source_identity","other"),("data_identity","other"),("cache_identities",{})]:
        with pytest.raises(ValueError): validate_main_plan(dict(plan, **{key:value}), receipt, "C02", 1)


def test_archive_traversal_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:bundle.writestr("../escape", "bad")
    with pytest.raises(ValueError, match="unsafe"):
        safe_extract(archive, tmp_path / "destination")
    assert not (tmp_path / "escape").exists()


def test_holm_preserves_original_comparison_order():
    assert holm([.04,.001,.03]) == pytest.approx([.06,.003,.06])


def test_summary_keeps_four_methods_and_requires_balanced_unchanged_artifacts(tmp_path):
    # Artificial metrics here test the collector contract, not scientific outcomes.
    ids = {"G5":"g5-reference-pt-v1", "C01":"c01-mvp-pt-v1",
           "C02":"c02-node-relation-pt-v1", "L01":"l01-qwen-frozen384-pt-v1"}
    paths = []
    for method, configuration_id in ids.items():
        for seed in (0,1,2):
            directory = tmp_path / f"{method}_{seed}"
            fit = directory / "fit"
            (fit / "metrics").mkdir(parents=True)
            provenance = {"seed":seed, "model_config":{"graph":"G5", "encoder":"llm" if method == "L01" else "plm",
                           "epochs":9, "chosen_epoch":9, "configuration_id":configuration_id}}
            (fit / "model_provenance.json").write_text(json.dumps(provenance))
            (fit / "metrics/manifest.json").write_text(json.dumps({"status":"completed", "split":"test"}))
            (fit / "metrics/overall.csv").write_text("metric,mean\nauc,0.5\nmrr,0.3\nndcg@5,0.4\nndcg@10,0.4\n")
            (fit / "candidate_scores.csv").write_text('source,impression_id,candidate_ids,scores\ndev,1,"[""A"", ""B""]","[1, 0]"\n')
            receipt = {"status":"COMPLETED", "stage":"main", "method":method,"seed":seed,
                       "source_identity":"same", "data_identity":"same", "main_plan_sha256":"same",
                       "artifact_sha256":{p.relative_to(fit).as_posix():file_fingerprint(p) for p in fit.rglob('*') if p.is_file()}}
            (directory / "execution.json").write_text(json.dumps(receipt))
            paths.append(directory)
    result = summarize(paths)
    assert [r['method'] for r in result['summary']] == list(ids)
    assert len(result['comparisons']) == 3 and result['impressions'] == 1
    with pytest.raises(ValueError, match="exactly four"):
        summarize(paths[:-1])
    with (paths[-1] / "fit/candidate_scores.csv").open("a") as f:f.write("tampered")
    with pytest.raises(ValueError, match="checksum"):
        summarize(paths)


def test_freeze_checks_pilot_budget_and_retains_all_methods(tmp_path):
    pilots = []
    for method in ("G5", "C01", "C02", "L01"):
        directory = tmp_path / method
        fit = directory / "fit"
        fit.mkdir(parents=True)
        (fit / "epoch_log.json").write_text(json.dumps([{"epoch":i, "validation":{"ndcg@10":.4}} for i in (1,2,3)]))
        (fit / "run_contract.json").write_text(json.dumps({"model":{"split":"validation"}}))
        receipt = {"status":"COMPLETED","stage":"pilot","method":method,"seed":0,
                   "seconds":3600,"data_identity":"data","source_identity":source_identity(),
                   "cache_reference":{"identity_hash":"cache"},
                   "artifact_sha256":{p.name:file_fingerprint(p) for p in fit.iterdir()}}
        (directory / "execution.json").write_text(json.dumps(receipt))
        pilots.append(directory)
    plan = freeze(pilots,reviewer="fixture",available_hours=90)
    assert plan['methods'] == ["G5","C01","C02","L01"] and plan['epochs'] == 9
    assert plan['estimated_main_gpu_hours'] == pytest.approx(48.6)
    with pytest.raises(ValueError, match="exceeds"):
        freeze(pilots,reviewer="fixture",available_hours=10)
