"""Train and score THG-Rec on MIND-small for E3, E4, or E1.

Clean GTS selects the epoch on 14/11 validation and scores 15/11 after fixed-epoch training.
E1 takes the random impression split or compares clean and deliberately leaky score snapshots
with the same trained model.
"""

from collections import defaultdict
from dataclasses import replace

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch

from src.models.checkpoints import CheckpointStore, file_fingerprint, graph_fingerprint, json_fingerprint
from src.models.fusion_context import CONTEXT_MODES, FusionContext
from src.models.run_provenance import BASE_COMMIT, read_model_config, verify_cache_reference
from src.models.llm_cache import load_llm_cache

from scripts.evaluate_predictions import evaluate_external
from scripts.neural_e1 import E1_PROTOCOLS, e1_config, evaluate_neural_e1, experiment_rows
from scripts.run_baselines import fingerprint
from src.baselines.b4_semantic_plm import EmbeddingStore, load_content_config
from src.baselines.b6_nrms_glove import glove_inputs
from src.data_loader.mind_reader import read_news
from src.graphs.mind_graph import (
    GRAPH_CONFIGS, active_node_types, build_e1_snapshots, build_snapshots, read_entity_embeddings, read_news_content,
    summarize_snapshots,
)
from src.models.thg_rec import (
    GraphTensors, THGRec, mean_metrics, score_rows, train_epoch, training_examples,
)

GLOVE_TITLE_LENGTH = 30
SOURCE_FILES = ("src/graphs/mind_graph.py", "src/models/thg_rec.py", "scripts/run_thg_rec.py",
                "src/baselines/b6_nrms_glove.py", "src/baselines/b4_semantic_plm.py",
                "src/models/checkpoints.py", "src/models/fusion_context.py", "src/models/run_provenance.py",
                "src/models/llm_cache.py")


def text_inputs(args, news_ids, source_rows):
    """Model text inputs aligned to graph news nodes; row 0 pads histories."""
    news = read_news(args.news)
    if args.encoder in ("plm", "llm"):
        if args.encoder == "llm":
            store, manifest = load_llm_cache(args.embedding_cache, news, data_kind=args.data_kind)
        else:
            store, manifest = EmbeddingStore.load(args.embedding_cache, news,
                                              load_content_config(args.content_config),
                                              data_kind=args.data_kind)
        reference = verify_cache_reference(manifest, getattr(args, "cache_reference", None))
        matrix = np.zeros((len(news_ids) + 1, store.vectors.shape[1]), dtype=np.float32)
        missing = 0
        for i, news_id in enumerate(news_ids, 1):
            position = store.indices.get(news_id)
            if position is None:
                missing += 1  # Empty title and abstract: zero input, as B7.
            else:
                matrix[i] = store.vectors[position]
        return torch.from_numpy(matrix), None, {
            "embedding_policy": manifest["embedding_policy"], "cache_files": manifest["files"],
            "news_without_text": missing,
            "cache_reference": reference, "cache_manifest_sha256": file_fingerprint(Path(args.embedding_cache) / "manifest.json"),
        }
    training_ids = {item for row in source_rows for ids in (row.history_ids, row.candidate_ids)
                    for item in ids}
    indices, titles, weights = glove_inputs(news, training_ids, args.glove,
                                            title_length=GLOVE_TITLE_LENGTH, seed=args.seed)
    tokens = np.zeros((len(news_ids) + 1, GLOVE_TITLE_LENGTH), dtype=np.int64)
    for i, news_id in enumerate(news_ids, 1):
        position = indices.get(news_id)
        if position is not None:
            tokens[i] = titles[position].numpy()
    return torch.from_numpy(tokens), weights, {
        "glove": fingerprint(args.glove), "title_length": GLOVE_TITLE_LENGTH,
        "vocabulary": "source_partition_only", "trainable_glove": True,
    }


def git_state(root: Path) -> tuple[str, bool]:
    # Kaggle mounts an allowlisted source archive without .git. Never pretend its
    # base commit identifies the modified code: verify every manifest byte and
    # return the distinct content snapshot identity instead.
    if not (root / ".git").exists():
        manifest_path = root / "pilot" / "source_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("base_commit") != BASE_COMMIT or not manifest.get("files"):
            raise ValueError("untrusted source snapshot manifest")
        for name, expected in manifest["files"].items():
            relative = Path(name)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("unsafe source manifest path")
            path = root / relative
            if not path.resolve().is_relative_to(root.resolve()) or path.is_symlink():
                raise ValueError("source snapshot path escapes root")
            if any("kaggle_json" in part.lower() for part in relative.parts) or path.name.lower() == "kaggle.json":
                raise ValueError("credentials are forbidden in source snapshots")
            if file_fingerprint(path) != expected:
                raise ValueError("source snapshot mismatch: " + name)
        return "snapshot-sha256:" + file_fingerprint(manifest_path), True
    git = ["git", "-c", "safe.directory=" + root.as_posix()]
    revision = subprocess.run([*git, "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    dirty = subprocess.run([*git, "status", "--porcelain"], cwd=root,
                           capture_output=True, text=True, check=True).stdout.strip()
    return revision, bool(dirty)


def updated_profiles(source, rows, cutoff, limit):
    """Keep repeated clicks. Break timestamp ties by impression key, then candidate order."""
    clicks = defaultdict(list)
    for row in sorted(source, key=lambda r: (r.timestamp, r.source, r.impression_id)):
        if row.timestamp >= cutoff:
            raise ValueError("history source reaches evaluation cutoff")
        clicks[row.user_id].extend(n for n, y in zip(row.candidate_ids, row.labels, strict=True) if y == 1)
    updated, affected = [], []
    for row in rows:
        extra = clicks.get(row.user_id)
        if extra:
            ids = (row.history_ids + tuple(extra))[-limit:]
            updated.append(replace(row, history_ids=ids, history_length=len(ids)))
            affected.append(row.key)
        else:
            updated.append(row)
    return updated, affected


def run(args):
    context_mode = getattr(args, "fusion_context", "none")
    relation_attention = getattr(args, "relation_attention", "none")
    graph_schedule = getattr(args, "graph_schedule", "history")
    if graph_schedule not in ("history", "history_hourly", "hourly"):
        raise ValueError("unsupported graph schedule")
    if graph_schedule != "history" and (args.graph != "G5" or args.encoder != "plm"
            or args.protocol != "gts_clean" or context_mode != "none" or relation_attention != "none"
            or getattr(args, "paired_history", False)):
        raise ValueError("temporal schedule requires clean G5/plm with baseline fusion/relations")
    if graph_schedule != "history" and args.data_kind == "MIND-small" and getattr(args, "cache_reference", None) is None:
        raise ValueError("real-data temporal graph requires a pinned MiniLM cache reference")
    if relation_attention != "none" and (args.graph != "G5" or args.encoder != "plm"
                                          or args.protocol != "gts_clean" or context_mode != "none"):
        raise ValueError("C02 requires clean G5/plm with C01 context off")
    if args.encoder == "llm" and (args.graph != "G5" or args.protocol != "gts_clean"
                                  or context_mode != "none" or relation_attention != "none"):
        raise ValueError("L01 requires clean G5 with baseline fusion and relations")
    if context_mode not in CONTEXT_MODES:
        raise ValueError("unsupported fusion context mode")
    if context_mode != "none" and (args.graph != "G5" or args.encoder != "plm"
                                  or args.protocol != "gts_clean" or args.history_size != 50):
        raise ValueError("C01 requires G5/plm/clean P-T/History cap50")
    if context_mode != "none" and args.data_kind == "MIND-small" and getattr(args, "cache_reference", None) is None:
        raise ValueError("real-data C01 requires an explicit pinned cache reference")
    if args.output_dir.exists():
        raise FileExistsError("output directory already exists; preserve prior evidence")
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device(args.device)
    data = experiment_rows(args)
    source, rows, cutoff = data.source, data.evaluation, data.cutoff
    validation = args.split == "validation"
    select_epoch = validation and args.protocol != "gts_static"
    content = read_news_content(args.news)
    graph_options = dict(cutoff=cutoff, r4_top_k=args.r4_top_k,
                         min_entity_confidence=args.min_entity_confidence)
    if args.protocol == "random":
        snapshots = build_e1_snapshots(source, rows, content, protocol=args.protocol,
                                       all_rows=data.all_rows, **graph_options)
    else:
        snapshots = build_snapshots(source, rows, content, **graph_options)
    graph_summary = summarize_snapshots(snapshots, rows, args.graph)
    news_index = {news_id: i for i, news_id in enumerate(snapshots.nodes["news"], 1)}
    user_index = snapshots.indices["user"]
    inputs, glove_weights, text_config = text_inputs(args, snapshots.nodes["news"], source)

    graph, entity_config, context, schedule = None, None, None, None
    if args.graph != "G0":
        vectors = None
        if "entity" in active_node_types(args.graph):
            vectors = read_entity_embeddings(args.entity_embeddings, snapshots.nodes["entity"])
            entity_config = {"files": [fingerprint(Path(p)) for p in args.entity_embeddings],
                             "entities": len(snapshots.nodes["entity"]), "with_transe": len(vectors)}
        graph = GraphTensors(snapshots, args.graph, history_size=args.history_size,
                             entity_vectors=vectors)
        if graph_schedule != "history":
            from src.graphs.temporal_graph import HourlyGraphSchedule
            schedule = HourlyGraphSchedule(snapshots, source, mode=graph_schedule, r4_top_k=args.r4_top_k,
                                           cache_dir=getattr(args, "temporal_cache_dir", None))
            schedule.prepare(graph, history_size=args.history_size)
        graph.to(device)
        if context_mode != "none":
            context = FusionContext(snapshots, source, graph.entity_known.detach().cpu().numpy(),
                                    history_size=args.history_size)
    model = THGRec(inputs, glove_weights, graph, dimension=args.dimension, heads=args.heads,
                    layers=args.layers, dropout=args.dropout,
                    context_mode=context_mode, context=context,
                    relation_attention=relation_attention).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    examples, skipped = training_examples(source, news_index, user_index, args.history_size)
    example_count = len(examples)
    if schedule is not None:
        if sum(len(v) for v in schedule.examples.values()) != example_count or schedule.skipped != skipped:
            raise ValueError("temporal schedule changed the training example population")
        examples = None  # Schedule owns the examples, grouped once by source hour.
    print(f"{args.graph}/{args.encoder}: {example_count} training examples "
          f"({skipped} clicks without History skipped)", flush=True)

    scoring = dict(history_size=args.history_size, device=device)
    paired = getattr(args, "paired_history", False)
    if paired:
        updated, affected = updated_profiles(source, rows, cutoff, args.history_size)
    root = Path(__file__).resolve().parents[1]
    revision, dirty = git_state(root)
    source_hashes = {name: file_fingerprint(root / name) for name in SOURCE_FILES}
    if schedule is not None:
        source_hashes["src/graphs/temporal_graph.py"] = file_fingerprint(root / "src/graphs/temporal_graph.py")
    contract = {
        "base_commit": BASE_COMMIT, "implementation_revision": revision, "source_files": source_hashes,
        "configuration_id": getattr(args, "configuration_id", "cli"),
        "configuration_file_hash": (file_fingerprint(args.model_config)
                                    if getattr(args, "model_config", None) is not None else None),
        "output_namespace": args.output_dir.resolve().as_posix(),
        "model": {k: getattr(args, k) for k in ("graph", "encoder", "dimension", "heads", "layers", "dropout",
                    "history_size", "negative_ratio", "batch_size", "learning_rate", "epochs", "seed",
                    "protocol", "split", "r4_top_k", "min_entity_confidence", "data_kind")},
        "fusion_context": context_mode,
        "relation_attention": relation_attention,
        "data": {"train": file_fingerprint(args.train_behaviors), "dev": file_fingerprint(args.dev_behaviors),
                 "news": [file_fingerprint(p) for p in args.news],
                 "entity": [] if entity_config is None else [p["sha256"] for p in entity_config["files"]]},
        "graph": graph_fingerprint(snapshots), "cache": text_config,
        "context": None if context is None else context.fingerprints(),
        "cutoff": cutoff.isoformat() if cutoff else None,
        "selection": "best_validation_ndcg@10_earliest_tie" if select_epoch else "fixed_epochs",
    }
    if schedule is not None:
        contract["graph_schedule"] = schedule.contract()
        graph_summary["temporal_training"] = {"mode": graph_schedule,
            "schedule_hash": contract["graph_schedule"]["schedule_hash"], "hour_buckets": len(schedule.hours)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if schedule is not None:
        (args.output_dir / "temporal_schedule.json").write_text(json.dumps({
            "contract": schedule.contract(), "cache_build_seconds": schedule.build_seconds,
            "cache_bytes": sum(p.stat().st_size for p in schedule.cache_dir.glob("*.npz")),
            "cache_manifest": schedule.records,
        }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (args.output_dir / "run_contract.json").write_text(
        json.dumps(contract, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    checkpoint = CheckpointStore(getattr(args, "checkpoint_dir", None) or args.output_dir / "checkpoints",
                                 experiment_id=getattr(args, "experiment_id", None) or args.output_dir.resolve().as_posix(),
                                 contract=contract)
    epoch_log, best = [], None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        started = time.perf_counter()
        if schedule is None:
            loss = train_epoch(model, examples, optimizer, rng, batch_size=args.batch_size,
                               negative_ratio=args.negative_ratio, device=device)
        else:
            loss = schedule.train_epoch(model, optimizer, rng, batch_size=args.batch_size,
                                        negative_ratio=args.negative_ratio, device=device)
        entry = {"epoch": epoch, "train_loss": loss}
        if select_epoch:
            scores = score_rows(model, rows, news_index, user_index, **scoring)
            entry["validation"] = mean_metrics(rows, scores)
            value = entry["validation"]["ndcg@10"]
            if value is None:
                raise ValueError("validation nDCG@10 is undefined for every impression")
            if best is None or value > best[0]:
                best = (value, epoch, scores)
                checkpoint.save("best", model, epoch=epoch, metric=value,
                                metadata={"selection": contract["selection"]})
                if paired:
                    updated_scores = score_rows(model, updated, news_index, user_index, **scoring)
        entry["seconds"] = round(time.perf_counter() - started, 1)
        epoch_log.append(entry)
        checkpoint.save("last", model, epoch=epoch, metric=best[0] if best else None,
                        optimizer=optimizer, rng=rng,
                        metadata={"best_epoch": best[1] if best else None,
                                  "best_metric": best[0] if best else None,
                                  "epoch_log": epoch_log, "resume_boundary": "epoch"})
        print(json.dumps(entry), flush=True)
    if select_epoch:
        _, chosen_epoch, final_scores = best
        checkpoint.load(checkpoint.directory / "best.pt", model)
        reloaded_scores = score_rows(model, rows, news_index, user_index, **scoring)
        if any(not np.allclose(a, b, rtol=1e-5, atol=1e-6) for a, b in zip(final_scores, reloaded_scores, strict=True)):
            raise ValueError("reloaded best checkpoint predictions differ from selected epoch")
        final_scores = reloaded_scores
        if paired:
            updated_scores = score_rows(model, updated, news_index, user_index, **scoring)
    else:
        checkpoint.save("best", model, epoch=args.epochs,
                        metadata={"selection": "fixed_epochs_no_test_label_selection"})
        checkpoint.load(checkpoint.directory / "best.pt", model)
        chosen_epoch, final_scores = args.epochs, score_rows(model, rows, news_index, user_index, **scoring)

        if paired:
            updated_scores = score_rows(model, updated, news_index, user_index, **scoring)

    clean_scores = None
    if args.protocol == "gts_static":
        clean_scores = final_scores
        clean_graph_summary = graph_summary
        clean_graph_operators = graph.summary()
        static_snapshots = build_e1_snapshots(source, rows, content, protocol=args.protocol,
                                              all_rows=data.all_rows, **graph_options)
        graph.replace_scoring_edges(static_snapshots, device)
        graph_summary = summarize_snapshots(static_snapshots, rows, args.graph)
        final_scores = score_rows(model, rows, news_index, user_index, **scoring)

    model_name = f"THG-Rec_{args.graph}_{args.encoder}"
    if context_mode != "none":
        model_name += "_C01_" + context_mode
    if relation_attention != "none":
        model_name += "_C02_" + relation_attention
    if schedule is not None:
        model_name += "_T01" if graph_schedule == "hourly" else "_T00_history_hourly"
    config = {
        "graph": args.graph, "relations": list(GRAPH_CONFIGS[args.graph]), "encoder": args.encoder,
        "dimension": args.dimension, "heads": args.heads, "layers": args.layers if graph else 0,
        "dropout": args.dropout, "history_size": args.history_size,
        "negative_ratio": args.negative_ratio, "loss": "softmax_cross_entropy",
        "batch_size": args.batch_size, "learning_rate": args.learning_rate, "optimizer": "adam",
        "epochs": args.epochs, "chosen_epoch": chosen_epoch,
        "epoch_selection": ("best_validation_ndcg@10" if select_epoch else
                            "fixed_epochs" if args.protocol == "gts_static" else "fixed_epochs_no_test_labels"),
        "r4_top_k": args.r4_top_k, "min_entity_confidence": args.min_entity_confidence,
        "training_graph": "Ghist: History of every user + content relations",
        "scoring_graph": {
            "gts_clean": "Ghist + clicks of impressions before cutoff",
            "random": "Ghist + clicks of random fit partition; evaluation labels excluded",
            "gts_static": "Ghist + all 09-15/11 clicks projected onto the clean node set",
        }[args.protocol],
        "user_history": "current_impression_last_history_size",
        "training_examples": example_count, "skipped_clicks_without_history": skipped,
        "graph_operators": graph.summary() if graph else None, "entity_embeddings": entity_config,
        "text": text_config, "torch": str(torch.__version__), "device": str(device),
        "code_dirty": dirty, "epoch_log": epoch_log,
        "source_files": source_hashes,
        "base_commit": BASE_COMMIT, "configuration_id": getattr(args, "configuration_id", "cli"),
        "graph_fingerprint": contract["graph"], "data_fingerprints": contract["data"],
        "fusion_context": context_mode, "context": contract["context"],
        "relation_attention": relation_attention,
        "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "added_context_parameters": sum(p.numel() for p in
                                         (model.news_context_weight, model.user_context_weight) if p is not None),
        "checkpoint": {"directory": checkpoint.directory.as_posix(), "selected_epoch": chosen_epoch,
                       "contract_hash": json_fingerprint(contract),
                       "best_sha256": file_fingerprint(checkpoint.directory / "best.pt"),
                       "last_sha256": file_fingerprint(checkpoint.directory / "last.pt"),
                       "resume_interface": "CheckpointStore.load API; runner CLI resume not implemented"},
    }
    if schedule is not None:
        config["graph_schedule"] = contract["graph_schedule"]
        config["training_graph"] = ("Ghist + source clicks strictly before each hour" if graph_schedule == "hourly"
                                    else "Ghist; matched chronological-hour minibatch control")

    if args.protocol != "gts_clean":
        config["e1"] = e1_config(args, data, static_graph=args.protocol == "gts_static")

    def export(output, scores_to_write, name, settings):
        return export_scores(args, data, scores_to_write, output, name, settings,
                              revision, validation, graph_summary, epoch_log,
                              output_prepared=output == args.output_dir)

    result = export(args.output_dir, final_scores, model_name, config)
    if clean_scores is not None:
        clean_args = argparse.Namespace(**(vars(args) | {"protocol": "gts_clean"}))
        clean_config = {k: v for k, v in config.items() if k != "e1"}
        clean_config.update(scoring_graph="Ghist + clicks of impressions before cutoff",
                            graph_operators=clean_graph_operators)
        export_scores(clean_args, data, clean_scores, args.output_dir / "paired_clean",
                      model_name, clean_config, revision, validation, clean_graph_summary, epoch_log)
    if paired:
        folder = args.output_dir / "updated_history"
        config = dict(config, user_history="History plus own positive clicks strictly before cutoff",
                      epoch_selection_reference="original G0", impressions_with_extra_clicks=len(affected))
        export(folder, updated_scores, model_name + "_updated_history", config)
        with (folder / "affected.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("source", "impression_id"))
            writer.writerows(affected)
    return result


def export_scores(args, data, final_scores, output, model_name, config, revision,
                   validation, graph_summary, epoch_log, *, output_prepared=False):
    if output_prepared:
        if not (output / "run_contract.json").is_file() or (output / "candidate_scores.csv").exists():
            raise FileExistsError("output is not a new reserved run directory")
    else:
        output.mkdir(parents=True, exist_ok=False)
    predictions_path = output / "candidate_scores.csv"
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("source", "impression_id", "candidate_ids", "scores"))
        for row, scores in zip(data.evaluation, final_scores, strict=True):
            writer.writerow((*row.key, json.dumps(row.candidate_ids), json.dumps(scores, allow_nan=False)))
    for name, payload in (("graph_summary.json", graph_summary), ("epoch_log.json", epoch_log)):
        (output / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    training_data = data.describe_training()
    if args.protocol == "gts_clean":
        training_data = (f"MIND impressions before {data.cutoff.isoformat()} "
                         f"({'train' if validation else 'train + validation'}); "
                         "evaluation-day labels unused for training and graph")
    declaration = {
        "model": model_name, "seed": args.seed, "training_data": training_data,
        "code_revision": revision, "model_config": config,
    }
    provenance = output / "model_provenance.json"
    provenance.write_text(json.dumps(declaration, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.protocol != "gts_clean":
        return evaluate_neural_e1(args, data, predictions_path=predictions_path, output=output,
                                  provenance_path=provenance, model=model_name)
    return evaluate_external(
        predictions_path=predictions_path, model=model_name, seed=args.seed,
        provenance_path=provenance, split=args.split, output_dir=output / "metrics",
        predictions_dir=output / "per_impression", train_path=args.train_behaviors,
        dev_path=args.dev_behaviors, news_paths=args.news, eval_config_path=args.eval_config,
        data_kind=args.data_kind,
    )


def main():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--model-config", type=Path)
    preliminary, _ = pre.parse_known_args()
    defaults, configuration_id, reference = {}, "cli", None
    if preliminary.model_config is not None:
        defaults, configuration_id, reference = read_model_config(preliminary.model_config)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", choices=tuple(GRAPH_CONFIGS))
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--fusion-context", choices=CONTEXT_MODES, default="none")
    parser.add_argument("--relation-attention", choices=("none", "node", "global"), default="none")
    parser.add_argument("--graph-schedule", choices=("history", "history_hourly", "hourly"), default="history")
    parser.add_argument("--temporal-cache-dir", type=Path,
                        help="new scratch directory for CPU hourly operator cache; not a checkpoint")
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--experiment-id")
    parser.add_argument("--cache-reference", type=Path, default=reference)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--protocol", choices=E1_PROTOCOLS, default="gts_clean")
    parser.add_argument("--split-seed", type=int, default=0, help="E1 random partition seed")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--encoder", choices=("plm", "glove", "llm"), default="plm")
    parser.add_argument("--train-behaviors", type=Path, default=Path("data/raw/train/behaviors.tsv"))
    parser.add_argument("--dev-behaviors", type=Path, default=Path("data/raw/dev/behaviors.tsv"))
    parser.add_argument("--news", nargs="+", default=["data/raw/train/news.tsv", "data/raw/dev/news.tsv"])
    parser.add_argument("--entity-embeddings", nargs="+", type=Path,
                        default=[Path("data/raw/train/entity_embedding.vec"),
                                 Path("data/raw/dev/entity_embedding.vec")])
    parser.add_argument("--embedding-cache", type=Path)
    parser.add_argument("--glove", type=Path)
    parser.add_argument("--content-config", type=Path, default=Path("configs/content_baselines_config.yaml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval_config.yaml"))
    parser.add_argument("--data-kind", choices=("MIND-small", "synthetic"), default="MIND-small")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--dimension", type=int, default=256)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--history-size", type=int, default=50)
    parser.add_argument("--negative-ratio", type=int, default=4)
    parser.add_argument("--r4-top-k", type=int, default=10)
    parser.add_argument("--min-entity-confidence", type=float, default=0.0)
    parser.add_argument("--paired-history", action="store_true",
                        help="Also score G0 with personal pre-cutoff clicks at the same epoch")
    parser.set_defaults(**defaults)
    args = parser.parse_args()
    args.configuration_id = configuration_id
    if args.graph is None:
        parser.error("--graph or a model configuration with graph is required")
    if args.fusion_context != "none" and (args.graph != "G5" or args.encoder != "plm"
                                          or args.protocol != "gts_clean" or args.history_size != 50):
        parser.error("C01 requires G5/plm/clean P-T/History cap50")
    if args.paired_history and (args.graph != "G0" or args.protocol != "gts_clean"):
        parser.error("--paired-history requires G0 under clean GTS")
    if args.protocol == "gts_static" and not {"R1", "R4"}.intersection(GRAPH_CONFIGS[args.graph]):
        parser.error("static E1 requires a graph with a click relation (R1 or R4)")
    if args.split_seed < 0:
        parser.error("--split-seed must be nonnegative")
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    if args.encoder == "glove":
        if args.graph != "G0":
            parser.error("the GloVe encoder is only supported for G0; graph runs use --encoder plm")
        if args.glove is None or not args.glove.is_file():
            parser.error("--encoder glove requires --glove pointing to a 300d GloVe text file")
    elif args.embedding_cache is None or not args.embedding_cache.is_dir():
        parser.error("--encoder plm requires --embedding-cache (scripts.cache_plm_embeddings)")
    if "entity" in active_node_types(args.graph):
        missing = [str(p) for p in args.entity_embeddings if not p.is_file()]
        if missing:
            parser.error(f"{args.graph} needs TransE files; missing: {', '.join(missing)}")
    positive = ("epochs", "batch_size", "dimension", "heads", "layers", "history_size",
                "negative_ratio", "r4_top_k")
    if args.seed < 0 or any(getattr(args, name) < 1 for name in positive):
        parser.error(f"use a nonnegative seed and positive {', '.join(positive)}")
    if not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("--learning-rate must be positive and finite")
    if not 0 <= args.dropout < 1 or not 0 <= args.min_entity_confidence <= 1:
        parser.error("--dropout must be in [0, 1) and --min-entity-confidence in [0, 1]")
    print(json.dumps(run(args)["overall"]))


if __name__ == "__main__":
    main()
