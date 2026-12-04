"""E1-only partitions and evaluation for neural models."""

from dataclasses import dataclass
from datetime import datetime
from itertools import chain
import json
from pathlib import Path
import shutil

from scripts.evaluate_predictions import load_provenance
from scripts.run_baselines import fingerprint, partition_stats, write_csv
from src.data_loader.mind_reader import Behavior, read_behaviors, read_categories
from src.data_loader.prediction_reader import read_prediction_scores
from src.data_loader.random_split import RANDOM_ALGORITHM, random_impression_split
from src.data_loader.schema import CandidatePrediction, ImpressionPrediction
from src.data_loader.temporal_split import TEST_START, VALIDATION_START, global_temporal_split
from src.evaluation.evaluator import evaluate, load_eval_config


E1_PROTOCOLS = ("gts_clean", "random", "gts_static")


@dataclass(frozen=True)
class ExperimentRows:
    source: list[Behavior]
    evaluation: list[Behavior]
    cutoff: datetime | None
    all_rows: list[Behavior] | None = None

    def describe_training(self):
        if self.cutoff is None:
            return "Whole-impression random split; fit partition only (train plus validation for test)."
        return f"MIND impressions before {self.cutoff.isoformat()}."


def experiment_rows(args):
    official_train = read_behaviors(args.train_behaviors, source="MINDsmall_train")
    official_dev = read_behaviors(args.dev_behaviors, source="MINDsmall_dev")
    if args.protocol == "random":
        partitions = random_impression_split(chain(official_train, official_dev), seed=args.split_seed)
        cutoff = None
    else:
        partitions = global_temporal_split(official_train, official_dev)
        cutoff = VALIDATION_START if args.split == "validation" else TEST_START
    source = partitions.train if args.split == "validation" else partitions.final_train()
    all_rows = partitions.train + partitions.validation + partitions.test if args.protocol == "gts_static" else None
    return ExperimentRows(source, getattr(partitions, args.split), cutoff, all_rows)


def e1_config(args, data, *, static_graph):
    if args.protocol == "random":
        return {"protocol": "random", "split_seed": args.split_seed, "split_algorithm": RANDOM_ALGORITHM,
                "temporal_leakage_expected": True, "evaluation_labels_in_scoring": False}
    return {"protocol": args.protocol, "training_cutoff": data.cutoff.isoformat(),
            "temporal_leakage_expected": static_graph, "evaluation_labels_in_scoring": static_graph}


def _predictions(rows, score_map, categories):
    for row in rows:
        candidates = tuple(
            CandidatePrediction(news_id, label, score, categories.get(news_id))
            for news_id, label, score in zip(row.candidate_ids, row.labels, score_map[row.key], strict=True)
        )
        yield ImpressionPrediction(row.impression_id, row.user_id, row.timestamp, candidates,
                                   row.split, row.source, row.history_length)


def evaluate_neural_e1(args, data, *, predictions_path, output, provenance_path, model):
    declaration = load_provenance(provenance_path, model=model, seed=args.seed)
    protocol = declaration["model_config"]["e1"]
    config = load_eval_config(args.eval_config)
    overlap = {row.key for row in data.source} & {row.key for row in data.evaluation}
    if overlap:
        raise ValueError(f"E1 training and evaluation overlap on {len(overlap)} impressions")
    scores = read_prediction_scores(predictions_path, data.evaluation)
    categories = read_categories(args.news)
    result = evaluate(
        _predictions(data.evaluation, scores, categories), config=config,
        run_metadata={"model": model, "seed": str(args.seed), "protocol": args.protocol,
                      "data_kind": args.data_kind},
    )
    metrics = output / "metrics"
    predictions = output / "per_impression"
    metrics.mkdir()
    predictions.mkdir()
    overall_path = metrics / "overall.csv"
    per_impression_path = predictions / "per_impression.csv"
    write_csv(overall_path, result.overall)
    write_csv(per_impression_path, result.per_impression)
    (predictions / "metadata.json").write_text(
        json.dumps(result.metadata, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
    )
    repo = Path(__file__).resolve().parents[1]
    manifest = {
        "status": "completed", "experiment": "E1", "protocol": args.protocol,
        "model": model, "seed": args.seed, "split": args.split, "data_kind": args.data_kind,
        "intentional_leakage": protocol["temporal_leakage_expected"],
        "model_declaration": declaration, "evaluation_config": config,
        "split_stats": partition_stats(data.evaluation), "source_stats": partition_stats(data.source),
        "evaluation_impressions_in_training": 0,
        "inputs": [fingerprint(Path(p)) for p in (args.train_behaviors, args.dev_behaviors,
                   *args.news, args.eval_config, predictions_path, provenance_path)],
        "artifacts": [fingerprint(p) for p in (overall_path, per_impression_path)],
        "e1_code_sha256": fingerprint(repo / "scripts/neural_e1.py")["sha256"],
        "overall": result.overall,
    }
    (metrics / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8",
    )
    return manifest



def replay_static_b6(args):
    """Use an audited clean B6 score artifact as the graph-free static control."""
    reference = args.reuse_clean_run
    manifest_path = reference / "metrics" / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = {"status": "completed", "protocol": "gts_clean", "model": args.model,
                "seed": args.seed, "split": args.split, "data_kind": args.data_kind}
    if any(manifest.get(key) != value for key, value in expected.items()):
        raise ValueError(f"{reference}: expected a completed clean B6 run with matching seed/split")
    old_predictions = reference / "candidate_scores.csv"
    old_provenance = reference / "model_provenance.json"
    files = (args.train_behaviors, args.dev_behaviors, *args.news, old_predictions, old_provenance)
    hashes = [fingerprint(Path(path))["sha256"] for path in files]
    reference_hashes = [item["sha256"] for item in manifest["inputs"][:-1]]
    if hashes != reference_hashes or load_eval_config(args.eval_config) != manifest["evaluation_config"]:
        raise ValueError(f"{reference}: clean run inputs or predictions differ from the manifest")

    data = experiment_rows(args)
    declaration = load_provenance(old_provenance, model=args.model, seed=args.seed)
    declaration["model_config"]["e1"] = e1_config(args, data, static_graph=False) | {
        "scoring": "B6 has no graph; scores replayed from clean GTS.",
        "reference_manifest": fingerprint(manifest_path),
    }
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    predictions_path = output / "candidate_scores.csv"
    shutil.copyfile(old_predictions, predictions_path)
    provenance = output / "model_provenance.json"
    provenance.write_text(json.dumps(declaration, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return evaluate_neural_e1(args, data, predictions_path=predictions_path, output=output,
                              provenance_path=provenance, model=args.model)

