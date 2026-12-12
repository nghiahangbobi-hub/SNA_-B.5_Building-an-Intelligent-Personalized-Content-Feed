"""Train and score neural baselines on GTS; run the B6 controls for E1."""

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess

import torch

from scripts.evaluate_predictions import evaluate_external
from scripts.neural_e1 import E1_PROTOCOLS, e1_config, evaluate_neural_e1, experiment_rows, replay_static_b6
from scripts.run_baselines import fingerprint
from src.baselines.b2_popularity import ClickIndex
from src.baselines.b4_semantic_plm import EmbeddingStore, load_content_config
from src.baselines.b5_lightgcn import fit_lightgcn
from src.baselines.b6_nrms_glove import fit_nrms, glove_inputs
from src.baselines.b7_nrms_plm import fit_nrms_plm
from src.baselines.b8_late_fusion import late_fusion
from src.data_loader.mind_reader import read_news


MODELS = ("B5_lightgcn", "B6_nrms_glove", "B7_nrms_plm", "B8_late_fusion")


def run(args):
    if args.reuse_clean_run:
        return replay_static_b6(args)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    data = experiment_rows(args)
    source, rows, cutoff = data.source, data.evaluation, data.cutoff
    validation = args.split == "validation"
    config = {"torch": str(torch.__version__), "device": str(device)}
    if args.protocol == "gts_clean":
        training_data = f"MIND impressions before {cutoff.isoformat()} ({'train' if validation else 'train + validation'})"
    else:
        training_data = data.describe_training()
        config["e1"] = e1_config(args, data, static_graph=False)
        if args.protocol == "gts_static":
            config["e1"]["scoring"] = "B6 has no graph; same model and inputs as clean GTS."
    training = {
        "seed": args.seed, "device": device, "epochs": args.epochs,
    }
    if args.model == "B5_lightgcn":
        model_files = ["src/baselines/b5_lightgcn.py"]
        settings = {
            **training, "learning_rate": args.learning_rate or 0.001,
            "batch_size": args.batch_size or 32768, "dimension": 64,
            "layers": 3, "regularization": 1e-4, "negative_ratio": 4,
        }
        score = fit_lightgcn(source, ClickIndex(source, source_end=cutoff), **settings)
        config.update(training_graph="first_training_impression_history",
                      scoring_graph="training_graph_plus_pre_cutoff_impression_clicks",
                      negatives="unclicked_graph_items_in_same_impression",
                      fallback="B2_cumulative", graph_score="sigmoid_dot_product")
        score_rows = lambda batch: map(score, batch)
    else:
        model_files = ["src/baselines/b6_nrms_glove.py"]
        news = read_news(args.news)
        settings = {
            **training, "learning_rate": args.learning_rate or 0.0001,
            "batch_size": args.batch_size or 32,
            "dropout": 0.2, "history_size": 50, "negative_ratio": 4,
        }
        config["history"] = "current_impression_tail_of_encodable_ids"
        if args.model == "B6_nrms_glove":
            training_ids = {item for row in source for ids in (row.history_ids, row.candidate_ids)
                            for item in ids}
            title_length = 30
            indices, inputs, weights = glove_inputs(news, training_ids, args.glove,
                                                    title_length=title_length, seed=args.seed)
            settings.update(heads=20, dimension=400)
            score_rows = fit_nrms(source, indices, inputs, weights, **settings)
            config.update(glove=fingerprint(args.glove), title_length=title_length,
                          vocabulary="source_partition_only", trainable_glove=True)
        else:
            store, manifest = EmbeddingStore.load(
                args.embedding_cache, news, load_content_config(args.content_config),
                data_kind=args.data_kind,
            )
            config.update(embedding_policy=manifest["embedding_policy"], cache_files=manifest["files"],
                          dimension=store.vectors.shape[1])
            if args.model == "B7_nrms_plm":
                model_files.append("src/baselines/b7_nrms_plm.py")
                settings["heads"] = 16
                score_rows = fit_nrms_plm(source, store, **settings)
            else:
                model_files = ["src/baselines/b8_late_fusion.py"]
                settings = {"history_size": settings["history_size"]}
                score = late_fusion(store, **settings)
                score_rows = lambda batch: map(score, batch)
                config.update(device="cpu", user_encoder="mean", scoring="dot_product")
                training_data = "No fitting. Uses frozen MiniLM embeddings and current-impression History."
    config.update({k: v for k, v in settings.items() if k != "device"})

    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    predictions_path = output / "candidate_scores.csv"
    with predictions_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("source", "impression_id", "candidate_ids", "scores"))
        for start in range(0, len(rows), 128):
            batch = rows[start:start + 128]
            for row, scores in zip(batch, score_rows(batch), strict=True):
                writer.writerow((*row.key, json.dumps(row.candidate_ids), json.dumps(scores, allow_nan=False)))

    root = Path(__file__).resolve().parents[1]
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                              text=True, check=True).stdout.strip()
    config["source_files"] = {name: fingerprint(root / name)["sha256"]
                              for name in (*model_files, "scripts/run_neural_baselines.py")}
    declaration = {
        "model": args.model, "seed": args.seed,
        "training_data": training_data,
        "code_revision": revision, "model_config": config,
    }
    provenance = output / "model_provenance.json"
    provenance.write_text(json.dumps(declaration, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if args.protocol != "gts_clean":
        return evaluate_neural_e1(args, data, predictions_path=predictions_path, output=output,
                                  provenance_path=provenance, model=args.model)
    return evaluate_external(
        predictions_path=predictions_path, model=args.model, seed=args.seed,
        provenance_path=provenance, split=args.split, output_dir=output / "metrics",
        predictions_dir=output / "per_impression", train_path=args.train_behaviors,
        dev_path=args.dev_behaviors, news_paths=args.news, eval_config_path=args.eval_config,
        data_kind=args.data_kind,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--split", choices=("validation", "test"), required=True)
    parser.add_argument("--protocol", choices=E1_PROTOCOLS, default="gts_clean")
    parser.add_argument("--split-seed", type=int, default=0, help="E1 random partition seed")
    parser.add_argument("--reuse-clean-run", type=Path,
                        help="For static E1 B6, score an audited clean output without refitting")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-behaviors", type=Path, default=Path("data/raw/train/behaviors.tsv"))
    parser.add_argument("--dev-behaviors", type=Path, default=Path("data/raw/dev/behaviors.tsv"))
    parser.add_argument("--news", nargs="+", default=["data/raw/train/news.tsv", "data/raw/dev/news.tsv"])
    parser.add_argument("--glove", type=Path)
    parser.add_argument("--embedding-cache", type=Path)
    parser.add_argument("--content-config", type=Path, default=Path("configs/content_baselines_config.yaml"))
    parser.add_argument("--eval-config", type=Path, default=Path("configs/eval_config.yaml"))
    parser.add_argument("--data-kind", choices=("MIND-small", "synthetic"), default="MIND-small")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    args = parser.parse_args()
    if args.protocol != "gts_clean" and args.model != "B6_nrms_glove":
        parser.error("E1 neural baseline protocols require --model B6_nrms_glove")
    if args.split_seed < 0:
        parser.error("--split-seed must be nonnegative")
    if args.output_dir.exists():
        parser.error("--output-dir must be new")
    if args.reuse_clean_run and args.protocol != "gts_static":
        parser.error("--reuse-clean-run requires --protocol gts_static")
    if args.model == "B6_nrms_glove" and not args.reuse_clean_run and (args.glove is None or not args.glove.is_file()):
        parser.error("B6 requires --glove pointing to a 300d GloVe text file")
    if args.model in ("B7_nrms_plm", "B8_late_fusion") and (
        args.embedding_cache is None or not args.embedding_cache.is_dir()
    ):
        parser.error("B7 and B8 require --embedding-cache")
    if args.seed < 0 or args.epochs < 1 or (args.batch_size is not None and args.batch_size < 1):
        parser.error("use a nonnegative seed and positive epochs/batch size")
    if args.learning_rate is not None and (
        not math.isfinite(args.learning_rate) or args.learning_rate <= 0
    ):
        parser.error("--learning-rate must be positive and finite")
    print(json.dumps(run(args)["overall"]))


if __name__ == "__main__":
    main()
