"""Build the complete L01 news cache once. No behavior files or labels are read."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from src.baselines.b4_semantic_plm import EmbeddingStore, content_sha256, file_sha256
from src.data_loader.mind_reader import read_news
from src.models.llm_cache import LLM_POLICY, last_token_pool, load_llm_cache


def build_cache(news_paths, output, *, device="cuda", batch_size=16, local_files_only=False):
    from transformers import AutoModel, AutoTokenizer

    output = Path(output)
    if output.exists():
        raise FileExistsError("cache output must be new")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    news = read_news(news_paths)
    ids = sorted(n for n, item in news.items() if item.text)
    if not ids:
        raise ValueError("no nonempty news text")
    torch.manual_seed(0)
    started = time.perf_counter()
    on_cuda = torch.device(device).type == "cuda"
    if on_cuda:
        torch.cuda.reset_peak_memory_stats()
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "format_version": 1, "status": "running", "data_kind": "MIND-small",
        "backend": "transformers_qwen3", "embedding_policy": LLM_POLICY,
        "content_sha256": content_sha256(news), "news_count": len(news), "encoded_news": 0,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "libraries": {p: version(p) for p in ("torch", "transformers", "numpy")},
        "device": device, "batch_size": batch_size, "files": {},
        "inputs": [{"name": str(p), "sha256": file_sha256(Path(p))} for p in news_paths],
        "code_sha256": {p: file_sha256(Path(__file__).resolve().parents[1] / p) for p in
                        ("scripts/cache_llm_embeddings.py", "src/models/llm_cache.py")},
    }

    def save():
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", "utf-8")

    save()
    try:
        kwargs = dict(revision=LLM_POLICY["model_revision"], trust_remote_code=False,
                      local_files_only=local_files_only)
        tokenizer = AutoTokenizer.from_pretrained(LLM_POLICY["model_id"], padding_side="left", **kwargs)
        model = AutoModel.from_pretrained(LLM_POLICY["model_id"], use_safetensors=True,
                                         torch_dtype=torch.float16 if on_cuda else torch.float32,
                                         attn_implementation="eager", **kwargs).to(device).eval()
        model.requires_grad_(False)
        eod = tokenizer.convert_tokens_to_ids("<|endoftext|>")
        if eod is None or eod == tokenizer.unk_token_id:
            raise ValueError("expected Qwen endoftext token")
        vectors = np.empty((len(ids), 384), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(ids), batch_size):
                selected = ids[start:start + batch_size]
                batch = tokenizer([news[n].text for n in selected], padding=False, truncation=True,
                                  max_length=LLM_POLICY["max_seq_length"] - 2)
                for tokens, mask in zip(batch["input_ids"], batch["attention_mask"], strict=True):
                    tokens.append(eod)
                    mask.append(1)
                batch = tokenizer.pad(batch, padding=True, return_tensors="pt").to(device)
                hidden = model(**batch).last_hidden_state
                pooled = last_token_pool(hidden, batch["attention_mask"])[:, :384].float()
                vectors[start:start + len(selected)] = F.normalize(pooled, dim=1).cpu().numpy()
                print(f"Encoded {start + len(selected)}/{len(ids)}", flush=True)
        EmbeddingStore(ids, vectors).validate_coverage(news)
        np.save(output / "embeddings.npy", vectors, allow_pickle=False)
        (output / "news_ids.json").write_text(json.dumps(ids) + "\n", "utf-8")
        manifest.update(status="completed", encoded_news=len(ids),
                        seconds=time.perf_counter() - started,
                        peak_cuda_memory_bytes=torch.cuda.max_memory_allocated() if on_cuda else None,
                        files={n: file_sha256(output / n) for n in ("embeddings.npy", "news_ids.json")})
        save()
        load_llm_cache(output, news, data_kind="MIND-small")
        reference = {k: manifest[k] for k in ("data_kind", "embedding_policy", "content_sha256", "files")}
        (output / "cache_reference.json").write_text(json.dumps(reference, indent=2) + "\n", "utf-8")
    except Exception as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--news", nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()
    build_cache(args.news, args.output_dir, device=args.device, batch_size=args.batch_size,
                local_files_only=args.local_files_only)


if __name__ == "__main__":
    main()
