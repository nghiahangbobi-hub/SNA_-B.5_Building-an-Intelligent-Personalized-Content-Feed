# Artifact policy / Quy tắc quản lý hiện vật nghiên cứu

## Git is not the experiment storage / Git không phải kho lưu trữ toàn bộ run

| Class / Loại | Handling / Cách xử lý |
| --- | --- |
| Canonical source, configs, tests, documentation | Track; review changes and link to a run contract. |
| Notebook wrappers and pinned handoff manifests | Track if source, outputs and metadata are publication-safe; preserve published snapshot bytes. |
| Small aggregate metrics, graph summaries, selected figures, sanitized manifests | Track with model, seed, phase, split, revision, metric provenance. |
| MIND raw records, GloVe/PLM/Qwen embeddings, full graph edges, per-impression/candidate predictions | Keep local/private experiment storage, subject to original data terms; never add raw data casually. |
| Best/last checkpoints, pilot ZIPs, generated folders, stdout and local test receipts | Keep local/private with SHA-256 and metadata; not in normal Git. |
| Credentials, API tokens, machine-specific private paths | Keep outside Git; do not publish. |

A file being ignored does not mean it is safe to delete. Ignored files are still required for independent verification. In particular, **do not remove the three existing pilot ZIPs in `notebooks/research_3day/`** without migrating the C01 builder/verifier references and checking hashes and availability. Raw C01/T00/T01 evidence directories stay local; public summaries must be reviewed and must not reproduce machine-specific paths or private data. The small historical E0 source-only notebook bundle is a checksum-pinned exception to the archive rule.

File đã commit vào Git không tự biến mất khi thêm `.gitignore`. The historical E0 ZIP (`results/e0_eda/mind_small_outputs_r4fixed.zip`) contains derived graphs and per-user data. On 17 Dec 2026 it was removed from the current Git index only, after the local original and a separate private backup were verified byte-for-byte. See the [E0 index](../results/e0_eda/README.md) for its hash and reconstruction evidence. Restore the archive only to an authorized local workspace; do not re-add it to Git. Existing history remains unchanged, so this is not a history purge or a guarantee that earlier copies are private. Review redistribution/data terms before release. Review the [run tracking index](../results/run_tracking/README.md) for local-only operational receipts.

## Recommended private layout / Cấu trúc kho artifact riêng đề xuất

```text
experiment-artifacts/              # outside Git, private access
├── core/
│   ├── e0_eda/
│   ├── e1_leakage/
│   ├── e2_e3/                    # historical test15, original seed outputs
│   ├── e4_ablation/
│   └── e5_subgroups/
├── extensions/
│   ├── historical_c01_pair/
│   ├── modern_seed0_validation/
│   ├── main_approved_plan/
│   └── temporal_t00_t01/
└── manifest.json                 # immutable run and archive registry
```

This is a **target layout, not a move instruction**. Keep every existing path during the ongoing runs. Before a future move, verify both source and destination and SHA-256, update builders and verification tools, check relative paths, preserve the original metadata and rerun a read-only audit.

## Per-run manifest / Quy ước metadata

Record the following for each artifact or public summary:

- experiment ID, cohort ID, method, phase (preflight/pilot/main), seed;
- dataset name/version and source/inventory fingerprint; temporal fit/evaluation cutoff;
- Git revision plus snapshot hash, config hash, text cache hash and graph fingerprint;
- runtime environment, device, trainable params, epoch budget and chosen checkpoint;
- run status, timestamps, wall time, peak memory when measured;
- aggregate metric values, candidate coverage, paired comparability and raw-score hash;
- archive basename, byte count, SHA-256 and private access location (publish a sanitized identifier only).

Do not store or expose access tokens or credentials in the manifest. Preflight or synthetic fixtures are not completed MIND fits. Keep distinct historical and modern cohorts, failed attempts and negative outcomes.

## Public-release check / Trước khi mở PR

```bash
git status --short
git diff --stat
python tools/check_repository.py --include-untracked
git diff --cached --stat
```

Stage explicit files after review, not `git add .`. GitHub's regular Git file size hard limit is 100 MiB; this repo uses a stricter 50 MiB guard for new publish candidates. Consider a private object store or suitable research archive if redistribution is permitted; Git LFS/Release is optional and needs an ownership, access and data-rights decision.

Before changing any tracked artifact or lockfile, review historical fingerprints and check reproducibility. For future releases, review personal identifiers, MIND-derived redistribution, software ownership and external-model licenses. No data, weights, Git history or existing run output was deleted in the safe cleanup.
