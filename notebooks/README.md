# Notebook inventory / Danh mục notebook

| Directory | Purpose / Mục đích |
| --- | --- |
| [e0_eda](e0_eda/) | EDA/SNA Colab workflow |
| [e3_thg](e3_thg/) | Historical core validation, five test seeds and paired-history aggregation |
| [research_3day](research_3day/) | Pinned C01/C02/L01 handoff and cache notebook |
| temporal_graph/ (local development) | Separate T00/T01 temporal schedule pilots; include in a future reviewed change when ready |

Canonical implementations live in `../src` and `../scripts`. Several notebooks embed a source snapshot and a checksum for offline Kaggle execution; these are intentional replication assets, not redundant copies to delete or reformat. Results should not be saved into notebook outputs.

Các notebook thực nghiệm đang dùng phải giữ nguyên snapshot và hash. Không chạy lại builder trên snapshot đã dùng để tái lập lịch sử. Check default mode, input, resource budget and run contract before executing. In particular, review the local owner-specific C01 notebook because its default `RUN_PILOT` can initiate training if manually executed.

Three locally retained pilot ZIPs currently sit beside their C01 builder/verifier; Git ignores those archives. Do not move them until those tools can accept explicit artifact paths. See [artifact policy](../docs/artifact_policy.md).

For the optional local CPU verification helper, provide your own input directory without hard-coding a personal path: `python notebooks/research_3day/verify_huy_c01.py --input-root <private-input-directory>`. It executes a CPU preflight and additional checks; run only when intended. The separate `--post-only` mode uses an existing local receipt. The portability change has not rerun the original experiment.
