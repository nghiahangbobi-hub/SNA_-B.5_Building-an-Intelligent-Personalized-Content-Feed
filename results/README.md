# Results / Kết quả thực nghiệm

This directory holds compact, versioned evidence for offline experiments. Numerical tables are not interchangeable across dataset splits, source snapshots, epochs or leakage protocols.

| Directory | Research purpose / Mục đích | Scope |
| --- | --- | --- |
| [final/](final/) | Bảng đối chiếu bản nộp, E1–E5 và các đợt bổ sung | [Tái lập và giới hạn](../docs/final_reproduction.md) |
| [e0_eda](e0_eda/) | E0 data analysis | Historical derived archive kept local; SHA-256 and reconstruction references in the E0 index |
| [sna_models](sna_models/) | Graph structure and SNA | Summaries/figures for graph configurations |
| [e1](e1/) | Leakage comparison | Clean/static/random; matched overlap kept separate |
| [e2_e3](e2_e3/) | Main and graph comparison | Core test15; per-seed and aggregate metrics |
| [e4](e4/) | Ablation | Relation-package runs/three-seed aggregation |
| [e5](e5/) | Cohort analysis | History, clicked-news coldness/category |
| [baselines/content_based](baselines/content_based/) | Historical evaluation/baseline artifacts | Original handoff and manifests (formerly `results/phuc/`; pinned notebooks retain original references) |
| [reproducibility](reproducibility/) | Historical reconstruction records | Exact-byte evidence |
| [run_tracking](run_tracking/README.md) | Selected historical queue provenance | Operational provenance, not new results |

Large historical seed folders under `e3_thg/` are **local only**. Full candidate scores, checkpoint weights, raw pilot/main ZIPs and machine-specific logs are stored separately from versioned summaries. Retain these files locally; they are evidence, not disposable caches.

Core test15 results, validation14 pilots and synthetic tests must never be merged into a single numerical ranking. Add new compact public aggregate files only with source/config/data and cohort identifiers, then preserve raw artifacts privately.

Các file đã công bố phải giữ nguyên byte hoặc có bản sửa với provenance rõ ràng. Xem [artifact policy](../docs/artifact_policy.md) và [research overview](../README.md).
