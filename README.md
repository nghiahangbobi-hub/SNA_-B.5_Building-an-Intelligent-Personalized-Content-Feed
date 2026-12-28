<div align="center">
  <a href="https://www.uit.edu.vn/"><img src="docs/assets/uit-logo.png" alt="UIT — University of Information Technology, VNU-HCM" width="230"></a>
  <h1>Building an Intelligent Personalized Content Feed</h1>
  <p><strong>Temporal News Recommendation with Heterogeneous Graphs</strong><br>Gợi ý tin tức cá nhân hóa trên đồ thị dị thể theo thời gian</p>
  <p>IS353.R11 · Social Network Analysis · Group 04 · UIT, 2026</p>
  <p>Supervisor / Giảng viên hướng dẫn: Trần Hưng Nghiệp</p>
  <p><a href="#research-overview--tổng-quan">Research</a> · <a href="#main-results--kết-quả-chính">Results</a> · <a href="#reproducibility--tái-lập">Reproducibility</a> · <a href="docs/README.md">Documentation</a></p>
</div>

**Bản nộp nhóm 04** · [Tái lập và kiểm tra số liệu](docs/final_reproduction.md) · [Bảng kết quả cuối](results/final/) · Kiểm tra nhanh bằng **python tools/verify_final.py** (CPU, không cần MIND).

## Research overview / Tổng quan

This project studies impression-level news ranking on **MIND-small** as a temporal link-prediction problem. THG-Rec integrates frozen semantic representations, relational message passing and gated content–graph fusion. The primary contribution is a controlled empirical comparison of graph configurations and evaluation protocols, rather than a claim of state-of-the-art recommendation performance.

Đề tài nghiên cứu xếp hạng tin ứng viên trong mỗi impression trên **MIND-small**, xem đây là bài toán dự đoán liên kết theo thời gian. THG-Rec kết hợp biểu diễn nội dung, truyền thông điệp trên đồ thị dị thể và cơ chế fusion gate. Trọng tâm là khảo sát thực nghiệm cấu trúc đồ thị, leakage và lợi ích theo nhóm người dùng/tin tức; không tuyên bố đạt SOTA.

### Research questions / Câu hỏi nghiên cứu

| ID | English | Tiếng Việt |
| --- | --- | --- |
| RQ1 | Does graph information improve ranking over strong content-only baselines under a temporal protocol? | Tín hiệu đồ thị có cải thiện xếp hạng so với đối chứng nội dung trong protocol temporal không? |
| RQ2 | Which graph configuration performs best, and which relation packages are useful? | Cấu hình đồ thị nào phù hợp, các nhóm quan hệ đóng góp ra sao? |
| RQ3 | Which user-history and news coldness groups benefit? | Nhóm độ dài History và mức độ cold/warm của tin nào hưởng lợi? |
| RQ4 | How does random splitting or future-click exposure change offline evaluation? | Chia ngẫu nhiên hoặc để lộ click tương lai ảnh hưởng metric thế nào? |

See [Midterm 2](docs/reports/midterm2.md) for the historical project commitments and original hypotheses. Xem báo cáo giữa kỳ để đối chiếu nguyên văn RQ/H; bảng trên diễn giải ngắn để định hướng người đọc.

## Main results / Kết quả chính

Selected core comparison, MIND-small internal test day **15 November 2019**, 73,152 impressions, five seeds. Mean ± sample standard deviation; source: [metrics_5seeds.csv](results/e2_e3/metrics_5seeds.csv). This is not a combination of core and newer validation pilots.

Bảng so sánh chính trên test nội bộ (MIND-small dev công khai), không trộn pilot validation hoặc protocol khác.

| Method | AUC | nDCG@10 |
| --- | ---: | ---: |
| B6 · NRMS | 0.659282 ± 0.003455 | 0.410413 ± 0.002338 |
| G0 · content only | 0.646358 ± 0.000975 | 0.398624 ± 0.001416 |
| G0_updated · augmented History | 0.647338 ± 0.001002 | 0.399383 ± 0.001318 |
| G1 | 0.652435 ± 0.005771 | 0.407244 ± 0.004231 |
| G2 | 0.657647 ± 0.008646 | 0.409530 ± 0.006457 |
| G3 | **0.675112 ± 0.003940** | 0.422574 ± 0.002887 |
| G5 · full graph | 0.670106 ± 0.005067 | **0.423073 ± 0.004562** |

G5 has the largest mean nDCG@10 in this table; G3 has the largest mean AUC. A non-significant nDCG gap does not establish equivalence. G0_updated adds personal click history at scoring time, but graph configurations differ in other inputs and model parameters; the comparison does not isolate topology alone.

G5 là phương pháp tham chiếu, không phải mô hình tốt nhất trên mọi metric. Kết quả được giới hạn ở dữ liệu offline và một ngày test. History và thời điểm xuất bản của tin có giới hạn về khả năng quan sát. Kết quả nhóm History/coldness không đồng nhất với giả thuyết ban đầu.

| Experiment | Description / Nội dung | Evidence / Minh chứng |
| --- | --- | --- |
| E0 | EDA and network structure / Phân tích dữ liệu và SNA | [Graph summaries](results/sna_models/) |
| E1 | Temporal leakage / Rò rỉ dữ liệu theo thời gian | [Results](results/e1/) |
| E2–E3 | Baselines and graph configurations / So sánh mô hình, đồ thị | [Results](results/e2_e3/) |
| E4 | Relation-package ablations / Ablation nhóm quan hệ | [Results](results/e4/) |
| E5 | History and cold/warm cohorts / Phân tích nhóm | [Results](results/e5/) |

E0/E1/E2/E3/E5 are the core commitments; E4 is recommended and its existing results cover relation packages, not every planned ablation. E6 (rolling temporal stability) and E7 (Topic/Intent nodes) are optional research beyond the core result table. See [experiment notes](docs/follow-up-experiments.md) and the [results index](results/README.md).

## Repository structure / Cấu trúc kho mã nguồn

```text
├── src/
│   ├── baselines/       # B1–B8 recommenders
│   ├── data_loader/     # MIND schema, split, prediction I/O
│   ├── evaluation/      # Ranking metrics, leakage and cohort analysis
│   ├── graphs/          # Heterogeneous graph construction
│   └── models/          # THG-Rec, fusion and model provenance
├── configs/             # Experiment and input contracts
├── scripts/             # Training, evaluation and aggregation entry points
├── notebooks/           # Reproducible Kaggle/Colab notebooks
├── tests/               # CPU-friendly regression and synthetic tests
├── data/                # Local inputs; instructions only in Git
├── results/             # Compact scientific evidence and summaries
├── docs/                # Method, protocol and reproduction guides
└── outputs/             # Generated local outputs; ignored by Git
```

The canonical code lives in `src/`. Scripts orchestrate experiments; notebooks are pinned execution wrappers, not alternative implementations. Generated snapshots and published results retain their original bytes and provenance. Cấu trúc theo chức năng, không tách thêm theo tên thành viên hoặc từng lần thử tùy ý.

## Reproducibility / Tái lập

**Prerequisites / Yêu cầu:** Python 3.12 is the documented local interpreter; use a compatible PyTorch environment. Acquire MIND-small and the required embeddings separately; dataset rights and installation details are described in [data/README.md](data/README.md). Run from the repository root.

```bash
python -m venv .venv
# Activate the virtual environment for your OS, then:
python -m pip install -r requirements.txt
python -m pytest tests -q
```

These are installation and regression-test instructions, not a claim that every environment or historical training run has been reproduced. For Kaggle, choose the documented accelerator/runtime and capture installed versions per run.

- **Dataset and protocol / Dataset và protocol:** MIND train 09–13/11/2019 → fit, 14/11 → validation; refit 09–14/11 → dev 15/11 test. Preserve impression candidates, cutoff and epoch-selection rule.
- **E0–E3 reproduction / Tái lập core:** [Step-by-step reproduction guide](docs/reproduction_guide.md).
- **Model architecture / Kiến trúc:** [THG-Rec](docs/thg-rec.md), [neural baselines](docs/neural-baselines.md), [content baseline report](docs/baselines/content_based_report.md).
- **Notebook inventory / Danh sách notebook:** [notebooks/README.md](notebooks/README.md).
- **Data and artifact handling / Quản lý dữ liệu:** [Artifact policy](docs/artifact_policy.md), [results index](results/README.md).

### Kết quả bổ sung trên ba seed / Follow-up results

| Đợt | Đối chứng cùng đợt | nDCG@10 trung bình |
| --- | --- | --- |
| E4 · bỏ nhóm quan hệ | G5 0.422234 | Bỏ thực thể 0.407457, bỏ chủ đề 0.410797 |
| Main · thay cơ chế kết hợp hoặc bộ mã hóa | G5 0.423934 | C01 0.422308, C02 0.422708, L01 0.419531 |
| Graph · Transductive | Daily 0.423934 | Hourly 0.421633 |
| Graph · Train-only | Daily 0.421487 | Hourly 0.418986 |

G5 trong Main và Transductive Daily dùng chung ba checkpoint. E3 dùng năm seed và có trung bình 0.423073. Chỉ so sánh theo cặp trong từng đợt. Graph thay đổi dữ liệu lúc học, cả hai nhánh cùng chấm trên đồ thị mở rộng. Cập nhật theo giờ giảm nDCG@10 ở cả ba seed của mỗi nhánh. Kiểm định đổi dấu hai phía cho p = 0.25 trước hiệu chỉnh. Xem [quy trình và giới hạn](docs/final_reproduction.md).

Main tests coverage-aware gating (C01), relation attention (C02) and a frozen Qwen encoder (L01). None improved mean nDCG@10 over their matched G5. [Earlier experiment plan](docs/experiments/research_extensions.md).

## Citation, attribution and collaboration / Trích dẫn và đóng góp

This is a student research project by Group 04, University of Information Technology, VNU-HCM. See [CITATION.cff](CITATION.cff) for provisional software citation metadata and [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow. Author order follows Midterm 2; confirm final publication authorship with the group.

Đây là công trình học phần; chưa có DOI hoặc xác nhận xuất bản. Mô hình, dataset, embedding và thư viện bên ngoài giữ nguyên điều khoản của nguồn gốc. Quyết định giấy phép mã nguồn phải được nhóm/chủ sở hữu quyền xác nhận; không tự suy diễn từ việc repo xuất hiện trên GitHub.
