<div align="center">
  <a href="https://www.uit.edu.vn/">
    <img src="docs/assets/uit-logo.png" alt="UIT — University of Information Technology, VNU-HCM" width="380">
  </a>

  <h3>TRƯỜNG ĐẠI HỌC CÔNG NGHỆ THÔNG TIN</h3>
  <p>Đại học Quốc gia Thành phố Hồ Chí Minh</p>

  <h1>Building an Intelligent<br>Personalized Content Feed</h1>
  <p><strong>Temporal News Recommendation with Heterogeneous Graphs</strong></p>
  <p>
    Combining semantic content representations, relational message passing,<br>
    and gated fusion for personalized news ranking on MIND-small.
  </p>

  <p>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=flat&amp;logo=python&amp;logoColor=white" alt="Python 3.12">
    <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat&amp;logo=pytorch&amp;logoColor=white" alt="PyTorch 2.x">
    <img src="https://img.shields.io/badge/Embeddings-MiniLM-3867A6?style=flat" alt="MiniLM embeddings">
    <img src="https://img.shields.io/badge/Dataset-MIND--small-0078D4?style=flat" alt="MIND-small dataset">
    <img src="https://img.shields.io/badge/Kaggle-Notebooks-20BEFF?style=flat&amp;logo=kaggle&amp;logoColor=white" alt="Kaggle notebooks">
  </p>

  <p><strong>IS353.R11 · Social Network Analysis · Group 04 · 2026</strong></p>
  <p>Supervised by Trần Hưng Nghiệp</p>
  <p>
    <a href="#research-overview">Overview</a> ·
    <a href="docs/thg-rec.md">Architecture</a> ·
    <a href="docs/neural-baselines.md">Baselines</a> ·
    <a href="notebooks/e3_thg/">Kaggle Notebooks</a>
  </p>
</div>

## Research Overview

Personalized news recommendation requires understanding both article content and evolving user interests. This project studies **impression-level candidate ranking as temporal link prediction**, using MIND-small interactions and news metadata under a global temporal evaluation protocol.

The implemented **THG-Rec** framework combines frozen MiniLM text embeddings, a relational graph neural network, and gated content–graph fusion. Its graph configurations capture user–news interactions, sequential news transitions, entity associations, and category structure. Training and scoring use separate graph snapshots; in the clean temporal protocol, scoring incorporates only impression clicks observed before the evaluation day's cutoff.

The research focuses on three questions:

- **Graph structure:** How do different relation sets affect ranking when the content backbone and evaluation protocol are held fixed?
- **Temporal validity:** How does access to future interactions influence offline evaluation?
- **Recommendation behavior:** How do graph signals affect users and news with different amounts of observed history?

Implementation details are documented in the [THG-Rec guide](docs/thg-rec.md). The [project report](midterm2.md) records the research motivation and original proposal; the [current research handoff](docs/research_3day.md) separately documents the C01/C02/L01 extensions and their experimental plan.

## Project Resources

- **Đợt chạy C01/C02/LLM trong 72 giờ (15–18/12/2026):** bắt đầu tại [hướng dẫn và phân công](docs/research_3day.md). Notebook riêng cho Hoàng, Phúc, Nhiệm nằm trong [`notebooks/research_3day/`](notebooks/research_3day/), kèm source mới có checksum; mặc định preflight. Xem [trạng thái kiểm tra](docs/research_3day_status.md).
- [PHUC-01–05: Evaluation, Baselines & Results](docs/phuc/REPORT_PHUC.md)
- [B5–B8: LightGCN, NRMS và Late Fusion](docs/neural-baselines.md)
- [Tổng hợp E1–E5 và các kết quả còn thiếu](docs/follow-up-experiments.md)

## Tái lập thí nghiệm

Chạy lệnh Python từ thư mục gốc của repo. Cài thư viện bằng `python -m pip install -r requirements.txt`. Thí nghiệm dùng MIND-small. Trong protocol temporal của dự án, dữ liệu train công khai được chia tiếp thành giai đoạn huấn luyện 09–13/11 và validation 14/11. Dữ liệu dev công khai ngày 15/11 là test.

### E0, baseline và E1

- **E0.** Giải nén MIND-small vào `data/MINDsmall_train` và `data/MINDsmall_dev`, rồi chạy `python -m scripts.run_e0_eda --data-dir data --output-dir outputs/e0`. Output gồm bảng split, thống kê theo ngày và 6 giờ, dữ liệu quan hệ và thống kê đồ thị.
- **B1–B4 và E1.** Xem [báo cáo và manifest của Phúc](docs/phuc/REPORT_PHUC.md). Đặt dữ liệu train/dev tại `data/raw/train` và `data/raw/dev`. Chạy B1/B2 bằng `scripts.run_baselines` trước khi chạy `scripts.run_e1_leakage`. Truyền thư mục output B1/B2 cho `--reference-dir` của E1. Dùng `python -m scripts.run_e1_leakage --help` để xem các đường dẫn output bắt buộc. Runner E1 hiện hỗ trợ B2 Popularity.
- **B5–B8.** Xem [hướng dẫn baseline neural](docs/neural-baselines.md) để chuẩn bị GloVe, cache PLM và chạy từng mô hình.

### E2/E3 trên Kaggle

| Notebook | Công dụng |
| --- | --- |
| [`thg_e3_validation_kaggle.ipynb`](notebooks/e3_thg/thg_e3_validation_kaggle.ipynb) | Kiểm tra các cấu hình đồ thị trên validation |
| [`paired_history_kaggle.ipynb`](notebooks/e3_thg/paired_history_kaggle.ipynb) | Chọn số epoch trên validation, có B6, và xuất `validation_epochs.json` |
| `notebooks/e3_thg/kaggle-thg-seed-{0,1,2,3,4}/` | Mỗi thư mục có một notebook test và `kernel-metadata.json` cho Kaggle CLI |
| [`paired_history_results.ipynb`](notebooks/e3_thg/paired_history_results.ipynb) | Tổng hợp test 5 seed và kiểm định ghép cặp, gồm G5 so với G3 |

Cả năm gói test đều dùng cùng MIND-small, GloVe, mã nguồn ghim tại `25eb23b` cùng bản vá paired history, và số epoch đã chọn trên validation: G0 6, G1 6, G2 7, G3 7, G5 9 và B6 5. Các giá trị này lấy từ [lượt test seed 0](https://www.kaggle.com/code/dienquochuy/thg-test-seed-0/notebook). Nếu chọn lại epoch, cập nhật đồng nhất tất cả gói trước khi chạy một loạt thí nghiệm mới.

Sau khi xác thực Kaggle CLI, chạy ví dụ dưới đây từ gốc repo. Đổi `$Seed` để chạy seed khác. Bản sao tạm giữ cấu hình chia sẻ trong repo ở dạng mẫu. Giữ thông tin xác thực ngoài repo.

```powershell
$Seed = 3
$KaggleUser = 'your-kaggle-username'
$Package = Join-Path $PWD "notebooks/e3_thg/kaggle-thg-seed-$Seed"
$RunDir = Join-Path ([IO.Path]::GetTempPath()) ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $RunDir | Out-Null
Copy-Item -Path (Join-Path $Package '*') -Destination $RunDir

$MetadataPath = Join-Path $RunDir 'kernel-metadata.json'
$Metadata = Get-Content -LiteralPath $MetadataPath -Raw | ConvertFrom-Json
$Metadata.id = "$KaggleUser/thg-cli-test-seed-$Seed"
$Metadata | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath $MetadataPath -Encoding ASCII

kaggle kernels push -p $RunDir --accelerator NvidiaTeslaT4
kaggle kernels status "$KaggleUser/thg-cli-test-seed-$Seed"
```

Khi trạng thái hoàn tất, tải output bằng `kaggle kernels output "$KaggleUser/thg-cli-test-seed-$Seed" -p "outputs/thg-seed-$Seed"`. Giữ cấu trúc các thư mục mô hình và file `per_impression/per_impression.csv`.

Để tổng hợp, mở `paired_history_results.ipynb` trên Kaggle, thêm output test của cả năm seed làm input và chạy trên CPU. Notebook kiểm tra mỗi cấu hình có đủ 73.152 impressions và các khóa impression khớp nhau. Output gồm `metrics_by_seed.csv`, `metrics_5seeds.csv`, `paired_tests.csv` (hiệu chỉnh Holm), `group_deltas.csv` và `candidate_recall_10.csv`.
