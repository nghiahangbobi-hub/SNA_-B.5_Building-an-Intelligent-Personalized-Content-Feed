# Documentation / Tài liệu nghiên cứu

| Role / Mục đích | Document |
| --- | --- |
| Final report / Bản nộp | [Kiểm tra số liệu, thực nghiệm và cách tái lập](final_reproduction.md) |
| Historical research commitment / Cam kết giữa kỳ | [Midterm 2 Markdown](reports/midterm2.md) |
| Architecture / Kiến trúc | [THG-Rec](thg-rec.md) |
| Baselines / Đối chứng | [Neural baselines](neural-baselines.md), [content-baseline report](baselines/content_based_report.md) |
| Experiment guide / Hướng dẫn tái lập | [Reproduction guide](reproduction_guide.md) |
| E1–E5 analysis / Phân tích | [Follow-up experiments](follow-up-experiments.md) |
| Extension plan / Kế hoạch mở rộng | [72-hour handoff](experiments/research_extensions.md), [historical status](archive/research_3day_status.md) |
| Data and results / Dữ liệu và kết quả | [Data](../data/README.md), [results](../results/README.md), [artifact policy](artifact_policy.md) |

Historical reports are kept as historical records. When a later experiment changes the code, use a new revision/contract instead of updating the old artifact or notebook snapshot in place.

Tài liệu điều phối và log kiểm tra máy cá nhân không thay thế báo cáo nghiên cứu. Đưa bảng tổng hợp đủ provenance lên Git; lưu raw logs và data ngoài vòng commit. Không buộc người đọc phải đi theo tên thành viên hay một đợt chạy GPU cụ thể để hiểu thiết kế chính.

## Historical path migration (17 Dec 2026)

| Former location at `517f9fe` | Current location |
| --- | --- |
| `midterm2.md` | [Midterm 2](reports/midterm2.md) |
| `docs/phuc/REPORT_PHUC.md` | [Content-based baseline report](baselines/content_based_report.md) |
| `results/phuc/` | [Content-based baseline evidence](../results/baselines/content_based/) |
| `docs/research_3day.md` | [Research extensions](experiments/research_extensions.md) |
| `docs/research_3day_status.md` | [Historical handoff status](archive/research_3day_status.md) |

The migration changes paths, not research findings. Pinned historical notebook snapshots remain unchanged. The original versions can be retrieved from the cited revision.
