# Chạy C01, C02 và LLM trong 72 giờ

Bắt đầu ngày **15/12/2026**, hạn **18/12/2026 cùng giờ bắt đầu**, múi giờ Việt Nam (UTC+7). Mục tiêu là hoàn tất code, pilot, 12 lượt chạy chính và bảng kết quả trong 72 giờ. Thời gian queue, quota và lỗi GPU vẫn có thể ảnh hưởng tiến độ; kiểm tra runtime ngày đầu để xác nhận kế hoạch.

## Việc mỗi bạn bắt đầu ngay

| Người | Notebook trong `notebooks/research_3day/` | Trong 24 giờ đầu | Chạy chính sau khi khóa plan |
|---|---|---|---|
| Hoàng | `hoang_seed0.ipynb` | Preflight, G5 và C01 pilot seed0, mỗi fit 3 epoch | Seed0: G5, C01, C02, L01 |
| Phúc | `phuc_seed1.ipynb` | Preflight, C02 pilot **seed0**, kiểm tra loss/VRAM/runtime | Seed1: G5, C01, C02, L01 |
| Nhiệm | `nhiem_cache_llm.ipynb`, rồi `nhiem_seed2.ipynb` | Tạo cache Qwen một lần, chia sẻ; L01 pilot **seed0** | Seed2: G5, C01, C02, L01 |
| Huy | Máy local | Review đủ 4 pilot, khóa plan, thu artifact và tổng hợp | Đối chiếu 12 fit; báo cáo mọi method kể cả giảm điểm |

Đây là bảng giao việc để nhóm sử dụng; hệ thống chưa gửi tin nhắn cho thành viên. Mỗi người tự thao tác tài khoản Kaggle của mình. Không cần đưa `kaggle.json` vào repo hoặc notebook. Kiểm tra run seed1 cũ trước khi chạy lại; kết quả lịch sử khác phiên bản source không tự thay thế pilot/main mới.

## Lịch 3 ngày và đầu ra

| Mốc | Công việc và điều kiện xong |
|---|---|
| T+0–6h | Mọi người tải notebook, Add Input, preflight; Nhiệm bắt đầu cache LLM. Ghi số dư quota và loại GPU thực tế. |
| T+6–24h | Hoàn thành G5/C01/C02/L01 validation14 seed0; kiểm tra checkpoint tải lại được, score hữu hạn, cùng dữ liệu, source, cache và candidate keys. Ghi wall time/peak VRAM. Review validation, không mở test15 để chọn hướng. |
| T+24–48h | Khóa `main_plan.json`, mặc định đề xuất 9 epoch; train lại từ đầu trên 09–14 và chấm test15. Ba người chạy theo seed; từng Save Version chỉ một method. Tải artifact sau từng fit. |
| T+48–60h | Thu đủ 12 ZIP. Chỉ chạy lại ô bị lỗi, giữ nguyên seed/config/plan; giữ bản lỗi để truy vết. |
| T+60–72h | Kiểm checksum/candidate keys, xuất mean ± SD, ba so sánh với G5, chỉnh Holm, viết kết quả và giới hạn. Chốt trước hạn. |

90 GPU giờ chỉ là giả định cũ. Chỉ nhập số dư vừa kiểm tra. Ước tính từ pilot dùng hệ số dự phòng 1,35; không bảo đảm thời gian queue hoặc phần tăng train09–14. Nếu main từng fit dự kiến quá dài cho session, dừng ở review và điều chỉnh đồng nhất trước khi mở test. Không cắt epoch riêng cho một model để kịp hạn.

## Cách chạy trên Kaggle web

1. Import notebook tương ứng. Notebook chứa sẵn source mới và checksum, không cần GitHub hay source ZIP khác trong môi trường Kaggle.
2. Add Input chứa `mind_raw.zip` và `minilm_cache.zip` từ bộ `Kaggle_Shared_Inputs.zip` đã bàn giao. Có thể dùng nguyên bộ ZIP hoặc nội dung đã giải nén. Chỉ mount một bản của mỗi input. `source_snapshot.zip` cũ trong bộ input không được dùng.
3. Giữ dataset/notebook private. Với notebook train: Internet off, `MODE="preflight"`, chưa cần GPU. Preflight kiểm toàn bộ file MIND, policy/cache hash và coverage. L01 cần cache Qwen hoàn chỉnh nên chỉ preflight sau khi Nhiệm cung cấp.
4. Khi chạy pilot, chọn T4 GPU, `MODE="pilot"`, **SEED=0** cho mọi method. Điền `REMAINING_GPU_HOURS`, `TIMEOUT_HOURS` phù hợp session; timeout mặc định 5 giờ. Mỗi Save Version → Save & Run All là một fit. Hoàng chạy G5 rồi C01 bằng hai version; Phúc chạy C02; Nhiệm chạy L01. Không chạy nhiều fit cạnh tranh cùng một GPU.
5. Tải ZIP ở Output sau mỗi lần. Chỉ đánh dấu xong khi `execution.json` có `status=COMPLETED`, `exit_code=0`, đủ artifact và checksum hợp lệ. Preflight pass không đồng nghĩa train xong.
6. Huy giải nén 4 pilot, xem log/loss/VRAM, validation curve và cấu hình. Chạy lệnh khóa plan bên dưới, chia sẻ cùng **một** file `main_plan.json` cho cả ba người. Nếu sửa source sau pilot phải đánh giá lại và chạy lại các pilot bị ảnh hưởng; runner từ chối source khác.
7. Main: Add Input chứa `main_plan.json`; đổi `MODE="main"`, `SEED=MAIN_SEED`. Lần lượt chạy METHOD G5, C01, C02, L01; mỗi fit một version. Mọi owner/seed phải chạy đủ 4 method, cùng môi trường trong khả năng có thể. Upload cache LLM dùng chung cho cả ba, không tạo cache riêng cho từng seed.

### Cache LLM: Nhiệm chạy một lần

Trong `nhiem_cache_llm.ipynb`: chạy preflight CPU trước. Bật Internet, bỏ comment hai dòng cài thư viện trong cell cài đặt, chạy cell đó. Bật GPU, đặt `MODE="cache"` và điền quota, Save & Run All. Chỉ cache notebook cần thư viện Transformers; notebook train L01 chỉ đọc NumPy cache, không tải model.

Output chứa thư mục `llm_cache/` và `llm_cache.zip`. Giữ đủ `manifest.json`, `news_ids.json`, `embeddings.npy`, `cache_reference.json`; upload **llm_cache.zip** thành private dataset, chia sẻ quyền đọc cho Hoàng/Phúc/Huy. Cache thiếu news, sai policy, sai hash hoặc fixture sẽ bị từ chối. Chưa có cache Qwen thật trong repo.

L01 dùng Qwen/Qwen3-Embedding-0.6B revision `e692b5a16e45607c7e85d81c53e944ac90e6260a`, frozen, title + '. ' + abstract, giới hạn 256 token, thêm endoftext rồi last-token pooling, lấy 384 chiều đầu và chuẩn hóa. Đây là phép thay encoder; không phải fine-tune hay đóng góp LLM mới. Hướng pooling và kích thước tùy chỉnh dựa trên [model card đúng revision](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B/blob/e692b5a16e45607c7e85d81c53e944ac90e6260a/README.md); giới hạn token/384 chiều là lựa chọn thí nghiệm của nhóm.

## Khóa plan và tổng hợp trên máy có Python

Chạy từ thư mục gốc repo; cài `requirements.txt`. Đặt kết quả giải nén ngoài thư mục code, hoặc dưới `outputs/research/` (không commit artifact nặng).

```powershell
python -m scripts.freeze_research_plan --pilots outputs/research/pilot_G5 outputs/research/pilot_C01 outputs/research/pilot_C02 outputs/research/pilot_L01 --reviewer Huy --available-hours 90 --epochs 9 --output outputs/research/main_plan.json
```

Thay **90** bằng tổng quota đã kiểm tra thực tế. Bốn thư mục phải có `execution.json` và `fit/`, không trỏ thẳng vào `fit/`. Nếu validation chưa có dấu hiệu hội tụ ở epoch3, review ngân sách/epoch trước khi freeze. Script kiểm đủ 4 pilot, cùng seed/source/data, artifact nguyên vẹn và ngân sách dự kiến. `reviewer` là tên người đã đọc các kết quả, không thay thế việc review.

```powershell
python -m scripts.summarize_research outputs/research/main_* --output-dir outputs/research/summary
```

Trong PowerShell, wildcard cho Python có thể không được mở rộng. Nếu vậy dùng:

```powershell
$runs = Get-ChildItem -Directory outputs/research/main_* | Select-Object -ExpandProperty FullName
python -m scripts.summarize_research @runs --output-dir outputs/research/summary
```

Script yêu cầu đủ 12 fit, cùng plan/source/data và thứ tự candidate; không gộp C01/C02 vào cùng nhãn G5. Xuất nDCG@10/AUC/MRR/nDCG@5 theo seed; primary là nDCG@10, ba so sánh C01–G5/C02–G5/L01–G5 được điều chỉnh Holm. Kiểm định sign-flip hai phía ở cấp seed với 3 seed có p nhỏ nhất 0,25: kết quả chỉ mang tính thăm dò, không dùng hàng chục nghìn impressions để giả tăng số lần huấn luyện độc lập.

## Cấu hình và bằng chứng

| Method | Config | Khác biệt so với G5 |
|---|---|---|
| G5 | `configs/g5_reference.yaml` | Reference MiniLM, tổng quan hệ gốc |
| C01 | `configs/c01_mvp.yaml` | Gate context 3 news + 1 user; thêm 1.024 weight tại d=256, khởi tạo 0 |
| C02 | `configs/c02_node.yaml` | Attention theo node/relation, mask quan hệ không có cạnh; K_v × softmax để khởi tạo khớp tổng gốc |
| L01 | `configs/l01_qwen.yaml` | Cache Qwen frozen384, gate/quan hệ gốc |

Không ghép ba method và không thêm HGT trong đợt 72 giờ này. Giữ graph, split, loss, negative sampling, optimizer và evaluator chung. Artifact mỗi fit gồm score theo candidate, per-impression metrics, run contract, provenance, epoch log, best/last checkpoint và checksum. Last checkpoint giữ optimizer/RNG theo epoch; CLI hiện chưa hỗ trợ resume, không tự tiếp tục một fit main dở dang bằng lệnh đổi cấu hình.

Kiểm tra local:

```powershell
python -m pytest tests/test_thg_rec.py tests/test_thg_graph.py tests/test_research_extensions.py -q -p no:cacheprovider
python -m scripts.build_research_handoff
```

Sau mọi sửa source/config, chạy lại kiểm tra cần thiết và build notebook trước khi chia sẻ. Notebook chứa snapshot nên `git pull` riêng không cập nhật notebook đã import lên Kaggle. Không dùng `scripts.summarize_thg` cũ cho nhóm C01/C02 vì script đó nhóm theo graph/encoder.

Trạng thái bàn giao và kiểm tra thực tế ở [research_3day_status.md](../archive/research_3day_status.md). Không có kết quả GPU C02/L01 mới được khẳng định chỉ từ test local.
