# T01 — Học với graph cập nhật theo giờ

Huy chọn triển khai riêng hướng graph theo thời gian, ưu tiên chất lượng gợi ý và chấp nhận chạy chậm hơn. Mã mới dùng G5/MiniLM và snapshot theo giờ. Đây là biến thể nghiên cứu mới, không ghép C01, C02, Qwen hoặc thay trọng số cạnh. Chưa có kết quả ranking MIND hay GPU mới từ triển khai này.

## Thay đổi thực nghiệm

| Method | Graph khi training | Thứ tự training |
|---|---|---|
| G5 lịch sử | History cố định | Shuffle toàn bộ examples mỗi epoch |
| T00 | History cố định | Theo giờ tăng dần, shuffle examples trong giờ |
| T01 | History + clicks nguồn trước đầu giờ | Giống T00 |

T00 là đối chứng để tách tác dụng cập nhật graph khỏi thay đổi thứ tự minibatch. Chênh lệch T01–T00 là so sánh chính của hướng mới. Pilot G5 cũ chỉ là tham chiếu vì khác source snapshot và thứ tự training; không gọi một so sánh với G5 cũ là phép cặp kiểm soát hoàn toàn.

Ví dụ, để train các impression từ 10:00 đến trước 11:00, graph chỉ được thêm sự kiện impression trước 10:00. Click trong giờ đó chỉ được dùng làm nhãn loss và trở thành cạnh ở giờ sau. Mọi sự kiện có timestamp đúng đầu giờ đều bị loại khỏi graph của giờ đó. Các impression nhiều positive không có thứ tự click xác định vẫn ngắt chuỗi R4, theo implementation G5.

R1/R4 được cập nhật; R2/R3/R5, node IDs, nội dung và static History giữ nguyên chính sách P-T của G5. Node/metadata vẫn là transductive. Không tự suy diễn thời gian xuất bản hay timestamp của History. Thời gian sự kiện dùng timestamp impression, không tuyên bố biết thời gian click thật.

Scoring validation14 dùng toàn bộ clicks nguồn09–13 trước cutoff14, không cập nhật từ nhãn validation hoặc sự kiện ngày14. Evaluator, candidate order và cutoff ngoài giữ nguyên `gts_clean`. Code runner vẫn có khả năng score test theo CLI chung, nhưng hai notebook bàn giao chỉ cho phép seed0 validation Pilot/preflight; chưa khóa hoặc chạy Main mới.

## Cấu hình

- T01: `configs/t01_hourly.yaml`, ID `t01-hourly-prefix-pt-v1`.
- T00: `configs/t00_history_hourly.yaml`, ID `t00-history-hourly-control-pt-v1`.
- Seed0, 3 epoch cho Pilot, best validation nDCG@10, hòa chọn epoch sớm nhất.
- MiniLM cache384, hidden256, heads16, layers2, dropout0.2, batch64, Adam1e-4, negative ratio4, History50, R4 top-k10, entity confidence0.
- Không thêm trainable parameters. Không đổi encoder/loss/negative sampling/metric policy.

Snapshot theo giờ là lựa chọn thiết kế mới đã công khai. Nó chưa được xác nhận tối ưu hoặc tốt hơn snapshot ngày. Không tự tăng epoch, tìm bucket size trên test hoặc chấm test để chọn hướng.

## Cache và tài nguyên

Mỗi bucket có example được dựng toán tử sparse một lần trên CPU, ghi NPZ nén vào scratch. Các epoch sau đọc lại CSR và transpose, kiểm SHA-256 trước sử dụng. R1/R4 cập nhật tăng dần từ source events; không dựng lại node set hoặc đọc lại news/entity files theo từng minibatch. Toán tử nội dung được giữ chung, chỉ đổi bốn toán tử động của giờ hiện tại. Graph History tham chiếu và graph scoring vẫn tồn tại cùng các toán tử của giờ hiện tại.

Không cache embedding có gradient qua optimizer steps. Không giảm layers/hidden/batch hoặc dùng mixed precision để đổi lấy tốc độ. Cache scratch không đưa vào ZIP kết quả, nhưng manifest/checksum và fingerprint từng prefix được lưu để tái dựng và kiểm tra. Cache theo giờ có thể tốn CPU, disk I/O và GPU RAM hơn G5; chưa có benchmark GPU đầy đủ, không cam kết runtime hay mức tăng nDCG.

## Nhóm tự chạy trên Kaggle

1. Import `notebooks/temporal_graph/huy-t01-hourly-pilot-seed-0.ipynb`.
2. Add Input duy nhất: `dienquochuy/c01-pilot-inputs-20261212-183616`, Version1. Không cần upload source ZIP/cache Qwen hoặc input bổ sung.
3. Mặc định `MODE="preflight"`, CPU, Internet off. Run All kiểm input/cache/source/config và tạo ZIP receipt, không train. Preflight này chưa dựng toàn bộ CSR giờ hoặc kiểm CUDA.
4. Khi Huy tự quyết định chạy Pilot: chọn T4, đặt `MODE="pilot"`; giữ seed0/3epoch, Save Version → Save & Run All. Notebook kiểm phiên bản các package với Pilot cũ trước khi fit. `train.log` có tiến độ dựng cache và epoch.
5. Chạy notebook `huy-t00-history-control-seed-0.ipynb` bằng cùng môi trường/budget để lấy đối chứng T00. Mỗi version một fit. Thứ tự chạy hai method không ảnh hưởng định nghĩa snapshot; mỗi fit khởi tạo mới.
6. Tải ZIP và `.zip.sha256`. Chỉ nhận kết quả khi receipt `COMPLETED`, exit0, đủ metrics/scores/checkpoints và checksum hợp lệ.

Không mở rộng runner/freeze/summarizer bốn method cũ để nhận nhầm T00/T01. Sau Pilot mới phải review chất lượng/cost rồi thiết kế plan riêng. Notebook C01 và ba notebook bốn-Pilot cũ giữ source nhúng cũ, không được build lại bằng generator cũ trong đợt này.

## Artifact và kiểm chứng

Artifact fit chung vẫn gồm run contract, provenance, epoch log, graph summary, candidate scores, overall/group/per-impression metrics, best/last checkpoint. Thêm `temporal_schedule.json` lưu từng cutoff, số source impressions, fingerprint cạnh, cache SHA và thời gian/dung lượng dựng cache. Run contract/checkpoint chứa mode, ordering, source-event hash và schedule hash.

Kết quả kiểm tra thực tế nằm trong `evidence/`:

- `initial_cpu_tests.log/xml`: lượt đầu, gồm lỗi fixture thiếu TransE ở các test mới; 67 test hồi quy cũ qua. Có cảnh báo sparse CSR và cảnh báo decode từ subprocess test Windows cũ.
- `prefix_order_fix_tests.log`: lượt trung gian phát hiện thứ tự cạnh đảo chưa canonical; đã sửa bằng cùng `_edge_array` của G5.
- `temporal_tests.log/xml`: kết quả cuối của 11 test mới, gồm prefix so với full rebuild, current-hour/future-label isolation, evaluation-label invariance, multiclick break, sparse cache, tamper rejection, matched example/RNG/parameters và CLI synthetic train/evaluate/checkpoint.
- `real_mind_prefix_audit.json/log`: audit CPU các prefix trên dữ liệu MIND thật, có đối chiếu độc lập ở các cutoff chọn trước; không training.
- `t01_notebook_preflight.json/log`, `t00_notebook_preflight.json/log`: thực thi cell preflight CPU từ source nhúng trên input thật, compile code và kiểm ZIP.

Chỉ những receipt đã tồn tại và có status PASS mới là bằng chứng đã hoàn tất. Không dùng metric synthetic làm kết quả MIND. CUDA, tốc độ/RAM/disk của cache đầy đủ và ranking gain cần đo trong Pilot Kaggle do nhóm tự chạy.
