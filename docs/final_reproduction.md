# Tái lập kết quả cuối của nhóm 04

Chạy từ gốc mã nguồn có README.md. Trong gói nộp, giải nén SourceCode.zip vào thư mục SourceCode cùng cấp với Evidence. Dùng Python 3.12. CSV dùng dấu chấm thập phân. Các bảng trong báo cáo làm tròn sau khi tính chênh lệch.

## 1. Kiểm tra bảng điểm trong vài giây

~~~sh
python tools/verify_final.py
python -m unittest tools.test_check_repository tools.test_verify_final
~~~

Không cần GPU, thư viện ngoài hay tệp dữ liệu gốc. Dòng thành công dự kiến là **PASS  E3 G5 0.423073 | Main G5 0.423934 | Train-only Hourly 0.418986**.

Công cụ tính lại trung bình và SD mẫu của bảy mô hình E2–E3 qua năm seed, bốn phép bỏ nhóm quan hệ E4 và hai đợt bổ sung. Công cụ ghép seed trước khi tính các chênh lệch nDCG@10, kiểm định đổi dấu và hiệu chỉnh Holm riêng từng họ Main, Graph. Các kiểm tra bổ sung đối chiếu số lượt, lịch sử và bản ghi thử mốc giờ. Muốn xác minh điểm từng ứng viên và CI theo người dùng phải có tệp dự đoán gốc hoặc chạy lại mô hình.

| Câu hỏi / trang báo cáo | Tệp dưới results/ | Cách đọc |
| --- | --- | --- |
| Tập chấm và mạng, tr. 5–7, 10 | final/A2_split_statistics.csv, final/e0_e3_graphs.csv | Đồ thị hai giai đoạn có phạm vi khác nhau |
| Bảng 7–8, tr. 9 | e2_e3/metrics_by_seed.csv, e2_e3/paired_tests.csv, final/E2_E3/baselines.csv, final/E2_E3/cluster.csv | E3 dùng seed 0–4. Kiểm định theo lượt và CI theo người dùng khác đơn vị |
| Rò rỉ và ví dụ, tr. 10 | final/E1/protocols.csv, final/Graph/cases.csv | E1 có lượt học riêng. Trường hợp minh họa được chọn sau chấm |
| E4 và E5, tr. 11 | final/E4/by_seed.csv, e5/, final/e5_interactions.csv | Mốc E4 là 0.422234. E5 so sánh G5 với G0_updated |
| Bảng 12–13 và A1, tr. 12, 16 | final/Graph/ và final/Main/ | Mỗi thư mục có by_seed.csv, summary.csv, contrasts.csv và audit.json. G5 Main trùng checkpoint với Transductive Daily |

## 2. Kiểm thử CPU

~~~sh
python -m venv .venv
~~~

Kích hoạt bằng **.venv\Scripts\Activate.ps1** trên PowerShell hoặc **source .venv/bin/activate** trên Linux. Sau đó chạy các lệnh sau.

~~~sh
python -m pip install -r requirements.txt
python -m pytest tests -q
python -I ../Evidence/Code/check_time.py
python tools/run_final_graph.py --code ../Evidence/Code --mode smoke
~~~

Lệnh cuối cần thư mục Evidence trong gói nộp. SHA-256 của frozen.zip được kiểm tra trước khi nạp mã. Kiểm thử dùng bốn tin mô phỏng, huấn luyện một bước ở mỗi nhánh và thử chuyển trọng số, lượt có nhiều click, phản hồi theo giờ và xuất tệp. Kết thúc bằng SMOKE_PASS. Môi trường kiểm tra của nhóm dùng Python 3.12.10 và PyTorch 2.10.0+cpu. Xem phiên bản đầy đủ tại Evidence/environment_cpu.txt trong gói nộp.

## 3. Chạy lại với dữ liệu thật

1. Chuẩn bị [MIND-small](https://msnews.github.io/) theo [hướng dẫn dữ liệu](../data/README.md). Bên dưới data/raw/train và data/raw/dev, mỗi thư mục cần behaviors.tsv, news.tsv và entity_embedding.vec. Đối chiếu sáu mã SHA-256 trong Evidence/Code/research_inputs.json. Dùng tệp chưa sửa xuống dòng.
2. Xem [hướng dẫn E0–E3](reproduction_guide.md) và [chỉ mục kết quả](../results/README.md) cho thí nghiệm gốc. E3 của báo cáo có hồ sơ phiên bản 25eb23b. Giai đoạn fit ban đầu là 09–13/11/2019, ngày 14 dùng cho validation, sau đó gộp nguồn đến hết ngày 14. Ngày 15 là dev công khai dùng làm test nội bộ. Giữ toàn bộ 73.152 danh sách, kể cả lịch sử rỗng và nhiều click. Chỉ lấy mẫu âm khi học.
3. Với Main, xem [kế hoạch ban đầu](experiments/research_extensions.md) cùng Evidence/Code/main_plan.json. Đợt cuối gồm G5, C01, C02, L01 với seed 0–2 và 9 epoch. L01 cần thêm cache Qwen. Bản Train-only và Transductive sau đây chỉ cần MiniLM. Dùng lại cache hợp lệ nếu đã có. Tạo mới sẽ cần quyền truy cập bộ mã hóa hoặc mô hình cục bộ.
4. Ví dụ sau chuẩn bị cache MiniLM rồi chạy preflight CPU cho seed 0. Thư mục output phải mới. Tệp frozen.zip đóng băng cả mã đồ thị và phiên bản nguồn liên quan. Dùng mã này để giữ đúng quy tắc ánh xạ nút khi chấm.

~~~sh
python tools/audit_final_inputs.py --data data/raw
python -m scripts.cache_plm_embeddings --news data/raw/train/news.tsv data/raw/dev/news.tsv --output-dir data/cache/minilm
python tools/run_final_graph.py --code ../Evidence/Code --mode preflight --data data/raw --cache data/cache/minilm --seed 0 --output outputs/check0
~~~

Kiểm tra độc lập đầu vào phải khớp Evidence/input_counts.json, gồm 21.085 lượt nhiều click và 64.426 lượt mà B5 phải dùng độ phổ biến cho toàn bộ danh sách. Preflight phải trả về PREFLIGHT_PASS. Đối chiếu số nút, cạnh và 111.383 click với Evidence/preflight_cpu.json.

5. Lệnh dưới đây **huấn luyện lại bằng CUDA**. Dùng PyTorch tương thích GPU. Đợt Train-only gốc chạy Tesla T4, PyTorch 2.11.0. Chọn mỗi seed 0, 1, 2 một lần và đổi tên thư mục theo seed. Dùng --arm train_only hoặc --arm transductive nếu chỉ cần một nhánh. Mỗi lần huấn luyện tạo hai lượt chấm Daily và Hourly.

~~~sh
python tools/run_final_graph.py --code ../Evidence/Code --mode main --data data/raw --cache data/cache/minilm --seed 0 --arm both --output outputs/fresh0
~~~

Chạy mới cả hai nhánh cần sáu lần học. Trong thí nghiệm đã công bố, nhóm dùng lại ba checkpoint Transductive từ Main, học thêm ba Train-only và chấm lại trên CPU. Vì vậy không tính 12 kết quả chấm là 12 lần học độc lập. Hạt giống giống nhau không bảo đảm kết quả giống từng bit giữa các thiết bị. Đối chiếu ID, danh sách ứng viên, số epoch và bốn chỉ số trước khi so sánh trung bình.

## 4. Phạm vi kết luận

Daily dùng click nguồn trước 00 giờ ngày 15/11. Với Hourly, phản hồi của giờ h chỉ được sử dụng từ giờ h+1. Hai nhánh chấm trên cùng đồ thị mở rộng và dùng thời gian hiển thị làm đại diện thời gian click. Phép thử Train-only thay đổi phạm vi lúc học. Dữ liệu chưa xác nhận thời điểm xuất bản thực của từng tin. Phân tích bổ sung dùng lại ngày dev nên cần được kiểm chứng ở ngày độc lập.

Gói chỉ chứa mã, bảng rút gọn và dấu vết thực nghiệm. Dữ liệu MIND, cache, checkpoint, log cá nhân và thông tin đăng nhập được giữ ngoài gói. Các mô hình tiền huấn luyện và dữ liệu thuộc điều khoản của tác giả tương ứng.
