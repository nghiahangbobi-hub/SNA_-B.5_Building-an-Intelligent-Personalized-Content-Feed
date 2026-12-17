# Tổng hợp kết quả E1–E5 và tiến độ thực nghiệm

<!-- consolidated-results-start -->
## Tổng hợp thực nghiệm cập nhật ngày 06/12/2026

Đã đối chiếu 35 lượt model–seed E2/E3 đã lưu và 9 lượt B1/B5 bổ sung với manifest tương ứng. Mỗi lượt clean test có 73.152 impression. B1/B5 bổ sung và E4 pilot chạy trên máy cá nhân. Đợt E1/E4 cấu hình chính trên hai tài khoản Kaggle T4 đã hoàn tất huấn luyện lúc 02:10 ngày 06/12; output được tải và xác minh đủ 32/32 lượt lúc 09:52 cùng ngày. E2/E3 ban đầu và dữ liệu E5 đến từ output Kaggle đã lưu.


### E0. SNA theo đồ thị dùng bởi mô hình

Đã tính trên scoring snapshot của G1/G2/G3/G5 ở cả validation và test, dùng đúng node set của THG-Rec. Phép chiếu vô hướng nhị phân gộp cạnh ngược chiều và cạnh trùng, bỏ self-loop, giữ toàn bộ node cô lập. Louvain dùng seed 42. NMI được lưu cho cả tập tin có nhãn category và riêng các tin có cạnh.

| Đồ thị | Node | Cạnh vô hướng | Node cô lập | Thành phần lớn nhất | Modularity | NMI tin có cạnh |
|---|---:|---:|---:|---:|---:|---:|
| G1 | 159,295 | 2,246,001 | 14,942 | 90.62% | 0.25170 | 0.11422 |
| G2 | 65,238 | 213,020 | 16,880 | 73.98% | 0.65638 | 0.00812 |
| G3 | 97,710 | 294,136 | 8,184 | 84.20% | 0.72671 | 0.20446 |
| G5 | 192,076 | 2,818,686 | 1,230 | 99.36% | 0.31333 | 0.19968 |

Giá trị modularity mô tả từng cấu hình với node và quan hệ riêng. [Tất cả 8 đồ thị](../results/sna_models/summary.csv) · [Phân phối bậc](../results/sna_models/degree_distribution.csv) · [Cấu hình và nguồn dữ liệu](../results/sna_models/manifest.json)

~~~powershell
python -m scripts.analyze_model_graphs --output-dir outputs/sna-models
~~~

Đã xuất [biểu đồ PNG](../results/sna_models/figures/degree_ccdf.png) và [SVG](../results/sna_models/figures/degree_ccdf.svg) cho báo cáo. Biểu đồ biểu diễn tỷ lệ node có bậc ít nhất k, dùng mẫu số gồm toàn bộ node. Bậc 0 không nằm trên trục log nên tỷ lệ node cô lập được ghi riêng. Mỗi ô so sánh validation với test của cùng cấu hình.

~~~powershell
pip install -r requirements-plots.txt
python -m scripts.plot_model_graphs --output-dir outputs/sna-figures
~~~

### Kiểm tra tái lập trên môi trường mới

Ngày 04/12/2026, đã tạo Git clone và môi trường Python mới, cài PyTorch 2.10.0 CPU cùng `requirements.txt`. Toàn bộ **270 test và 42 subtest đạt**, `pip check` không có xung đột. File môi trường, log kiểm tra và hash mã nguồn đã lưu tại [results/reproducibility/20261204](../results/reproducibility/20261204/manifest.json).

Đã thêm quy tắc `.gitattributes` giữ nguyên byte các artifact SNA, E1 cấu hình chính, E4 cấu hình chính và kiểm tra tái lập. Việc này tránh Git đổi kiểu xuống dòng và làm lệch SHA-256 giữa Windows với Linux. Đã kiểm tra lại trực tiếp từ dữ liệu lưu trong Git: các hash bảng, biểu đồ, source của công cụ tổng hợp và metric E1 đều khớp. [Biên bản kiểm tra byte trong Git](../results/reproducibility/20261204/git_artifact_verification.json)

Chạy lại E0 trên dữ liệu thật tái tạo đúng kích thước train/validation/test. Đã sửa E0 để impression có nhiều click ngắt chuỗi R4 do không biết thứ tự click, nhất quán với chính sách THG-Rec. Test hồi quy xác nhận không nối hai tin ở hai phía impression đó. Thay đổi này cần được đối chiếu với phần E0 của Nhiệm khi ghép báo cáo.

Mặc định `--r4-tie-policy impression_id` xử lý timestamp trùng bằng thứ tự chuỗi ID impression, cùng quy tắc R4 của THG-Rec. Ghist có 1.422.581 cạnh. Hai snapshot 09–13/11 và 09–14/11 có 1.622.272 và 1.672.066 cạnh, cao hơn ZIP lịch sử 1 và 2 cạnh.

Đã khoanh vùng khác biệt bằng 17 nhóm user/timestamp có nhiều impression. Chế độ `timestamp_group` gộp các impression đồng thời thành một event, ngắt chuỗi nếu event có nhiều positive. Chạy lại từ clone mới với chế độ này tái tạo **đúng mọi cạnh và trọng số của cả ba đồ thị trong ZIP, tổng cộng 4.716.916 cạnh**. Các CSV đồ thị của chế độ mặc định cũng khớp byte với lượt chạy mặc định trước khi thêm lựa chọn. Đây là phép tái tạo một quy tắc tương thích với output; provenance code gốc của ZIP chưa được lưu.

```powershell
python -m scripts.run_e0_eda --train-dir data/raw/train --dev-dir data/raw/dev --skip-sna --r4-tie-policy timestamp_group --output-dir outputs/e0-archive-reconstruction
```

Dùng script hiện tại trong repo cho lệnh này. Mỗi output có `graph_policy.json` ghi rõ quy tắc. [Bảng đối chiếu hai chế độ](../results/reproducibility/20261204/e0_archive_comparison.csv) · [Kiểm tra toàn bộ cạnh và trọng số](../results/reproducibility/20261204/e0_archive_reconstruction.json). Hai lượt E0 bỏ qua SNA vì SNA của 8 scoring graph đã được tính riêng ở trên.

### E2 và E3. Bảng so sánh test hiện có

Các ô có ± là trung bình và độ lệch chuẩn mẫu qua 5 seed. Các ô một seed giữ giá trị đo của seed 0. B7/B8 lấy từ tài liệu kết quả của tác giả và có độ chính xác thập phân theo tài liệu đó. B6 trong bảng dùng kết quả 5 epoch đã có đủ 5 seed.

| Mô hình | Số seed đã có | AUC | MRR | nDCG@5 | nDCG@10 | Nguồn |
|---|---|---|---|---|---|---|
| B1 Random | 5 | 0.50027 ± 0.00112 | 0.21898 ± 0.00099 | 0.22344 ± 0.00112 | 0.28629 ± 0.00083 | [CSV 5 seed](../results/e2_e3/b1_by_seed.csv) |
| B2 Popularity tích lũy | 1 (seed 0) | 0.53175 | 0.23820 | 0.24604 | 0.30982 | [CSV Phúc](../results/baselines/content_based/metrics.csv) |
| B2 Popularity 24h | 1 (seed 0) | 0.53548 | 0.23951 | 0.24798 | 0.31246 | [CSV Phúc](../results/baselines/content_based/metrics.csv) |
| B3 Category | 1 (seed 0) | 0.60463 | 0.29369 | 0.31955 | 0.37869 | [CSV Phúc](../results/baselines/content_based/metrics.csv) |
| B4 MiniLM | 1 (seed 0) | 0.63495 | 0.30791 | 0.33658 | 0.39558 | [CSV Phúc](../results/baselines/content_based/metrics.csv) |
| B5 LightGCN (50 epoch) | 5 | 0.53317 ± 0.00017 | 0.23829 ± 0.00008 | 0.24669 ± 0.00015 | 0.31059 ± 0.00009 | [CSV 5 seed](../results/e2_e3/b5_by_seed.csv) |
| B6 NRMS-GloVe (5 epoch) | 5 | 0.65928 ± 0.00345 | 0.31604 ± 0.00211 | 0.34695 ± 0.00256 | 0.41041 ± 0.00234 | [CSV 5 seed](../results/e2_e3/metrics_by_seed.csv) |
| B7 NRMS-PLM (1 epoch) | 1 (seed 0) | 0.62573 | 0.29408 | 0.32149 | 0.38486 | [Tài liệu B5–B8](neural-baselines.md) |
| B8 Late Fusion | 1 (seed 0) | 0.63373 | 0.30667 | 0.33508 | 0.39411 | [Tài liệu B5–B8](neural-baselines.md) |
| G0 content-only | 5 | 0.64636 ± 0.00097 | 0.30768 ± 0.00171 | 0.33526 ± 0.00198 | 0.39862 ± 0.00142 | [CSV 5 seed](../results/e2_e3/metrics_by_seed.csv) |
| G0 cập nhật History | 5 | 0.64734 ± 0.00100 | 0.30820 ± 0.00155 | 0.33587 ± 0.00182 | 0.39938 ± 0.00132 | [CSV 5 seed](../results/e2_e3/metrics_by_seed.csv) |
| G1 user–tin | 5 | 0.65243 ± 0.00577 | 0.31336 ± 0.00420 | 0.34310 ± 0.00522 | 0.40724 ± 0.00423 | [CSV 5 seed](../results/e2_e3/metrics_by_seed.csv) |
| G2 tin–tin | 5 | 0.65765 ± 0.00865 | 0.31581 ± 0.00526 | 0.34588 ± 0.00669 | 0.40953 ± 0.00646 | [CSV 5 seed](../results/e2_e3/metrics_by_seed.csv) |
| G3 tin–thực thể | 5 | 0.67511 ± 0.00394 | 0.32701 ± 0.00199 | 0.36027 ± 0.00303 | 0.42257 ± 0.00289 | [CSV 5 seed](../results/e2_e3/metrics_by_seed.csv) |
| G5 THG-Rec | 5 | 0.67011 ± 0.00507 | 0.32794 ± 0.00378 | 0.36059 ± 0.00496 | 0.42307 ± 0.00456 | [CSV 5 seed](../results/e2_e3/metrics_by_seed.csv) |

B1 đã bổ sung seed 1–4 trong lượt chạy ngày 03/12/2026. B5 đã có đủ 5 seed ở 50 epoch, chọn trên validation trong ba mức 5/20/50. B7 còn thiếu kết quả huấn luyện nhiều seed. B2, B3, B4 và B8 cho điểm tất định khi giữ nguyên dữ liệu và cache, nên độ lệch chuẩn do seed cần được diễn giải theo tính chất mô hình. Hiện chỉ có phép đo seed 0 được lưu cho các mô hình này.

G5 đạt nDCG@10 trung bình cao nhất trong bảng hiện có. G3 đạt AUC cao nhất (0,67511 so với 0,67011 của G5). Bảng kiểm định ghép cặp cho nDCG@10 đã có các cặp sau.

| So sánh | Δ nDCG@10 | p sau Holm |
|---|---|---|
| G5 − G0_updated | +0.02369 | 2.47e-183 |
| G5 − B6 | +0.01266 | 4.8e-47 |
| G5 − G1 | +0.01583 | 1.86e-141 |
| G5 − G2 | +0.01354 | 1.74e-86 |
| G5 − G3 | +0.00050 | 0.43 |

Kiểm định trên metric từng impression sau khi lấy trung bình qua năm seed, hiệu chỉnh Holm trên 12 so sánh AUC/nDCG@10. Các khoảng tin cậy của bảng này sử dụng đơn vị impression. Các khoảng tin cậy E5 ở phía dưới sử dụng cụm user. Chênh lệch G5 − G3 về nDCG@10 chưa đạt ý nghĩa thống kê với p = 0,430. Chênh lệch AUC là −0,00501, nghiêng về G3. [Kết quả kiểm định](../results/e2_e3/paired_tests.csv)


B5 đã chạy đủ 5 seed ở 50 epoch, được chọn trên validation với seed 0 trong lưới 5/20/50 epoch và batch size 32.768. nDCG@10 validation lần lượt là 0,26319, 0,27278 và 0,27703. Mức được chọn nằm ở biên trên của lưới đã thử. Các lượt test giữ nguyên cấu hình đã chọn.

So sánh G5 với B5 trên trung bình qua 5 seed cho Δ nDCG@10 = +0.11248, CI 95% theo cụm user [0.11002, 0.11494]. P-value theo impression nhỏ hơn giới hạn biểu diễn số thực, được lưu là 0 trong CSV. Hiệu chỉnh Holm của lượt bổ sung này áp dụng riêng cho 4 metric G5–B5. [Kiểm định G5–B5](../results/e2_e3/g5_vs_b5_paired.csv) · [Chọn số epoch B5](../results/e2_e3/b5_epoch_selection.json)

### E1. Bảng protocol đã tổng hợp

Đã hoàn tất G1/G5 qua seed 0–4 trên cấu hình chính: 256 chiều, 16 attention head, batch 64; G1 6 epoch, G5 9 epoch. Tổng cộng 20 lượt huấn luyện: mỗi graph/seed có một temporal fit được chấm cả clean/static bằng cùng trọng số, và một random fit riêng. Split seed giữ cố định ở 0. Các lượt đã được kiểm tra cấu hình, cache, dữ liệu và checksum artifact.

Bảng hiển thị nDCG@10. Clean/static chấm cùng 73.152 impression; random chấm 23.013 impression. Các ô ± là trung bình và độ lệch chuẩn mẫu qua 5 seed. B2/B6 là đối chứng seed 0 đã có trước đợt này.

| Mô hình | Thiết lập | GTS clean | GTS static | Random |
|---|---|---|---|---|
| B2 | seed 0, đếm click | 0.30982 | 0.37230 | 0.37419 |
| B6 | seed 0, 5 epoch, 400 chiều | 0.41278 | 0.41278 | 0.48560 |
| G1 | 6 epoch, 256 chiều, 5 seed | 0.40740 ± 0.00340 | 0.40813 ± 0.00380 | 0.47624 ± 0.00136 |
| G5 | 9 epoch, 256 chiều, 5 seed | 0.42316 ± 0.00467 | 0.42620 ± 0.00297 | 0.47474 ± 0.00076 |

[Bảng tổng hợp](../results/e1/main/summary.csv) · [Từng seed](../results/e1/main/by_seed.csv) · [Nguồn và checksum](../results/e1/main/aggregation.json)

#### Đối chiếu ghép cặp E1 cấu hình chính

| Mô hình | Δ static − clean, 73.152 impression | CI 95% theo user | Δ random − clean, 7.401 impression chung | CI 95% theo user |
|---|---|---|---|---|
| G1, 5 seed | +0.00073 | [0.00020, 0.00125] | +0.06837 | [0.06361, 0.07312] |
| G5, 5 seed | +0.00304 | [0.00239, 0.00370] | +0.05227 | [0.04784, 0.05669] |

Khoảng tin cậy được tính sau khi lấy trung bình metric từng impression qua 5 seed, rồi gom sai số theo cụm user. CI có điều kiện trên các mô hình đã huấn luyện; độ lệch chuẩn chênh lệch giữa seed lưu riêng trong CSV. Random thay đổi dữ liệu huấn luyện, kích thước phân vùng và quan hệ thời gian. Phép so sánh random/clean trên 7.401 impression chung cố định tập chấm nhưng vẫn chịu khác biệt ở dữ liệu huấn luyện. [Bảng ghép cặp](../results/e1/main/paired_summary.csv)

Trung bình static cao hơn clean ở cả G1 và G5; CI theo user của hai chênh lệch trung bình đều nằm trên 0. Kết luận này có điều kiện trên 5 seed, không đồng nghĩa mọi seed đều tăng hoặc đã chứng minh riêng phần biến thiên do huấn luyện. B6 giữ nguyên scores ở đối chứng static. Random cho điểm cao hơn trên tập chung; kết luận H4 cần ghi rõ tác động đồng thời của phân vùng huấn luyện và thời gian.

### Các số liệu còn thiếu theo proposal

| Hạng mục | Bằng chứng đã có | Kết quả còn thiếu |
|---|---|---|
| E0 và SNA | Đủ EDA, R1–R5, SNA riêng G1/G2/G3/G5 cho validation/test | Đã có 8 hàng thống kê và phân phối bậc |
| E2 bắt buộc | B1/B5/B6/G5 có 5 seed; B2–B4 có kết quả tất định | B1/B5/B6/G5 đã đủ 5 seed; ghi chính sách seed của baseline tất định |
| E2 mở rộng | B7/B8 có điểm seed 0 | B7 đủ 5 seed; B8 cần được ghi rõ là baseline tất định |
| E3 bắt buộc | G0/G1/G2/G3/G5 có đủ 5 seed và kiểm định | Các cấu hình bắt buộc đã có bảng số liệu |
| E1 bắt buộc | G1/G5 đủ 5 seed qua clean/static/random, bảng ghép cặp đã tổng hợp | B6 random hiện seed 0; bổ sung seed hoặc validation nếu phạm vi báo cáo yêu cầu |
| E4 nên có | Đủ R1/R3/R4/R2+R5, mỗi biến thể 3 seed cấu hình chính; pilot lưu riêng | User/fusion/encoder/loss là các ablation mở rộng chưa chạy |
| E5 bắt buộc | History, cold/warm, clicked category; Recall@10; khoảng tin cậy theo user | Đã có các nhóm yêu cầu; có thể bổ sung hiệu chỉnh so sánh nhóm và CI cho Recall@10 khi mở rộng phân tích |
| Mở rộng tùy chọn | Đã có code lõi THG-Rec | B9 GLORY, G4/R6, HGT, E6 rolling window và E7 Topic/Intent chưa có bảng kết quả |

G5 vượt B6 và G0 cập nhật History trên dữ liệu hiện có, hỗ trợ H1 trong phạm vi các lượt đã chạy. B7 mới có một epoch và một seed nên so sánh với content-only được tối ưu đầy đủ còn hạn chế. H2 có kết quả khác nhau theo metric, với G3 dẫn AUC và chênh lệch nDCG@10 nhỏ. E5 cho thấy mức tăng nDCG@10 so với G0 cập nhật History lớn hơn ở user History dài so với ngắn. Với tin cold/warm, Recall@10 tăng ở cả hai nhóm, mức tăng warm lớn hơn. E1 cấu hình chính đã đủ 5 seed, cho mức tăng static trung bình ở G1 và G5 với CI theo user nằm trên 0; diễn giải random cần tính tới thay đổi phân vùng. E4 qua 3 seed: bỏ R2+R5 hoặc R3 làm giảm điểm trung bình; bỏ R1/R4 có chênh lệch trung bình gần 0. Đây là thống kê mô tả qua số seed còn nhỏ, cần phân biệt CI theo user với độ biến thiên huấn luyện.

Các mục E4 và mở rộng được đánh dấu theo mức ưu tiên trong proposal. Phần còn lại của tài liệu trình bày cách chạy và kết quả chi tiết E1/E4/E5.
<!-- consolidated-results-end -->

Các lệnh chạy từ thư mục gốc repo. Dùng MIND-small và cache MiniLM theo [README](../README.md). B6 cần GloVe 6B 300d. Các ví dụ dùng một GPU và ghi ra thư mục mới.

## Hàng đợi chạy theo quota Kaggle

`scripts.run_kaggle_queue` nhận các gói Kaggle đã chuẩn bị và JSON các lượt hoàn tất đã xác minh. Mỗi gói có hai tác vụ trên hai GPU riêng. Hàng đợi giữ tối đa hai phiên Kaggle **trên mỗi tài khoản**, trừ trước ngân sách của phiên đang chạy và chừa biên quota riêng. Thời gian đo từ các lượt hoàn tất được dùng để cập nhật ngân sách của gói chưa gửi.

Bản chụp ngày 04/12/2026: hàng đợi đã bật, xác minh **8/32 lượt huấn luyện cấu hình chính**, còn **24 lượt trong 12 gói**. Bốn lượt mới ở đợt này gồm G1 temporal/random seed 1, G1 temporal seed 2 và G5 bỏ R1 seed 0. Quota còn 0,02 giờ; API báo mốc làm mới 07:00 ngày 05/12/2026, giờ Việt Nam. Quy trình đang chờ quota đủ để gửi lượt tiếp theo. [Trạng thái lúc chốt](../results/run_tracking/20261204.json) · [Kế hoạch các lượt còn lại](../results/run_tracking/README.md#local-only-artifacts)

```powershell
pip install -r requirements-kaggle.txt
python -m scripts.run_kaggle_queue --packages-dir outputs/kaggle-packages --seed-runs outputs/seed-runs.json --state-dir outputs/kaggle-queue --dry-run
```

Bỏ `--dry-run` để thực thi với thông tin đăng nhập Kaggle đã cấu hình. Các gói đang dùng khóa PyTorch 2.11.0 CUDA và NumPy 2.1.3 để khớp môi trường tham chiếu. Tiến độ nằm trong `state.json` và `progress.txt`; output đầy đủ lưu ở `raw/`, metric/provenance đã kiểm tra ở `verified/`, E1 tổng hợp ở `e1_summary.csv`. E4 có đường dẫn bảng tổng hợp mới nhất trong `latest_e4_summary` của state. Mục tiêu của hàng đợi là 20 lượt huấn luyện E1 G1/G5 (5 seed × 2 protocol fit) và 12 ablation E4 (4 cấu hình × 3 seed).

Cập nhật [kế hoạch ngày 05/12/2026](../results/run_tracking/README.md#local-only-artifacts): dùng đồng thời `dienquochuy` và `nhocmecode`, mỗi tài khoản nhận 6 gói / 12 lượt huấn luyện khác nhau. Hàng đợi một tài khoản cũ đã dừng gửi; hàng đợi chung giữ nguyên 8 lượt đã xác minh. **Không gửi lượt mới trước 07:00 ngày 05/12/2026, giờ Việt Nam.** Kiểm tra quota thực tế tại thời điểm gửi, ưu tiên gửi `dienquochuy` trước, sau đó gửi `nhocmecode` để chạy song song. Nếu tài khoản ưu tiên chưa đủ quota cho lượt đầu, cả hàng đợi tiếp tục chờ. Các gói trên `dienquochuy` đọc bản cache riêng tư có cùng SHA-256 với bản tham chiếu; mã huấn luyện, dữ liệu và seed giữ nguyên.

Đã kiểm tra tiến trình điều phối lúc 00:45 ngày 05/12: `waiting_for_start`, 12 gói vẫn `PREPARED`, chưa gửi thêm lượt; cả hai tài khoản đã đọc được quota và không có lỗi. Bước tổng hợp khởi động đối chiếu được 3 cặp E1 và 1 ablation E4 có sẵn. [Bằng chứng khởi động](../results/run_tracking/README.md#local-only-artifacts) · [Kiểm tra 276 test](../results/run_tracking/dual_account_validation_20261205.json). Đây là bản chụp lúc kiểm tra, không phải trạng thái trực tiếp của các lượt sau 07:00.

Cập nhật sau 09:00 ngày 05/12: đã gửi các gói đầu tiên từ 07:00. Gói 02 (`nhocmecode`) hoàn tất thêm random G1 seed 2–3, nâng tổng số lượt đã xác minh lên **10/32**, còn **22 lượt**. Hai gói 01/04 (`dienquochuy`) ở phiên bản 1 dừng trước huấn luyện vì bản cache chuyển sang tài khoản này thiếu `manifest.json`; đã bổ sung nguyên bản manifest và kiểm tra toàn bộ 65.238 bài báo bằng `EmbeddingStore.load` trước khi gửi lại phiên bản 2. Các tệp nhúng và ID giữ nguyên SHA-256. Hàng đợi đã tiếp tục trên hai tài khoản. [Bản chụp tiến độ và khôi phục](../results/run_tracking/20261205.json). Bảng kết quả phía trên chỉ gồm lượt hoàn tất đã xác minh.

Tham số `--accounts` nhận đường dẫn JSON cục bộ ánh xạ username → thư mục chứa `kaggle.json`, theo thứ tự ưu tiên gửi. Không lưu khóa đăng nhập vào repository. Mỗi lệnh Kaggle dùng môi trường riêng và kiểm tra username khớp chủ sở hữu gói, tránh dùng nhầm tài khoản. `--not-before` bắt buộc có múi giờ; quota và trạng thái mỗi tài khoản nằm trong `quotas` của state.

```powershell
python -m scripts.run_kaggle_queue --packages-dir outputs/dual-packages --seed-runs outputs/seed-runs.json --state-dir outputs/dual-queue --accounts outputs/accounts.local.json --not-before 2026-12-05T07:00:00+07:00
```

Máy điều phối cần bật và có mạng để gửi lượt mới hoặc tải kết quả. Các lượt đã gửi thực thi trên Kaggle. Hàng đợi lưu kết quả tổng hợp vào thư mục state; các bảng GitHub phản ánh những lượt đã được đối chiếu ở lần cập nhật tài liệu. Nếu một lượt lỗi hoặc lệch cấu hình/checksum, state chuyển sang `needs_attention` để kiểm tra trước khi gửi tiếp. Khi mất kết nối tạm thời, quy trình chờ rồi thử lại. File `stop-after-active` trong thư mục state yêu cầu thu nốt các lượt đang chạy và dừng gửi mới.

Đợt chạy đã được chốt: **32/32 lượt xác minh, 10 cặp E1 và 12 ablation E4**. Phiên cuối hoàn tất trên Kaggle lúc 02:10 ngày 06/12. Tiến trình thu kết quả tại máy đã dừng từ 01:51; sáng 06/12 đã khôi phục, tải output phiên cuối và tổng hợp xong lúc 09:52. Đây là gián đoạn ở bước thu kết quả, các lượt trên Kaggle vẫn hoàn tất. [Biên bản chốt](../results/run_tracking/20261206.json).

### Theo dõi trực tiếp và xem log

Mở một cửa sổ riêng để xem trạng thái từng phiên, tác vụ/seed, quota của từng tài khoản, thời điểm bản cập nhật và tình trạng tiến trình điều phối:

```powershell
python -m scripts.watch_kaggle_queue --state-dir outputs/dual-queue
```

Bảng đọc lại mỗi 10 giây; bộ điều phối hỏi Kaggle khoảng một phút/lần khi có phiên hoạt động. Bảng cảnh báo nếu tiến trình điều phối đã dừng hoặc dữ liệu quá ba phút chưa cập nhật; nó không coi trạng thái cũ là bằng chứng Kaggle vẫn đang chạy. Thêm `--once` để xem một bản chụp. Đóng cửa sổ theo dõi không dừng hàng đợi hoặc các phiên Kaggle.

Các tệp được tạo trong thư mục state: `live-monitor.txt` là bản xem hiện tại; `links.txt` có liên kết Kaggle từng phiên và vị trí log đã tải; `activity.log` là nhật ký thay đổi dễ đọc; `observations.jsonl` là cùng các quan sát ở dạng có cấu trúc. Quan sát đầu tiên được ghi rõ là bản chụp lúc bắt đầu xem, không phải thời điểm sự kiện thực sự xảy ra. Các lần lỗi cũ của phiên đã gửi lại được ghi riêng với trạng thái hiện tại.

Log huấn luyện từng epoch đang được các gói hiện tại ghi vào tệp trên Kaggle; bộ điều phối tải các tệp đó khi phiên kết thúc. Vì vậy cửa sổ xem phân biệt rõ **trạng thái phiên đang chạy** với **log huấn luyện đã hoàn tất và tải về**, không hiển thị tiến độ epoch giả. Log đầu ra từng tác vụ nằm ở `raw/<tên-phiên>/main-batch/<graph>-<protocol>-s<seed>.log`; log tải và tổng hợp ở `logs/`. Các nhật ký quan sát không chứa thông tin đăng nhập và không chỉnh sửa trạng thái điều phối.

## E1. So sánh theo protocol

- **Clean GTS** dùng train 09–14/11 và test 15/11, với cạnh click trước 00:00 ngày test.
- **Random** chia impression tỷ lệ 80/10/10 bằng cùng thuật toán của E1 B2. Khóa `--split-seed 0` giống nhau giữa mọi mô hình. Test huấn luyện trên random train + validation, giữ nhãn random test cho evaluator. Chênh lệch so với clean GTS bao gồm ảnh hưởng của tập impression khác.
- **Static GTS** giữ phân vùng train/test của clean GTS. Khi huấn luyện, G1 và G5 dùng Ghist. Khi chấm, mỗi mô hình chấm hai lần với cùng trọng số. Lần static đưa click 09–15/11 vào R1/R4, kể cả nhãn test, trên cùng tập node của clean GTS. Lượt clean nằm trong `paired_clean/`. Dùng hai thư mục này để đo mức tăng do cạnh click tương lai.
- **B6 làm đối chứng nội dung**. Với cùng trọng số và candidate, static GTS dùng đúng scores của clean GTS vì B6 chỉ đọc title và History. Dùng `--reuse-clean-run` với output B6 clean để đối chiếu hash của dự đoán và dữ liệu rồi chấm lại. `--protocol gts_static` cũng có thể chạy B6 từ đầu với cùng thiết lập.

```powershell
python -m scripts.run_neural_baselines --model B6_nrms_glove --protocol gts_static --split test --seed 0 --reuse-clean-run results/e3_thg/thg-seed-0-output/outputs/thg/B6-test-s0-e5 --output-dir outputs/e1/B6-static-s0
python -m scripts.run_neural_baselines --model B6_nrms_glove --protocol random --split test --seed 0 --split-seed 0 --epochs 5 --glove data/cache/glove.6B.300d.txt --device cuda --output-dir outputs/e1/B6-random-s0
python -m scripts.run_thg_rec --graph G1 --protocol random --split test --seed 0 --split-seed 0 --epochs 6 --embedding-cache data/cache/minilm --device cuda --output-dir outputs/e1/G1-random-s0
python -m scripts.run_thg_rec --graph G1 --protocol gts_static --split test --seed 0 --epochs 6 --embedding-cache data/cache/minilm --device cuda --output-dir outputs/e1/G1-static-s0
```

Với THG-Rec đầy đủ, thay G1 bằng G5, đặt 9 epoch theo cấu hình đã chọn trên validation và đổi thư mục output. Trước khi báo cáo, xem `metrics/manifest.json` để xác nhận protocol, seed, số impression và nguồn click.

Để bổ sung đủ seed 1–4 cho G1/G5 bằng một GPU, chạy tuần tự như dưới đây. Đây là kế hoạch các lượt cần chạy; không phải bằng chứng các lượt đã hoàn tất. Giữ cùng cache với seed 0 và khóa split seed ở 0.

```powershell
foreach ($graph in 'G1','G5') {
    $epochs = if ($graph -eq 'G1') { 6 } else { 9 }
    foreach ($seed in 1..4) {
        foreach ($protocol in 'gts_static','random') {
            python -m scripts.run_thg_rec --graph $graph --protocol $protocol --split test --seed $seed --split-seed 0 --epochs $epochs --dimension 256 --heads 16 --batch-size 64 --embedding-cache data/cache/minilm --device cuda --output-dir "outputs/e1/$graph-$protocol-s$seed"
            if ($LASTEXITCODE -ne 0) { throw "Failed: $graph $protocol seed $seed" }
        }
    }
}
```

Thu gọn một seed E1 sau khi cả hai lượt static và random hoàn tất:

```powershell
python -m scripts.summarize_e1_main --graph G1 --seed 1 --static-run outputs/e1/G1-static-s1 --random-run outputs/e1/G1-random-s1 --reference results/e1/main/G1/gts_clean --output-dir results/e1/main/G1/seed-1
```

Lệnh kiểm tra checksum các artifact, cache MiniLM, cấu hình chính và số impression trước khi lưu metric, provenance, CI theo user và bảng 7.401 impression chung. Thư mục đích phải mới. Kết quả của một seed chưa đo được độ biến thiên giữa các lần huấn luyện.

### Kiểm tra trên MIND-small test

Đối chứng B6 tái sử dụng cùng dự đoán seed 0 trên 73.152 impression. AUC giữ ở 0,66332 và nDCG@10 ở 0,41278. [Bảng đối chứng](../results/e1/b6_static_control.csv)

B6 random chạy đủ 5 epoch với cùng seed, cấu hình và GloVe của B6 clean. Trên 23.013 impression random, B6 đạt AUC 0,73905 và nDCG@10 0,48560. Trên 7.401 impression chung với clean, nDCG@10 tăng +0,07384 với khoảng tin cậy 95% [0,06754, 0,08014]. [Bảng B6 random](../results/e1/b6_random.csv) · [Bảng đối chiếu cùng impression](../results/e1/b6_random_overlap.csv)

Pilot G1 dùng seed 0, một epoch, 64 chiều, 4 attention head và batch size 1.024. Trên cùng 73.152 impression, đổi từ score graph clean sang static làm AUC tăng 0,00861 và nDCG@10 tăng 0,00601. Khoảng tin cậy 95% ghép cặp theo cụm user cho mức tăng nDCG@10 là [0,00524, 0,00678]. [Bảng G1 pilot](../results/e1/g1_static_pilot.csv)

G5 dùng cùng thiết lập pilot. Chuyển từ clean sang static làm AUC tăng từ 0,57679 lên 0,59333 và nDCG@10 từ 0,34770 lên 0,35798. Mức tăng nDCG@10 là +0,01028, khoảng tin cậy 95% [0,00924, 0,01133]. [Bảng G5 pilot](../results/e1/g5_static_pilot.csv)

G1 random với cùng cấu hình pilot đạt AUC 0,66245 và nDCG@10 0,41137 trên 23.013 impression. Chênh lệch nDCG@10 so với GTS clean là +0,05470 trên hai tập test khác nhau. [Bảng G1 random](../results/e1/g1_random_pilot.csv)

Trên 7.401 impression có mặt trong cả hai tập test, nDCG@10 của G1 random cao hơn +0,06557, khoảng tin cậy 95% [0,05992, 0,07123]. So sánh này cố định impression khi chấm. Hai mô hình vẫn được huấn luyện trên hai phân vùng khác nhau về thời gian và kích thước. [Bảng đối chiếu cùng impression](../results/e1/g1_random_overlap_pilot.csv)

G5 random đạt nDCG@10 0,39111 trên 23.013 impression. Trên 7.401 impression chung, G5 random cao hơn clean +0,05952, khoảng tin cậy 95% [0,05415, 0,06489]. [Bảng G5 random](../results/e1/g5_random_pilot.csv) · [Bảng đối chiếu cùng impression](../results/e1/g5_random_overlap_pilot.csv)

Audit R1 cho thấy clean GTS có cạnh trực tiếp cho 199/111.383 lượt click test (0,18%). Static GTS có cạnh cho cả 111.383 lượt click và 23.862/2.629.615 ứng viên không click (0,91%). Bảng này đo mức độ lộ nhãn ở đầu vào đồ thị. Bảng G1 pilot ở trên đo ảnh hưởng đến xếp hạng. [Bảng audit R1](../results/e1/static_r1_exposure.csv)

```powershell
python -m scripts.audit_e1_r1 --output outputs/e1/static-r1-audit.csv
```

## E4. Bỏ từng nhóm quan hệ

Dùng cùng cache MiniLM, backbone, seed, số epoch và batch size của G5 tham chiếu. Đối chiếu `model_config.text.cache_files` trong provenance. Nếu tạo lại cache và hash thay đổi, chạy G5 tham chiếu bằng cùng cache với các lượt ablation. `G5_without_R1` bỏ cạnh R1 và đường truyền qua node user. `G5_without_R3` bỏ cả hai loại cạnh phân loại cùng các node category/subcategory. `G5_without_R4` bỏ hai hướng co-click. Ba cấu hình này giữ R2/R5 và đặc trưng thực thể của G5. `G5_without_R2_R5` bỏ quan hệ tin–thực thể, thực thể–thực thể và node thực thể; cấu hình này đã có code, test và kết quả 3 seed cấu hình chính.

```powershell
foreach ($seed in 0..2) {
    foreach ($graph in 'G5_without_R1','G5_without_R3','G5_without_R4','G5_without_R2_R5') {
        python -m scripts.run_thg_rec --graph $graph --split test --seed $seed --epochs 9 --batch-size 64 --embedding-cache data/cache/minilm --device cuda --output-dir "outputs/e4/$graph-s$seed"
        if ($LASTEXITCODE -ne 0) { throw "Failed to run $graph with seed $seed" }
    }
}
$ablations = Get-ChildItem outputs/e4 -Directory | Select-Object -ExpandProperty FullName
$references = foreach ($seed in 0..2) {
    "results/e3_thg/thg-seed-$seed-output/outputs/thg/G5-plm-test-s$seed"
}
python -m scripts.summarize_thg @references @ablations --output-dir outputs/e4-summary
```

### Tổng hợp đầu ra E4

Có thể đối chiếu từng ablation với G5 cùng seed bằng công cụ dưới đây. Hai đường dẫn phải chứa output đầy đủ, gồm `per_impression/`, thay vì chỉ các file metric thu gọn trên GitHub.

```powershell
python -m scripts.summarize_e4 --references outputs/e1/G5-static-s0/paired_clean --ablations outputs/e4/G5_without_R1-s0 --output-dir outputs/e4-main-summary-s0
```

Để tổng hợp ba seed, truyền ba đường dẫn G5 sau `--references` và các lượt ablation sau `--ablations`. Công cụ kiểm tra seed, siêu tham số, PyTorch, hash dữ liệu, MiniLM và vector thực thể. Bảng `paired_user.csv` có CI theo user của từng seed; `summary.csv` lưu trung bình và độ lệch chuẩn mẫu qua seed. Một seed không có độ lệch chuẩn mẫu.

### E4 cấu hình chính: bốn nhóm quan hệ, đủ ba seed

Đã hoàn tất 12 ablation: 9 epoch, 256 chiều, 16 head, batch 64 trên Kaggle T4; mỗi cấu hình có seed 0–2. G5 tham chiếu là paired_clean từ E1 trên đúng cùng seed 0–2, cùng cache, dữ liệu, vector thực thể và siêu tham số. Mỗi lượt chấm cùng 73.152 impression. G5 tham chiếu ở đây dùng 3 seed, khác phạm vi bảng E1 dùng 5 seed.

| Cấu hình | nDCG@10 trung bình ± std | Δ so với G5 cùng seed | Std của chênh lệch giữa seed |
|---|---|---|---|
| G5 tham chiếu, seed 0–2 | 0.42223 ± 0.00586 | — | — |
| G5_without_R1 | 0.42240 ± 0.00267 | +0.00016 | 0.00604 |
| G5_without_R2_R5 | 0.40746 ± 0.00186 | -0.01478 | 0.00434 |
| G5_without_R3 | 0.41080 ± 0.00393 | -0.01144 | 0.00882 |
| G5_without_R4 | 0.42225 ± 0.00465 | +0.00002 | 0.00184 |

Bỏ R2+R5 và R3 làm giảm nDCG@10 trung bình trong thí nghiệm này. Bỏ R1 và R4 cho chênh lệch trung bình gần 0, với biến thiên giữa seed như bảng trên. R1 seed 0 riêng lẻ từng giảm 0,00495 nhưng chiều và mức độ này không đại diện cho trung bình cả ba seed. Kết quả cấu hình chính không lặp lại các mức tăng lớn của pilot một epoch. Các con số trung bình và std là mô tả qua 3 seed; không tự suy ra ý nghĩa thống kê qua seed từ CI theo user.

[Bảng E4 cấu hình chính](../results/e4/main/summary.csv) · [Từng seed](../results/e4/main/by_seed.csv) · [CI theo user từng seed](../results/e4/main/paired_user.csv) · [Kiểm tra cấu hình tham chiếu](../results/e4/main/manifest.json)

### Pilot E4 trên MIND-small

Cache MiniLM được tái tạo trên máy với revision và quy tắc xử lý của E3. Mọi lượt pilot dùng chung hai file cache có hash giống nhau.

Cả bốn cấu hình chạy các seed 0–2 với một epoch, 64 chiều, 4 attention head, batch size 1.024 và cùng cache MiniLM. G5 tham chiếu được huấn luyện theo đúng cấu hình pilot. Mỗi lượt chấm trên cùng 73.152 impression.

| Đồ thị | AUC trung bình | nDCG@10 trung bình | Δ nDCG@10 so với G5 | Số seed cải thiện nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| G5 | 0,58529 | 0,34966 | 0,00000 | — |
| G5 bỏ R1 | 0,60097 | 0,36435 | +0,01469 | 3/3 |
| G5 bỏ R3 | 0,59643 | 0,35511 | +0,00546 | 2/3 |
| G5 bỏ R4 | 0,59555 | 0,35893 | +0,00927 | 3/3 |

Bỏ R1 cho mức tăng trung bình lớn nhất đối với cả AUC và nDCG@10 trong pilot. Kết quả mô tả ba seed của cấu hình một epoch. Các lượt cấu hình chính được theo dõi ở bảng phía trên. [Bảng E4 pilot](../results/e4/pilot/summary.csv) · [Kết quả từng seed](../results/e4/pilot/by_seed.csv)

## E5. Kết quả thực tế từ năm seed

Chạy lại bảng phân tích từ output E2/E3 đã tải xuống.

```powershell
python -m scripts.summarize_e5 --runs-dir results/e3_thg --output results/e5/cohort_deltas.csv
```

Mỗi dòng là chênh lệch metric của G5 so với G0 cập nhật History, G3 hoặc B6. Điểm của mỗi impression được lấy trung bình qua năm seed. Khoảng tin cậy 95% ghép cặp theo impression và tính sai số theo cụm user. Khoảng tin cậy có điều kiện trên năm seed đã chạy và chưa hiệu chỉnh cho nhiều phép so sánh nhóm.

Nhóm category gồm các impression có ít nhất một tin được click thuộc category đó. Một impression có thể xuất hiện ở nhiều nhóm. Metric được tính trên toàn bộ danh sách ứng viên của impression.

| Nhóm | Số impression | Δ nDCG@10 G5 − G0 cập nhật | Khoảng tin cậy 95% |
| --- | ---: | ---: | ---: |
| Entertainment | 2.714 | +0,0905 | [0,0828, 0,0983] |
| Sports | 22.614 | +0,0901 | [0,0871, 0,0930] |
| Finance | 3.789 | +0,0245 | [0,0187, 0,0304] |
| Lifestyle | 17.122 | +0,0223 | [0,0195, 0,0252] |
| News | 21.816 | +0,0085 | [0,0060, 0,0110] |
| History ngắn | 17.974 | +0,0131 | [0,0098, 0,0164] |
| History dài | 17.930 | +0,0313 | [0,0282, 0,0344] |

So với G3, G5 tăng nDCG@10 ở nhóm History dài (+0,0089, khoảng tin cậy [0,0064, 0,0114]) và giảm ở nhóm History ngắn (−0,0061, khoảng tin cậy [−0,0086, −0,0037]). Hai nhóm có hiệu ứng khác hướng dù chênh lệch nDCG@10 toàn tập giữa G5 và G3 nhỏ.

Bảng đầy đủ gồm 252 dòng cho AUC, MRR, nDCG@5 và nDCG@10. [CSV kết quả E5](../results/e5/cohort_deltas.csv)

