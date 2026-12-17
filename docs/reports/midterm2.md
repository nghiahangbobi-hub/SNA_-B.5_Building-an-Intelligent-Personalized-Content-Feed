# Midterm Review 2 — Building an Intelligent Personalized Content Feed trên MIND: temporal link prediction với đồ thị dị thể

> Bản Markdown của `SNA-Group04-B.5-PersonalizeFeed-Midterm2.pdf` (16 trang), chuyển để Claude Code đọc được. Nội dung giữ nguyên theo bản PDF. Hình 1 (sơ đồ kiến trúc) không chuyển được, chỉ giữ chú thích. Phần **Ghi chú review** ở cuối không thuộc báo cáo.

## A. Information

- **Project / Mã và Tên đề tài:** B.5 – Building an Intelligent Personalized Content Feed
- **Course / Môn học:** Mạng Xã Hội – Mã lớp: IS353.R11
- **Duration / Thời gian thực hiện:** 9/2026 – 12/2026
- **Group / Nhóm:** 04
- **Members / Thành viên:**
  1. Nguyễn Hữu Nhiệm – 23521119
  2. Trần Hồng Phúc – 23521222
  3. Lê Ngô Minh Hoàng – 23520523
  4. Điền Quốc Huy – 23520600
- **Supervisor / Giảng viên hướng dẫn:** Trần Hưng Nghiệp
- **Phiên bản:** Midterm Review 2, bổ sung kết quả B5–B8 (mục 8.5). Bản v3: 29/10/2026.

### Tóm tắt thay đổi so với v1 (giữ từ v2)

| Nhận xét của giảng viên | Thay đổi trong v2 | Mục |
|---|---|---|
| Data MIND (news, WikiData entities, click, có timestamp) phù hợp | Giữ MIND-small. Bổ sung thống kê, chỉ rõ trường nào có/không có timestamp, kế hoạch EDA theo bucket thời gian | 3, A.2 |
| Thử 1 heterogeneous graph chứa mọi loại node/cạnh; so sánh thực nghiệm xem dạng graph nào tốt nhất | Định nghĩa đồ thị dị thể 5 loại node, 6 quan hệ (+1 tùy chọn) và 4 đồ thị đồng nhất; RQ2 và thí nghiệm E3 so sánh 6 cấu hình đồ thị trên cùng backbone | 1, 3.4, 6, E3 |
| Mô hình hóa thành link prediction; chia train/test theo timestamp để tránh leakage; survey cách chia temporal; EDA theo bucket thời gian | Phát biểu bài toán thành temporal link prediction; survey 5 cách chia dữ liệu; chọn global temporal split + đồ thị snapshot theo ngày; E1 đo mức thổi phồng do leakage, E6 đánh giá cuốn chiếu theo thời gian | 1, 4, E0, E1, E6 |
| NRMS và Graph-NRMS đã cũ: survey kĩ, xem có ai làm chưa; định nghĩa rõ kiến trúc và điểm mới | Survey thêm các công trình 2020–2026 (GERL, GNewsRec, DIGAT, GLORY, PromptHG, PNR-LLM, ...). Kết luận: Graph-NRMS của v1 về bản chất đã có (GERL), nên chuyển thành baseline; thêm GLORY làm baseline đồ thị mạnh; định nghĩa kiến trúc THG-Rec và điểm mới cụ thể | 2, 5, 6 |

### Nội dung mới trong v3

| Nội dung | Trạng thái | Mục |
|---|---|---|
| E0: thống kê split và theo ngày, kiểm tra History, quan hệ R1–R5, 3 đồ thị Ghist và chỉ số SNA | Xong | 3.3, 8.1, A.2 |
| Bộ đánh giá chung; kết quả B1–B4 trên validation/test, theo nhóm user | Xong (seed 0) | 8.2, 8.4, A.3 |
| E1 (leakage) với B2 Popularity | Xong 1/4 mô hình | 8.3 |
| Trạng thái từng thí nghiệm, việc tiếp theo | Cập nhật | A.4 |

## B. Content

### 1. Problem Formulation

**Project description.** Đề tài xây dựng news feed cá nhân hóa trên dữ liệu MIND. Ở mỗi lượt hiển thị (impression), hệ thống xếp hạng danh sách tin ứng viên sao cho tin user sẽ click nằm trên cùng. Nhóm phát biểu bài toán thành temporal link prediction trên một đồ thị dị thể gồm user, tin, thực thể và chủ đề, được dựng chỉ từ dữ liệu trước thời điểm dự đoán. Trọng tâm của đề tài gồm ba việc: (i) so sánh có kiểm soát các dạng đồ thị (đồng nhất và dị thể) khi gắn vào cùng một bộ mã hóa nội dung; (ii) đánh giá theo thời gian để tránh data leakage; (iii) phân tích đồ thị giúp nhóm user và nhóm tin nào.

**Định nghĩa hình thức.** Mỗi impression là bộ (u, t, H_u, C), trong đó H_u là danh sách tin user u đã click trước thời điểm t, C = {c1, …, cm} là các tin được hiển thị với nhãn y_c ∈ {0, 1}. Gọi G<t là đồ thị dị thể chỉ chứa các cạnh quan sát được trước t. Cần học hàm điểm s(u, c | G<t, H_u) sao cho tin có y_c = 1 xếp trên tin có y_c = 0. Đây là dự đoán cạnh (u, clicked, c) tại thời điểm t. Tập ứng viên là các tin thực sự được hiển thị, nên mẫu âm là mẫu âm thật (hard negatives do hệ thống gốc chọn) chứ không phải mẫu âm ngẫu nhiên.

**Assumptions.** Click là phản hồi dương ngầm; tin được hiển thị mà không click là mẫu âm (có nhiễu, vì user có thể không nhìn thấy tin). Các tin trong History xảy ra trước impression chứa nó, dù không có timestamp từng click. Metadata của tin (title, category, entity) có ngay khi tin được đăng, nên cạnh nội dung của tin mới được phép thêm vào đồ thị tại thời điểm t; cạnh click thì không.

**Constraints.** GPU giới hạn (cỡ Colab/Kaggle), khoảng 2 tháng. Thí nghiệm chính chạy trên MIND-small. Scope: xếp hạng offline trong từng impression; tiếng Anh; dùng title, abstract, category, subcategory, entity. Out of scope: A/B test online, serving real-time, nội dung body, dữ liệu tiếng Việt, fine-tune end-to-end mô hình ngôn ngữ lớn.

**Existing approaches & gap.** Mô hình content-based (NRMS, NAML, LSTUR) mã hóa từng user độc lập từ lịch sử click. Các mô hình graph-enhanced (GERL, DIGAT, GLORY) bổ sung tín hiệu cộng tác hoặc toàn cục, nhưng mỗi công trình dùng một thiết kế đồ thị cố định: đồ thị hai phía user-tin (GERL), đồ thị theo từng tin ứng viên và từng user (DIGAT), hai đồ thị đồng nhất tách rời tin-tin và thực thể-thực thể (GLORY). Gần đây PromptHG dùng đồ thị dị thể tin-thực thể. Khoảng trống: (1) theo khảo sát sơ bộ của nhóm, chưa có so sánh có kiểm soát giữa các dạng đồ thị trên cùng backbone và cùng protocol temporal trên MIND; (2) mô hình đồ thị dễ bị leakage nếu đồ thị được dựng từ toàn bộ dữ liệu, và việc chia dữ liệu không theo trục thời gian chung có thể làm thay đổi thứ hạng giữa các mô hình [15, 16]; (3) còn ít phân tích theo nhóm user và nhóm tin.

**Research questions & hypotheses.**

1. **RQ1 (graph vs content):** Dưới protocol temporal nghiêm ngặt, thêm tín hiệu đồ thị vào bộ mã hóa nội dung mạnh nhất có cải thiện xếp hạng không? **H1:** THG-Rec đạt nDCG@10 và AUC cao hơn mô hình content-only tốt nhất, khác biệt có ý nghĩa thống kê (p < 0.05, 5 seed).
2. **RQ2 (dạng đồ thị):** Dạng đồ thị nào tốt nhất: các đồ thị đồng nhất (user-tin, tin-tin, tin-thực thể, user-user) hay đồ thị dị thể đầy đủ? **H2:** Đồ thị dị thể tốt hơn hoặc ngang đồ thị đồng nhất tốt nhất. Cạnh tin-thực thể và tin-subcategory đóng góp chủ yếu cho tin mới; cạnh click và co-click đóng góp cho tin đã có tương tác.
3. **RQ3 (ai được lợi):** Lợi ích có khác nhau theo độ dài lịch sử user và độ mới của tin không? **H3:** Lợi ích lớn nhất ở user có lịch sử ngắn và tin ứng viên chưa từng được click trước t.
4. **RQ4 (leakage):** Chia ngẫu nhiên, hoặc dựng đồ thị tĩnh từ toàn bộ dữ liệu, thổi phồng kết quả bao nhiêu? **H4:** Metric bị thổi phồng, và mô hình đồ thị bị thổi phồng nhiều hơn mô hình chỉ dùng nội dung, vì cạnh click của tương lai đi thẳng vào đồ thị.

**Objectives & potential contributions.**

- Pipeline tái lập được: EDA theo thời gian, dựng đồ thị snapshot, huấn luyện, đánh giá (code + config + seed).
- So sánh có kiểm soát 6 cấu hình đồ thị (G0–G5) trên cùng backbone. Đây là đóng góp chính, dạng nghiên cứu thực nghiệm.
- Mô hình THG-Rec: GNN dị thể kết hợp với bộ mã hóa nội dung qua cổng học được, dùng được cho user và tin mới (inductive).
- Đo ảnh hưởng của leakage lên mô hình đồ thị; phân tích mạng (SNA) các đồ thị suy ra: phân phối bậc, thành phần liên thông, cộng đồng.

### 2. Related Work

| Nhóm | Công trình | Ý tưởng chính | Hạn chế / liên hệ với đề tài |
|---|---|---|---|
| Content-based | DKN [5]; NRMS [2]; NAML [3]; LSTUR [4] | CNN/attention mã hóa title (và entity, category); user = attention trên lịch sử click | Mỗi user mã hóa độc lập, không có tín hiệu cộng tác. NRMS là baseline content chuẩn |
| | PLM-NR [21] | Thay GloVe bằng mô hình ngôn ngữ huấn luyện trước làm news encoder | Mạnh hơn rõ nhưng tốn tài nguyên; nhóm dùng biến thể PLM đóng băng |
| | Iana et al. [14] | User encoder đơn giản (late fusion: tích vô hướng với các tin đã click) và loss contrastive thường đủ cạnh tranh | Cảnh báo: cải thiện có thể đến từ text encoder chứ không từ kiến trúc → cần baseline late fusion |
| Graph-based | LightGCN [6] | Lan truyền embedding ID trên đồ thị user-item | Thuần ID, kém với tin mới (chiếm tỉ lệ lớn trong news) |
| | GERL [7] | Kết hợp nội dung tin với hàng xóm bậc cao trên đồ thị user-tin | Về bản chất trùng với ý tưởng Graph-NRMS của v1 |
| | GNewsRec [8] | Đồ thị dị thể user-tin-chủ đề tiềm ẩn; sở thích dài hạn (GNN) + ngắn hạn | Không dùng entity; chủ đề là biến ẩn |
| | User-as-Graph [9] | Mỗi user là một đồ thị hành vi dị thể, pooling thành vector user | Đồ thị riêng từng user, không khai thác quan hệ giữa các user |
| | DIGAT [10] | Đồ thị ngữ nghĩa cho từng tin ứng viên (truy xuất tin tương tự bằng PLM) + đồ thị tin-chủ đề cho lịch sử user; tương tác hai đồ thị | Đồ thị cục bộ theo từng mẫu, không có đồ thị toàn cục user-tin |
| | GLORY [11] | Đồ thị toàn cục tin-tin (đọc liên tiếp) và thực thể-thực thể, mã hóa bằng GGNN, hợp nhất với biểu diễn cục bộ; code công khai | Hai đồ thị đồng nhất tách rời. Là baseline đồ thị mạnh nhất có thể tái lập |
| | PromptHG [12] | LLM sinh entity từ title, nối tin qua entity chung; đồ thị dị thể tin-thực thể + chuỗi click; graph encoder nhẹ | Hướng gần nhất với đề tài (ECIR 2026); cần đọc bản đầy đủ để tránh trùng điểm mới |
| LLM | PNR-LLM [13] | LLM làm giàu title và sinh entity liên quan, cải thiện nhiều mô hình nền trên MIND | Chi phí gọi LLM; nhóm chỉ xem là phần mở rộng tùy chọn (E7) |
| Đánh giá | Ji et al. [15]; Gusak et al. [16] | Không tôn trọng trục thời gian chung gây leakage và làm đổi thứ hạng mô hình; khuyến nghị global temporal split | Cơ sở cho protocol ở mục 4 |

**Kết luận survey.** Ý tưởng “NRMS + GNN trên đồ thị user-tin” (Graph-NRMS ở v1) đã có từ GERL (2020) và đã được DIGAT, GLORY mở rộng. Vì vậy v2 không xem Graph-NRMS là đóng góp: nó trở thành cấu hình G1 trong thí nghiệm so sánh. GLORY được thêm làm baseline đồ thị mạnh, và điểm mới được định vị lại ở mục 6.3.

### 3. Data

#### 3.1 MIND-small

MIND là log ẩn danh của Microsoft News, thu thập từ 12/10 đến 22/11/2019 [1, 20]. MIND-small gồm một tập con user được lấy mẫu ngẫu nhiên, chỉ công bố train và dev (không có test có nhãn). Giấy phép: Microsoft Research License Terms, chỉ dùng cho nghiên cứu. MIND-large chỉ dùng nếu còn tài nguyên.

| | Train | Dev (dùng làm Test) | Tổng MIND-small |
|---|---|---|---|
| Thời gian impression | 09/11 – 14/11/2019 | 15/11/2019 | 09/11 – 15/11/2019 |
| # Impression | 156.965 | 73.152 | 230.117 |
| # Click | 236.344 | 111.383 | 347.727 |
| # User | 50.000 | 50.000 | 94.057 (user ID khác nhau) |
| # Tin (news.tsv) | 51.282 | 42.416 | 65.238 |

*Bảng 1. Thống kê MIND-small. Khoảng thời gian và số tin lấy từ [20]; số impression, click, user của từng split và cột Tổng đã được nhóm xác nhận lại bằng E0 (Bảng A.2).*

#### 3.2 Các trường dữ liệu và thông tin thời gian

| File | Trường | Timestamp? | Dùng cho |
|---|---|---|---|
| behaviors.tsv | impression_id, user_id, time, history, impressions (tin-1/0) | Chỉ có thời điểm impression (đến giây). History là danh sách tin đã click, không có timestamp từng click | Nhãn, cạnh user-tin, chia dữ liệu theo thời gian |
| news.tsv | category, subcategory, title, abstract, url, title/abstract entities (WikidataId, confidence, vị trí) | Không có thời điểm đăng tin | Text encoder, cạnh tin-thực thể, tin-subcategory |
| entity_embedding.vec, relation_embedding.vec | Embedding TransE 100 chiều của thực thể và quan hệ WikiData | – | Feature cho node thực thể. MIND không phát hành bộ ba KG, nên cạnh thực thể-thực thể lấy từ đồng xuất hiện |

Hệ quả cho thiết kế: (1) đơn vị thời gian là thời điểm impression; (2) cạnh click từ History được xem là xảy ra trước impression chứa nó; (3) không có thời điểm đăng tin, nên “tin mới” được định nghĩa là tin chưa có click nào trước t.

#### 3.3 EDA theo bucket thời gian

Đã thực hiện trong E0 (số liệu theo ngày ở Bảng A.3, 28 bucket 6 giờ ở file `A3_6hour_eda.csv`).

1. CTR (click / lượt tin ứng viên) ổn định 3,83%–4,37% giữa các ngày.
2. Mỗi ngày có 59%–70% tin ứng viên chưa có click nào trước ngày đó; vì MIND không có thời điểm đăng tin, nhóm gọi nhóm này là “tin chưa có click” thay vì “tin mới”.
3. Tỉ lệ user lần đầu xuất hiện giảm từ 100% (09/11) xuống 19,76% (14/11), nhưng ngày test 15/11 có 88,11% user chưa xuất hiện ở train (44.057/50.000), do MIND-small lấy mẫu user riêng cho dev.
4. History của một user không thay đổi giữa các impression, nên History là hồ sơ tĩnh trước 09/11, khớp với cách dựng Ghist.

Hệ quả: validation 14/11 có ít user mới hơn hẳn test, nên mô hình chọn theo validation có thể kém hơn trên test; tin chưa có click chiếm đa số, nên đồ thị phải nối được chúng qua cạnh nội dung (R2, R3), đúng động cơ của G3/G5.

#### 3.4 Đồ thị suy ra từ MIND

| Quan hệ | Node | Cách dựng cạnh | Quy tắc thời gian |
|---|---|---|---|
| R1 clicked | User – Tin | User đã click tin (History + click trong impression train) | History: mọi snapshot; click impression: chỉ ngày < d |
| R2 mentions | Tin – Thực thể | Entity trong title/abstract; trọng số = confidence | Có từ lúc đăng tin → dùng cho mọi tin, kể cả tin ứng viên ở test |
| R3 in / sub_of | Tin – Subcategory – Category | Từ metadata | Như R2 |
| R4 co-click | Tin – Tin | Hai tin được cùng user click liên tiếp theo thứ tự thời gian quan sát được; impression có nhiều click hoặc thứ tự mơ hồ là điểm ngắt; trọng số = số lần; giữ top-10 láng giềng khi đưa vào GNN | Chỉ từ dữ liệu trước t |
| R5 co-occur | Thực thể – Thực thể | Hai entity cùng xuất hiện trong một tin; trọng số = số lần | Như R2 |
| R6 co-click (tùy chọn) | User – User | Jaccard tập tin đã click ≥ τ, giữ top-10 | Chỉ từ dữ liệu trước t |

**Các cấu hình đồ thị để so sánh (E3):**

- **G0:** không đồ thị (content-only).
- **G1:** user-tin (R1, tương ứng Graph-NRMS/GERL).
- **G2:** tin-tin (R4, tương ứng đồ thị tin của GLORY).
- **G3:** tin-thực thể (R2 + R5).
- **G4:** user-user (R6).
- **G5:** đồ thị dị thể đầy đủ (R1–R5, R6 tùy chọn).

Mỗi đồ thị đều được phân tích SNA (phân phối bậc, mật độ, thành phần liên thông, Louvain modularity, NMI giữa cộng đồng và category). Chỉ số SNA của 3 đồ thị bản cơ bản đã có ở mục 8.1.

### 4. Evaluation

**Thực tế vs thí nghiệm.** Ngoài đời, feed tốt làm tăng CTR, thời gian đọc và tỉ lệ quay lại; các chỉ số này chỉ đo được bằng A/B test online. Offline, nhóm dùng proxy: tin user thực sự click có nằm ở đầu danh sách hay không. nDCG@10 tương ứng với phần đầu feed mà user thực sự nhìn thấy; AUC đo khả năng phân biệt click và không click.

#### 4.1 Survey các cách chia train/test theo thời gian

| Cách chia | Mô tả | Leakage | Dùng trong đề tài |
|---|---|---|---|
| Random split | Chia ngẫu nhiên impression/tương tác | Cao: train chứa hành vi xảy ra sau test | Chỉ dùng trong E1 để đo mức thổi phồng |
| Leave-last-one-out | Tương tác cuối của mỗi user làm test; phổ biến nhất (77,3% bài sequential rec 2022–2024 theo [16]) | Vi phạm trục thời gian chung: test của user A có thể sớm hơn train của user B [15, 16] | Không dùng |
| Temporal theo từng user | Mỗi user: x% tương tác đầu làm train, phần sau làm test | Giảm leakage nhưng vẫn không theo trục thời gian chung | Không dùng |
| Global temporal split (GTS) | Một mốc thời gian T chung: train < T ≤ test; validation cũng theo thời gian, retrain trên train + val trước khi test [16] | Không có leakage theo thời gian | Protocol chính; split chính thức của MIND đã là GTS |
| Rolling / expanding window | Nhiều mốc T liên tiếp, mỗi mốc huấn luyện trên dữ liệu trước T và test trên ngày kế tiếp | Không có leakage; tốn gấp k lần chi phí | Đánh giá độ ổn định theo thời gian (E6) |

#### 4.2 Protocol của nhóm

| Giai đoạn | Impression dùng | Đồ thị dùng | Mục đích |
|---|---|---|---|
| Train (chọn tham số) | 09/11 – 13/11 | G<d cho impression ngày d (bản cơ bản: Ghist, xem 6.2) | Huấn luyện |
| Validation | 14/11 | G<14/11 | Chọn hyperparameter, số epoch, early stopping |
| Train cuối | 09/11 – 14/11 | G<d (bản cơ bản: Ghist) | Huấn luyện lại với tham số đã chọn |
| Test | 15/11 (dev chính thức) | G<15/11 = History + click 09–14/11 | Báo cáo kết quả cuối, chỉ chạy 1 lần cho mỗi cấu hình |

**Quy tắc chống leakage:**

1. Mọi thứ học từ dữ liệu (đếm popularity, cạnh đồ thị, chuẩn hóa, ngưỡng nhóm user) chỉ dùng dữ liệu trước mốc thời gian.
2. Đồ thị snapshot theo ngày, không dùng click cùng ngày.
3. Tin ứng viên mới ở test chỉ được nối vào đồ thị qua cạnh nội dung (R2, R3), không có cạnh click.
4. Mẫu âm lấy từ chính impression đó.

Việc dựng snapshot theo ngày (thay vì từng giây) là lựa chọn bảo thủ để cài đặt đơn giản.

#### 4.3 Metrics

Dùng bộ metric chính thức của MIND, tính cho từng impression rồi lấy trung bình: **AUC**, **MRR**, **nDCG@5**, **nDCG@10**. Đánh giá thêm theo nhóm: độ dài lịch sử user (ngưỡng theo phân vị từ EDA), tin ứng viên đã/chưa từng được click, category. Tùy chọn: độ đa dạng category trong top-10. Mỗi cấu hình chạy 5 seed (ablation E4 và E6 chạy 3 seed để tiết kiệm GPU), báo mean ± std; so sánh với baseline mạnh nhất bằng paired t-test trên metric từng impression, hiệu chỉnh Holm khi so nhiều cặp.

### 5. Baselines

| Loại | ID | Baseline | Vai trò | Ưu tiên |
|---|---|---|---|---|
| Dummy | B1 | Random | Mức sàn | Bắt buộc |
| | B2 | Popularity theo thời gian: số click của tin trong G<t (toàn bộ và 24 giờ gần nhất) | Kiểm tra popularity bias | Bắt buộc |
| Simple | B3 | Category match: độ tương đồng giữa subcategory của tin và phân phối subcategory trong lịch sử user | Content đơn giản, không học | Bắt buộc |
| | B4 | Semantic match: cosine giữa embedding PLM của tin ứng viên và trung bình embedding lịch sử | Biến thể “semantic matching”, không huấn luyện | Bắt buộc |
| Graph-only | B5 | LightGCN [6] trên đồ thị user-tin (tin mới không có embedding → dùng điểm B2) | Tín hiệu cộng tác thuần ID | Bắt buộc |
| Content SOTA | B6 | NRMS-GloVe [2] (cài đặt tham chiếu: Microsoft Recommenders) | Baseline content chuẩn | Bắt buộc |
| | B7 | NRMS-PLM: embedding PLM đóng băng (all-MiniLM-L6-v2 [22]) thay cho bộ mã hóa GloVe | Text encoder hiện đại hơn | Nên có |
| | B8 | Late fusion [14]: user = trung bình embedding tin đã click, chấm điểm bằng tích vô hướng | Kiểm tra lợi ích của user encoder phức tạp | Nên có |
| Graph SOTA | B9 | GLORY [11] (code chính thức, dựng lại đồ thị theo quy tắc thời gian của nhóm) | Baseline đồ thị mạnh nhất | Có thì tốt |

**Công bằng khi so sánh:** cùng split và snapshot, cùng text encoder khi có thể, cùng ngân sách tinh chỉnh (learning rate và tối đa 1–2 tham số chính), cùng 5 seed.

### 6. Proposed Method: THG-Rec

**Ý tưởng.** THG-Rec (Temporal Heterogeneous Graph Recommender) giữ bộ mã hóa nội dung làm xương sống và thêm một GNN dị thể chạy trên G<t. Lý do kỳ vọng hiệu quả:

1. Nội dung giúp xử lý tin mới.
2. Trên đồ thị dị thể, tin mới nối được với các tin đã có click qua thực thể và subcategory chung, nên tín hiệu cộng tác lan được tới tin mới, điều mà LightGCN hay đồ thị tin-tin không làm được.
3. Cổng hợp nhất cho phép mô hình quay về dùng nội dung khi đồ thị thưa.

*Hình 1. Kiến trúc THG-Rec: (a) đồ thị dị thể snapshot; (b) bộ mã hóa nội dung, GNN dị thể và các cổng hợp nhất; (c) chấm điểm và hàm loss.* (Hình không có trong bản Markdown.)

#### 6.1 Kiến trúc chi tiết (d = 256)

1. **Text encoder f_T:** biến thể GloVe giống news encoder của NRMS (multi-head self-attention 16 head × 16 chiều + additive attention trên title) hoặc biến thể PLM đóng băng (embedding all-MiniLM-L6-v2 của “title. abstract”, tính trước, qua Linear 384 → 256). Bản chính dùng biến thể nào tốt hơn ở B6/B7, để so sánh công bằng.
2. **Feature của node x_v:**
   - tin = [z_T(n); trung bình TransE các entity] qua Linear;
   - thực thể = TransE 100 chiều qua Linear (entity thiếu embedding dùng vector học được);
   - subcategory/category = embedding học được;
   - user = trung bình z_T của 50 tin gần nhất trong lịch sử (không dùng user ID, nên dùng được cho user mới).
3. **GNN dị thể theo quan hệ** (kiểu R-GCN [17], 2 lớp, lấy mẫu láng giềng kiểu GraphSAGE [19] với fanout 10/5 cho mỗi quan hệ):

   h_v^(l+1) = LayerNorm( h_v^(l) + ReLU( W_0^(l) h_v^(l) + Σ_{r∈R} (1/|N(v, r)|) Σ_{w∈N(v, r)} W_r^(l) h_w^(l) ) )

   Đầu ra lớp cuối là z_G(n) cho tin và z_G(u) cho user. HGT [18] là biến thể so sánh.
4. **Cổng hợp nhất tin:** h_n = z_T(n) + g_n ⊙ z_G(n), với g_n = σ(W_g[z_T(n); z_G(n)] + b_g).
5. **User encoder:** u_loc = MHSA + additive attention trên {h_n : n ∈ H_u} (như NRMS); u = u_loc + g_u ⊙ z_G(u), g_u là cổng tương tự.
6. **Chấm điểm và loss:** s(u, c) = uᵀh_c. Với mỗi tin được click, lấy K = 4 tin không click trong cùng impression; loss softmax cross-entropy: L = −log( e^{s+} / (e^{s+} + Σ_{k=1..K} e^{s−,k}) ). BPR và contrastive (InfoNCE với in-batch negatives) là các phương án so sánh (A5).

#### 6.2 Huấn luyện

Mini-batch theo impression; lấy mẫu đồ thị con quanh các node user và tin trong batch (PyTorch Geometric HeteroData + NeighborLoader). Adam, early stopping theo nDCG@10 trên validation 14/11. Hyperparameter cụ thể ở A.2. Có hai mức cài đặt đồ thị, đều không gây leakage:

- **Bản cơ bản (bắt buộc):** chỉ 3 đồ thị cố định. Train dùng Ghist, dựng từ cột History (mọi click trong đó xảy ra trước 09/11); validation dùng Ghist + click 09–13/11; test dùng Ghist + click 09–14/11. Cách này đơn giản vì không phải đổi đồ thị theo từng batch.
- **Bản đầy đủ (nên có):** snapshot theo ngày G<d; batch thuộc ngày d dùng G<d. Tận dụng được click trong tuần train nhưng phức tạp hơn khi cài đặt.

#### 6.3 Điểm mới so với công trình gần nhất

| | Đồ thị dùng | Phạm vi đồ thị | Biểu diễn user |
|---|---|---|---|
| GERL [7] | User, tin (hai phía) | Toàn cục | Embedding user + láng giềng bậc cao trên đồ thị user-tin |
| DIGAT [10] | Tin, chủ đề | Cục bộ theo từng tin ứng viên và từng user | Đồ thị tin-chủ đề từ lịch sử user |
| GLORY [11] | 2 đồ thị đồng nhất tách rời: tin-tin và thực thể-thực thể | Toàn cục | Lịch sử click + embedding toàn cục của tin |
| PromptHG [12] | Tin, thực thể do LLM sinh (+ chuỗi click) | Toàn cục, dị thể | Từ chuỗi click (chi tiết chưa công bố đầy đủ) |
| THG-Rec | 1 đồ thị dị thể: user, tin, thực thể, subcategory, category; 6 quan hệ | Toàn cục, snapshot theo thời gian | Inductive (không user ID): attention lịch sử + node user trên đồ thị, hợp nhất qua cổng |

Cụ thể, điểm mới gồm:

- **N1:** gom mọi loại node và cạnh của MIND vào một đồ thị dị thể duy nhất (theo góp ý), có node user inductive và cổng quay về nội dung.
- **N2:** so sánh có kiểm soát G0–G5 trên cùng backbone và cùng protocol để trả lời “dạng đồ thị nào tốt nhất”.
- **N3:** đồ thị snapshot theo thời gian và đo riêng mức leakage của mô hình đồ thị.
- **N4 (tùy chọn):** thêm node chủ đề/ý định do LLM trích xuất.

Nhóm không đặt mục tiêu vượt SOTA tuyệt đối (ví dụ các mô hình fine-tune PLM lớn); đóng góp chính là phân tích có kiểm soát. Vì PromptHG có hướng gần nhất, nhóm sẽ đọc bản đầy đủ khi được công bố và điều chỉnh điểm mới nếu trùng.

### 7. Expected Results

| Phát hiện dự kiến | Thí nghiệm kiểm chứng |
|---|---|
| THG-Rec > content-only tốt nhất (B6–B8) trên nDCG@10/AUC; ngang hoặc hơn GLORY nếu tái lập được (RQ1) | E2: so sánh chính, 5 seed, paired t-test |
| G5 (dị thể) ≥ đồ thị đồng nhất tốt nhất; G1 (Graph-NRMS) cải thiện ít so với G0 (RQ2) | E3: G0–G5 cùng backbone; E4: bỏ từng quan hệ |
| Lợi ích lớn nhất ở user lịch sử ngắn và tin chưa từng được click (RQ3) | E5: đánh giá theo nhóm user và nhóm tin |
| Random split / đồ thị tĩnh thổi phồng metric, mô hình đồ thị bị nhiều hơn (RQ4) | E1: so sánh 3 protocol |
| Thứ hạng giữa các mô hình ổn định qua các ngày | E6: expanding window 4 mốc |

**Phạm vi theo mức ưu tiên.** Thực nghiệm được chia ba mức (Bảng A.1). Riêng mức Bắt buộc đã đủ trả lời RQ1–RQ4 và đáp ứng các nhận xét của giảng viên. Mức Nên có và Có thì tốt chỉ làm khi mức trước đã xong và còn thời gian/GPU, nên nếu bị cắt cũng không ảnh hưởng đến kết luận chính.

**Backup plan nếu kết quả âm.**

- Đồ thị không giúp tổng thể: báo cáo như một kết quả âm có giá trị, kèm E5 để chỉ ra nhóm user/tin mà đồ thị có ích hoặc có hại.
- Đồ thị dị thể quá nặng: bỏ R6, giảm fanout, hoặc tính trước z_G một lần cho mỗi snapshot rồi dùng như feature cố định.
- Không tái lập được GLORY trong thời gian cho phép: báo cáo G2 (đồ thị tin-tin kiểu GLORY trên backbone của nhóm) thay thế, và ghi rõ hạn chế.
- Không tái lập được NRMS: dùng cài đặt của Microsoft Recommenders.

### 8. Preliminary Results

Mọi kết quả dưới đây chạy trên MIND-small theo protocol GTS ở mục 4.2 (validation 14/11: 30.270 impression; test 15/11: 73.152 impression), seed 0, một lần chạy, chưa có kiểm định thống kê. Mọi mô hình được chấm bằng cùng một bộ đánh giá; code, config, manifest và log ở A.3.

#### 8.1 E0: dữ liệu và đồ thị

Thống kê split và theo ngày ở Bảng A.2, A.3 (tóm tắt ở 3.3). Năm quan hệ R1–R5 và ba đồ thị của bản cơ bản (mục 6.2) đã được dựng. R1 của Ghist lấy từ History tại impression train đầu tiên của mỗi user; click trong impression train chỉ được thêm nếu xảy ra trước ngày cutoff của snapshot.

| Đồ thị | # Node | # Cạnh | Bậc TB | Mật độ | # Cộng đồng | Modularity Q | NMI |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ghist (train) | 147.127 | 1.422.581 | 19,32 | 1,31e-4 | 25 | 0,420 | 0,152 |
| Ghist + click 09–13/11 (val) | 147.925 | 1.622.271 | 21,91 | 1,48e-4 | 60 | 0,396 | 0,172 |
| Ghist + click 09–14/11 (test) | 148.019 | 1.672.064 | 22,57 | 1,52e-4 | 38 | 0,379 | 0,175 |

*Bảng 2. Chỉ số SNA của ba đồ thị bản cơ bản (vô hướng hóa trước khi tính; cả ba đều liên thông). Cộng đồng theo Louvain; NMI giữa cộng đồng và category của tin.*

**Nhận xét.** Đồ thị rất thưa nhưng liên thông, nên tin chưa có click vẫn tới được user và tin khác qua thực thể và subcategory. Modularity 0,38–0,42 cho thấy cấu trúc cộng đồng rõ, trong khi NMI với category chỉ 0,15–0,17: cộng đồng trên đồ thị không trùng với category. Đây là dấu hiệu gián tiếp rằng đồ thị mang thông tin khác metadata (liên quan H2); cần E3 để kiểm chứng trực tiếp.

#### 8.2 Kết quả baseline

| Baseline | AUC | MRR | nDCG@5 | nDCG@10 | nDCG@10 (val) |
|---|---:|---:|---:|---:|---:|
| B1 Random | 0,4992 | 0,2179 | 0,2224 | 0,2855 | 0,2626 |
| B2 Popularity (cumulative) | 0,5318 | 0,2382 | 0,2460 | 0,3098 | 0,2778 |
| B2 Popularity (24 giờ) | 0,5355 | 0,2395 | 0,2480 | 0,3125 | 0,2828 |
| B3 Category match | 0,6046 | 0,2937 | 0,3196 | 0,3787 | 0,3372 |
| B4 Semantic match (MiniLM) | 0,6350 | 0,3079 | 0,3366 | 0,3956 | 0,3764 |

*Bảng 3. Kết quả baseline trên test 15/11 (73.152 impression), cột cuối là validation 14/11. GTS, seed 0.*

**Cài đặt thực tế.**

- B1: điểm giả ngẫu nhiên theo seed, tái lập được.
- B2: số click của tin trong các impression trước 00:00 ngày đánh giá (toàn bộ quá khứ hoặc 24 giờ gần nhất), không cộng History.
- B3: tần suất subcategory (fallback về category) trong History.
- B4: cosine giữa embedding all-MiniLM-L6-v2 đóng băng (title + abstract, 384 chiều) của tin ứng viên và trung bình embedding History.

B3, B4 chưa cập nhật hồ sơ user bằng click 09–14/11, trong khi mô hình đồ thị sẽ dùng các click này; điểm khác về nguồn thông tin này sẽ được ghi rõ khi so sánh.

**Nhận xét.** Thứ tự B1 < B2 < B3 < B4 đúng kỳ vọng và giống nhau trên validation và test. B4 không cần huấn luyện nhưng đạt nDCG@10 = 0,3956, cao nhất; đây là mốc mà B6 và THG-Rec phải vượt. Popularity chỉ hơn Random 0,024–0,027 nDCG@10: tin được click nhiều trước đó chưa chắc được click ở ngày sau, phù hợp với tỉ lệ cao tin chưa có click ở 3.3. B2 24 giờ nhỉnh hơn bản tích lũy, gợi ý độ mới của tín hiệu quan trọng hơn tổng số click.

#### 8.3 E1: ảnh hưởng của leakage (RQ4)

| Protocol (mô hình B2 cumulative) | # Impression test | AUC | nDCG@10 | Chênh nDCG@10 so với GTS |
|---|---:|---:|---:|---|
| GTS (chuẩn): đếm click trước 15/11 | 73.152 | 0,5318 | 0,3098 | – |
| GTS + đếm click trên cả 09–15/11 (gồm nhãn test) | 73.152 | 0,5994 | 0,3723 | +0,0625 (+20,2%) |
| Random split 80/10/10 trên 09–15/11 | 23.013 | 0,6009 | 0,3742 | +0,0644 (+20,8%)* |

*Bảng 4. E1 trên test, seed 0. \* Random split có tập test khác, chỉ dùng để tham khảo, không phải so sánh nhân quả.*

Cùng mô hình, cùng 73.152 impression test, chỉ cần đếm popularity bằng dữ liệu chứa nhãn tương lai đã làm nDCG@10 tăng 20,2%, đưa B2 từ gần Random lên gần bằng B3. Trên validation, mức tăng là 14,9% (đếm trên cả 09–15/11) và 34,0% (random split). Kết quả này xác nhận vế đầu của H4. Đây là kết quả ban đầu với B2. Bản cập nhật ngày 06/12 đã có E1 G1/G5 đủ 5 seed và E4 bốn biến thể đủ 3 seed; xem [tổng hợp mới](../follow-up-experiments.md).

#### 8.4 Kết quả theo nhóm user (E5, sơ bộ)

| Độ dài History | # Impression | B1 | B2 cum. | B3 | B4 | B4 – B1 |
|---|---:|---:|---:|---:|---:|---:|
| Rỗng | 2.214 | 0,2942 | 0,3170 | 0,3004 | 0,3004 | +0,006 |
| Ngắn | 17.974 | 0,3231 | 0,3553 | 0,3809 | 0,4092 | +0,086 |
| Trung bình | 35.034 | 0,2797 | 0,3083 | 0,3837 | 0,4020 | +0,122 |
| Dài | 17.930 | 0,2580 | 0,2663 | 0,3764 | 0,3812 | +0,123 |

*Bảng 5. nDCG@10 trên test theo độ dài History; ngưỡng nhóm là phân vị học từ train.*

Số ứng viên mỗi impression khác nhau giữa các nhóm, nên nhóm so sánh mức tăng so với B1 trong cùng nhóm thay vì giá trị tuyệt đối. Mức tăng của B4 ở user History ngắn (+0,086) thấp hơn rõ so với nhóm trung bình và dài (+0,12): mô hình chỉ dùng nội dung yếu nhất ở đúng nhóm mà H3 kỳ vọng đồ thị giúp nhiều nhất. Với user không có History, B3 và B4 không có tín hiệu (AUC = 0,50), chỉ B2 hơn Random. Phân nhóm theo tin đã/chưa có click hiện còn quá thô (88% impression thuộc nhóm “mixed”, Bảng A.5) nên chưa trả lời được vế tin của H3.

#### 8.5 Kết quả bổ sung B5–B8

**Thiết lập.** Đánh giá trên MIND-small theo Global Temporal Split ở mục 4.2. Validation ngày 14/11/2019 dùng dữ liệu huấn luyện ngày 09–13/11. Test ngày 15/11/2019 dùng dữ liệu huấn luyện ngày 09–14/11. Các chỉ số được tính theo từng impression rồi lấy trung bình bằng cùng bộ đánh giá với B1–B4.

| Baseline | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|
| B5 LightGCN | 0,532011 | 0,237500 | 0,245743 | 0,309199 |
| B6 NRMS-GloVe | 0,648586 | 0,310196 | 0,339312 | 0,401773 |
| B7 NRMS-PLM | 0,625729 | 0,294076 | 0,321489 | 0,384864 |
| B8 Late Fusion | 0,633727 | 0,306672 | 0,335082 | 0,394115 |

*Bảng 6. Kết quả B5–B8 trên test (73.152 impression), seed 0.*

| Baseline | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|
| B5 LightGCN | 0,494454 | 0,199933 | 0,200360 | 0,261652 |
| B6 NRMS-GloVe | 0,636466 | 0,282727 | 0,301548 | 0,361934 |
| B7 NRMS-PLM | 0,615795 | 0,269498 | 0,285907 | 0,345192 |
| B8 Late Fusion | 0,638904 | 0,294717 | 0,316727 | 0,375774 |

*Bảng 7. Kết quả B5–B8 trên validation (30.270 impression), seed 0.*

**Cài đặt thực tế.** B5 huấn luyện LightGCN trên Ghist và dùng Ghist cộng các cạnh click trước mốc đánh giá khi chấm điểm. User hoặc tin thiếu embedding dùng B2 tích lũy. B6 dùng NRMS với GloVe 300 chiều và tối đa 30 token tiêu đề. B7 giữ cố định embedding MiniLM 384 chiều của tiêu đề và tóm tắt, chỉ huấn luyện bộ mã hóa user NRMS. B8 dùng cùng embedding và giới hạn 50 tin History như B7, lấy trung bình rồi chấm bằng tích vô hướng.

**Nhận xét.** B6 đạt nDCG@10 cao nhất trong B5–B8 trên test (0,401773), hơn B4 khoảng 0,0062 điểm theo kết quả ở mục 8.2. B8 đạt nDCG@10 cao nhất trong B5–B8 trên validation (0,375774) và cao hơn B7 ở cả hai tập. B5 đạt nDCG@10 0,309199 trên test, gần với B2 tích lũy ở mục 8.2.

**Giới hạn.** Đây là kết quả sơ bộ với một seed. B5 chạy 5 epoch trên CPU, B6 và B7 chạy 1 epoch trên GPU, còn B8 không huấn luyện. Các chênh lệch chưa qua kiểm định thống kê và chưa đại diện cho thí nghiệm E2 với 5 seed.

**Mã nguồn và số liệu.** B5 (`2d76f04`, branch `feat/b5-lightgcn`) | B6 (`d67e5e9`, `feat/b6-nrms-glove`) | B7 (`79d501c`, `feat/b7-nrms-plm`) | B8 (`0f33a86`, `feat/b8-late-fusion`) | Hướng dẫn và kết quả: `docs/neural-baselines.md` trên `feat/b8-late-fusion`.

## References

1. F. Wu, Y. Qiao, J.-H. Chen, C. Wu, T. Qi, J. Lian, D. Liu, X. Xie, J. Gao, W. Wu, M. Zhou. MIND: A Large-scale Dataset for News Recommendation. ACL 2020. https://msnews.github.io/
2. C. Wu, F. Wu, S. Ge, T. Qi, Y. Huang, X. Xie. Neural News Recommendation with Multi-Head Self-Attention (NRMS). EMNLP-IJCNLP 2019.
3. C. Wu, F. Wu, M. An, J. Huang, Y. Huang, X. Xie. Neural News Recommendation with Attentive Multi-View Learning (NAML). IJCAI 2019.
4. M. An, F. Wu, C. Wu, K. Zhang, Z. Liu, X. Xie. Neural News Recommendation with Long- and Short-term User Representations (LSTUR). ACL 2019.
5. H. Wang, F. Zhang, X. Xie, M. Guo. DKN: Deep Knowledge-Aware Network for News Recommendation. WWW 2018.
6. X. He, K. Deng, X. Wang, Y. Li, Y. Zhang, M. Wang. LightGCN: Simplifying and Powering Graph Convolution Network for Recommendation. SIGIR 2020.
7. S. Ge, C. Wu, F. Wu, T. Qi, Y. Huang. Graph Enhanced Representation Learning for News Recommendation (GERL). WWW 2020.
8. L. Hu, C. Li, C. Shi, C. Yang, C. Shao. Graph Neural News Recommendation with Long-term and Short-term Interest Modeling (GNewsRec). Information Processing & Management 57(2), 2020.
9. C. Wu, F. Wu, Y. Huang, X. Xie. User-as-Graph: User Modeling with Heterogeneous Graph Pooling for News Recommendation. IJCAI 2021.
10. Z. Mao, J. Li, H. Wang, X. Zeng, K.-F. Wong. DIGAT: Modeling News Recommendation with Dual-Graph Interaction. Findings of EMNLP 2022. arXiv:2210.05196
11. B. Yang, D. Liu, T. Suzumura, R. Dong, I. Li. Going Beyond Local: Global Graph-Enhanced Personalized News Recommendations (GLORY). RecSys 2023. arXiv:2307.06576; code: github.com/tinyrolls/GLORY
12. D. Kieu, D. C. Zhang, M.-D. Nguyen, Q. Wu, M. Xu, D. D. Le. PromptHG: Prompt-Enhanced Heterogeneous Graph for Personalized News Recommendation. ECIR 2026.
13. H.-D. Kieu, Q. Wu, D. C. Zhang, M. Xu, M. D. Nguyen, D. D. Le. Enhancing News Recommendation with Hierarchical LLM Prompting (PNR-LLM). arXiv:2504.20452, 2025.
14. A. Iana, G. Glavaš, H. Paulheim. Simplifying Content-Based Neural News Recommendation: On User Modeling and Training Objectives. SIGIR 2023. arXiv:2304.03112
15. Y. Ji, A. Sun, J. Zhang, C. Li. A Critical Study on Data Leakage in Recommender System Offline Evaluation. ACM TOIS, 2023. doi:10.1145/3569930
16. D. Gusak, A. Volodkevich, A. Klenitskiy, A. Vasilev, E. Frolov. Time to Split: Exploring Data Splitting Strategies for Offline Evaluation of Sequential Recommenders. RecSys 2025. arXiv:2507.16289
17. M. Schlichtkrull, T. N. Kipf, P. Bloem, R. van den Berg, I. Titov, M. Welling. Modeling Relational Data with Graph Convolutional Networks (R-GCN). ESWC 2018.
18. Z. Hu, Y. Dong, K. Wang, Y. Sun. Heterogeneous Graph Transformer. WWW 2020.
19. W. L. Hamilton, R. Ying, J. Leskovec. Inductive Representation Learning on Large Graphs (GraphSAGE). NeurIPS 2017.
20. D. Liu, D. Greene, I. Li, X. Jiang, R. Dong. Topic-Centric Explanations for News Recommendation. arXiv:2306.07506, 2023 (thống kê MIND-small, Table 1).
21. C. Wu, F. Wu, T. Qi, Y. Huang. Empowering News Recommendation with Pre-trained Language Models (PLM-NR). SIGIR 2021.
22. N. Reimers, I. Gurevych. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP 2019.

## Appendix

### A.1 Timeline

| Thời gian | Công việc | Phụ trách |
|---|---|---|
| 14/10 – 20/10 | Nộp v2; tải MIND-small, chạy EDA (E0), điền Bảng A.2, A.3; dựng quan hệ R1–R5 và 3 đồ thị của bản cơ bản | Nhiệm, Huy |
| 14/10 – 27/10 | Bộ đánh giá (AUC, MRR, nDCG, theo nhóm); B1–B4; E1 với Popularity | Phúc |
| 21/10 – 03/11 | B5, B6 (bắt buộc); B7, B8 (nên có) | Hoàng |
| 28/10 – 10/11 | THG-Rec bản cơ bản; E3 (G0, G1, G2, G3, G5) | Huy, Nhiệm |
| 11/11 – 17/11 | E1, E2, E5 (bắt buộc); E4 và snapshot theo ngày (nên có) | Cả nhóm |
| 18/11 – 24/11 | Mức có thì tốt nếu còn thời gian: GLORY, G4/R6, HGT, E6, E7 | Thành viên đã xong phần của mình |
| 18/11 – 30/11 | Phân tích SNA, error analysis, technical report, slides, code + README cho pre-defense (điều chỉnh theo lịch môn học) | Cả nhóm |

### A.2 Experimental plan

#### 0. Mức ưu tiên

| Mức | Nội dung | Trả lời được |
|---|---|---|
| Bắt buộc | E0 (EDA + SNA); baseline B1–B6; THG-Rec bản cơ bản (R-GCN 1–2 lớp, quan hệ R1–R5, đồ thị Ghist như 6.2); E1 (leakage), E2 (so sánh chính, 5 seed), E3 với G0, G1, G2, G3, G5; E5 (theo nhóm) | RQ1–RQ4; đủ các nhận xét của giảng viên |
| Nên có | Baseline B7 (NRMS-PLM), B8 (late fusion); E4 ablation A1–A5 (3 seed); đồ thị snapshot theo ngày G<d | Cải thiện đến từ đâu; độ chắc chắn của kết luận |
| Có thì tốt | B9 (tái lập GLORY); quan hệ R6 và đồ thị G4 (user-user); A6 (HGT); E6 (ổn định theo thời gian); E7 (node chủ đề/ý định do LLM trích xuất) | So với SOTA đồ thị; mở rộng theo biến thể đề tài |

*Bảng A.1. Ba mức ưu tiên của thực nghiệm. Làm xong mức trên mới chuyển sang mức dưới.*

#### 1. Dataset

Dataset: MIND-small (MINDsmall_train.zip, MINDsmall_dev.zip, msnews.github.io), thống kê tổng ở Bảng 1. Thống kê theo các split của protocol:

| Split | Ngày | # Impression | # Click | # User | # Tin ứng viên (lượt / duy nhất) |
|---|---|---:|---:|---:|---|
| Train (chọn tham số) | 09–13/11 | 126.695 | 189.519 | 46.012 | 4.621.015 / 16.978 |
| Validation | 14/11 | 30.270 | 46.825 | 20.179 | 1.222.429 / 6.144 |
| Train cuối | 09–14/11 | 156.965 | 236.344 | 50.000 | 5.843.444 / 20.288 |
| Test | 15/11 | 73.152 | 111.383 | 50.000 | 2.740.998 / 5.369 |

*Bảng A.2. Thống kê train/validation/test do E0 tính (`A2_split_statistics.csv`). Train cuối và Test khớp Bảng 1.*

| Ngày | # Imp. | # Click | CTR | # User | % user mới | # Tin ứng viên | % tin ứng viên chưa có click trước đó |
|---|---:|---:|---:|---:|---:|---:|---:|
| 09/11 | 13.570 | 20.179 | 3,85% | 9.865 | 100,00% | 4.225 | 59,08% |
| 10/11 | 15.048 | 21.774 | 4,19% | 10.726 | 62,64% | 4.464 | 61,40% |
| 11/11 | 32.799 | 48.077 | 4,12% | 21.298 | 65,67% | 6.095 | 69,16% |
| 12/11 | 33.654 | 51.528 | 4,37% | 22.011 | 43,51% | 5.900 | 70,03% |
| 13/11 | 31.624 | 47.961 | 3,89% | 20.884 | 28,08% | 6.084 | 68,84% |
| 14/11 (val) | 30.270 | 46.825 | 3,83% | 20.179 | 19,76% | 6.144 | 66,42% |
| 15/11 (test) | 73.152 | 111.383 | 4,06% | 50.000 | 88,11% | 5.369 | 61,26% |

*Bảng A.3. EDA theo ngày (`A3_daily_eda.csv`). CTR = click / lượt tin ứng viên; “user mới” là user lần đầu xuất hiện trong chuỗi dữ liệu; bảng 6 giờ (28 bucket) ở `A3_6hour_eda.csv`.*

**Data pipeline:**

1. Đọc behaviors.tsv/news.tsv; parse thời gian; tách impressions thành (tin, nhãn).
2. EDA theo ngày/6 giờ (E0); chọn ngưỡng nhóm user theo phân vị độ dài lịch sử chỉ từ dữ liệu train.
3. Tiền xử lý text: tokenize title/abstract (GloVe 300d, title ≤ 30 token) hoặc tính trước embedding PLM; lọc entity theo confidence.
4. Dựng quan hệ R1–R5 (R6 thuộc mức có thì tốt) và 3 đồ thị của bản cơ bản: Ghist, Ghist + click 09–13/11, Ghist + click 09–14/11 (đã xong, lưu dạng CSV cạnh trong `relations/` và `graphs/`, chuyển sang HeteroData khi huấn luyện; bản đầy đủ: snapshot G<d cho từng ngày).
5. Tạo mẫu huấn luyện: mỗi tin được click + K = 4 tin không click cùng impression; lưu config và seed.

#### 2. Evaluation protocol

Global temporal split như mục 4.2: chọn tham số trên 14/11, huấn luyện lại trên 09–14/11, test một lần trên 15/11. Metric: AUC, MRR, nDCG@5, nDCG@10 (script chính thức của MIND), cộng thêm metric theo nhóm. 5 seed {0, 1, 2, 3, 4}; paired t-test trên metric từng impression, hiệu chỉnh Holm.

**Cài đặt bộ đánh giá (`src/evaluation`):**

- Metric tính cho từng impression rồi lấy trung bình; impression không xác định được metric ghi null và đếm riêng.
- Nhóm History (rỗng/ngắn/trung bình/dài) dùng ngưỡng phân vị học từ train.
- Mô hình mới chỉ cần xuất score cho toàn bộ ứng viên (CSV) để được chấm bằng `evaluate_predictions.py`.

Hai điểm còn phải sửa:

- Điểm hòa đang xếp theo thứ tự ứng viên gốc của MIND, vốn mang một chút tín hiệu (khi History rỗng, B3/B4 cho mọi tin cùng điểm nhưng vẫn hơn B1 0,006 nDCG@10). Sẽ đổi sang phá hòa ngẫu nhiên theo seed.
- Đã có paired t-test + Holm cho E2/E3 và CI theo cụm user cho E5. Bootstrap CI chưa có artifact.

B2–B4 là tất định nên với chúng chỉ cần bootstrap CI, không cần nhiều seed.

#### 3. Baselines

B1–B9 như bảng ở mục 5. Xem kết quả B1–B8 ở mục 8.2 và 8.5, mã nguồn tại `src/baselines/`.

#### 4. Proposed method và cấu hình

| Tham số | Giá trị dự kiến | Tham số | Giá trị dự kiến |
|---|---|---|---|
| Chiều ẩn d | 256 | Learning rate (tune) | {1e-4, 3e-4, 1e-3} |
| Độ dài lịch sử | 50 tin gần nhất | Batch | 64 impression |
| K mẫu âm / click | 4 (cùng impression) | Epoch | ≤ 5, early stop theo val nDCG@10 |
| Số lớp GNN (tune) | {1, 2} | Dropout | 0.2 |
| Fanout mỗi quan hệ | [10, 5] | Top-k láng giềng R4, R6 | 10 |
| Thư viện | PyTorch, PyTorch Geometric, sentence-transformers, Microsoft Recommenders, NetworkX | Tái lập | Cố định seed, ghi phiên bản thư viện, lưu config YAML và kết quả CSV |

#### 5. Ablation

| ID | Biến thể | Trả lời câu hỏi | Ưu tiên |
|---|---|---|---|
| A1 | Bỏ node user / z_G(u) (u = u_loc) | Biểu diễn user trên đồ thị có cần không? | Nên có |
| A2 | Bỏ lần lượt từng quan hệ: R1, R2 + R5, R3, R4 (và thêm/bỏ R6) | Quan hệ nào đóng góp nhiều nhất (RQ2) | Nên có |
| A3 | Bỏ cổng (cộng thẳng z_T + z_G); chỉ dùng z_G | Cổng có giúp khi đồ thị thưa không? | Nên có |
| A4 | Text encoder GloVe-NRMS vs PLM đóng băng | Cải thiện đến từ đồ thị hay từ text encoder? | Nên có |
| A5 | Loss: softmax CE vs BPR vs InfoNCE | Ảnh hưởng của ranking loss | Nên có |
| A6 | GNN kiểu R-GCN vs HGT; 1 vs 2 lớp | Độ nhạy theo kiến trúc GNN | Có thì tốt |

#### 6. Experiment specifications

| ID | Mục tiêu | Biến thay đổi | Giữ cố định | Kết quả cần báo cáo | Ưu tiên |
|---|---|---|---|---|---|
| E0 | EDA + SNA | Bucket thời gian; đồ thị G1–G5 | – | Bảng A.2, A.3; phân phối bậc, thành phần liên thông, modularity, NMI với category | Bắt buộc |
| E1 | RQ4: leakage | Protocol: GTS + snapshot / random split 80-10-10 trên 09–15/11 / GTS + đồ thị tĩnh dựng từ cả 09–15/11 | Mô hình: B2, B6, G1, THG-Rec; tham số | Độ chênh metric so với GTS + snapshot, theo từng mô hình | Bắt buộc |
| E2 | RQ1: so sánh chính | THG-Rec vs B1–B6 (bắt buộc), B7–B8 (nên có), B9 (có thì tốt) | Protocol 4.2; 5 seed | Bảng AUC/MRR/nDCG mean ± std, p-value | Bắt buộc |
| E3 | RQ2: dạng đồ thị | G0, G1, G2, G3, G5 (G4 có thì tốt, vì cần R6) | Text encoder, GNN, loss, tham số | Bảng metric theo từng đồ thị | Bắt buộc |
| E4 | Ablation | A1–A5 (A6 có thì tốt) | Như E3; 3 seed | Bảng ablation | Nên có |
| E5 | RQ3: theo nhóm | Nhóm độ dài lịch sử; tin đã/chưa từng được click; category | Mô hình tốt nhất từ E2, E3 | Metric theo nhóm, khoảng tin cậy | Bắt buộc |
| E6 | Ổn định theo thời gian | Mốc test 12/11, 13/11, 14/11, 15/11 (train trên mọi ngày trước đó) | B2, mô hình content tốt nhất, THG-Rec (B9 nếu có); 3 seed | Đường metric theo ngày; thứ hạng mô hình | Có thì tốt |
| E7 | Biến thể LLM | Thêm node Topic/Intent do LLM mã nguồn mở cỡ nhỏ trích xuất từ title | Như E3 | G5 vs G5 + Topic | Có thì tốt |

### A.3 Kết quả bổ sung, code và log

| Nhóm impression | # Imp. | B1 | B2 cum. | B3 | B4 | AUC của B2 cum. |
|---|---:|---:|---:|---:|---:|---:|
| Chỉ có tin chưa có click | 5.757 | 0,6387 | 0,6438 | 0,7010 | 0,6988 | 0,500 |
| Hỗn hợp | 64.689 | 0,2351 | 0,2639 | 0,3349 | 0,3536 | 0,542 |
| Chỉ có tin đã có click | 2.706 | 0,7375 | 0,6959 | 0,7389 | 0,7551 | 0,350 |

*Bảng A.5. nDCG@10 trên test theo trạng thái click trước đó của các tin trong impression. Nhóm “hỗn hợp” chiếm 88%, cần chia lại ở mức tin ứng viên.*

Ở nhóm chỉ có tin đã có click, B2 có AUC 0,35, thấp hơn Random: trong các tin đều đã có click, tin phổ biến nhất hôm trước lại ít được click hơn ở ngày test. Trên validation nhóm này chỉ có 82 impression (AUC 0,63, ngược chiều), nên chưa kết luận; sẽ kiểm tra lại khi chia nhóm ở mức tin.

**Code, cấu hình, log.**

- Repo nhóm: github.com/nghiahangbobi-hub/SNA_-B.5_Building-an-Intelligent-Personalized-Content-Feed. Bộ đánh giá (`src/evaluation`), B1–B4 (`src/baselines`), E1 (`scripts/run_e1_leakage.py`), `configs/` dạng YAML.
- Kết quả:
  - `results/baselines/content_based/metrics.csv`: mọi metric, kèm SHA-256 của file nguồn;
  - `results/baselines/content_based/e1_inflation.csv`;
  - `results/baselines/content_based/groups/`: metric theo nhóm, validation và test;
  - `results/baselines/content_based/manifests/`: seed, phiên bản thư viện, checksum input/output;
  - `environment.json`.
- Kiểm thử: 7 module test (metric edge case, temporal cutoff, baseline, E1, prediction CSV, handoff, smoke pipeline): 199 passed, 42 subtests passed trên repo cá nhân (github.com/Nobita534/mind-temporal-eval-baselines, chứa log chạy gốc).
- E0: `A2_split_statistics.csv`, `A3_daily_eda.csv`, `A3_6hour_eda.csv`, `history_consistency_summary.csv`, `relations/` (R1–R5), `graphs/` (3 đồ thị), `SNA_graph_summary.csv`, `SNA_degree_distribution.csv`.

### A.4 Trạng thái thực nghiệm và việc tiếp theo

Cập nhật ngày 04/12/2026 từ các artifact đang lưu. [Bảng tổng hợp và nguồn số liệu](../follow-up-experiments.md)

| Hạng mục | Mức | Trạng thái | Kết quả còn cần bổ sung |
|---|---|---|---|
| E0, quan hệ và SNA | Bắt buộc | Đủ SNA riêng G1/G2/G3/G5 cho validation/test | Đã có 8 hàng thống kê, Louvain/NMI và phân phối bậc |
| Bộ đánh giá | Bắt buộc | Có metric chung, manifest và kiểm tra alignment | Giữ policy phá hòa trong mô tả protocol |
| B1–B4 | Bắt buộc | B1 đủ 5 seed; B2–B4 có seed 0 | Ghi tính tất định của B2–B4 |
| B5 LightGCN | Bắt buộc | Đủ 5 seed ở 50 epoch, chọn trên validation | Đã có artifact và kiểm định ghép cặp G5–B5 |
| B6 NRMS-GloVe | Bắt buộc | Có test 5 epoch qua 5 seed | Đã đưa vào bảng E2 |
| THG-Rec và E3 | Bắt buộc | Có G0/G1/G2/G3/G5 qua 5 seed | Đã tổng hợp mean ± std và kiểm định Holm |
| E1 leakage | Bắt buộc | G1/G5 đủ 5 seed cho cả ba protocol; có CI ghép cặp | Đã hoàn tất kế hoạch G1/G5; B6 random hiện seed 0, validation là phần mở rộng |
| E2 so sánh chính | Bắt buộc | B1/B5/B6/G5 đủ 5 seed; có kiểm định với B5/B6 | Ghi rõ baseline tất định và giới hạn B7 một epoch |
| E5 theo nhóm | Bắt buộc | Có 5 seed, category tin được click, CI theo user và Recall@10 cold/warm | Hiệu chỉnh so sánh nhóm khi kết luận kiểm định |
| B7/B8 | Nên có | Có seed 0 | B7 thêm seed; B8 ghi là tất định |
| E4 ablation | Nên có | Đủ 3 seed cấu hình chính cho R1/R3/R4/R2+R5; pilot lưu riêng | Bỏ R2+R5/R3 giảm điểm trung bình; R1/R4 gần 0; user/fusion/encoder/loss chưa chạy |
| E6/E7, G4/R6, B9, HGT | Có thì tốt | Chưa có bảng kết quả | Thực hiện khi mở rộng phạm vi thực nghiệm |

*Bảng A.6. Trạng thái đối chiếu proposal. Các mục 8.2–8.5 giữ số liệu lịch sử của những lượt chạy trước, bảng tổng hợp liên kết ở trên chứa kết quả cập nhật.*

---

## Ghi chú review (26/11/2026, không thuộc báo cáo)

Các điểm phát hiện khi rà code B5–B8 và đối chiếu với báo cáo; cần sửa ở bản nộp tiếp theo.

- **Mục 8.5 – B5:**
  - Validation AUC 0,494 và nDCG@10 0,2617 thấp hơn cả B1 (0,2626).
  - Nhiều khả năng chưa huấn luyện đủ: batch 32.768 trên 189.519 click chỉ cho khoảng 6 bước mỗi epoch, khoảng 30 bước Adam cho 5 epoch.
  - Trên test, 88% user không có node nên rơi về điểm B2, vì vậy kết quả gần trùng B2.
- **Mục 8.5 – B6:** B6 chỉ hơn B4 trên test; trên validation thì thấp hơn (0,3619 so với 0,3764). Với 1 seed chưa thể kết luận B6 mạnh hơn.
- **B8 ≈ B4:** embedding đã chuẩn hóa độ dài nên tích vô hướng cho cùng thứ hạng với cosine. B8 chỉ khác B4 ở giới hạn 50 tin History.
- **Đồ thị E0 thiếu user test:** `R1_clicked_Ghist_click_0914.csv` chỉ có 50.000 user của file train. THG-Rec (branch `feat/thg-rec`) dựng lại đồ thị trong `src/graphs/mind_graph.py` và đã thêm History của user ở ngày đánh giá.
- **THG-Rec bản cơ bản đã cài khác 6.1–6.2 ở ba điểm** (xem `docs/thg-rec.md`):
  - GNN chạy trên toàn bộ đồ thị thay cho lấy mẫu láng giềng;
  - GloVe chỉ dùng cho G0;
  - TransE chỉ dùng ở G3 và G5.
- **Chỗ chưa nhất quán trong báo cáo:**
  - Ngày phiên bản vẫn ghi v3 29/10.
  - Bảng "Nội dung mới trong v3" chưa có dòng B5–B8.
  - Cột "Việc tiếp theo" của B5/B6 trong A.4 chưa ghi việc cụ thể.
  - Link mã nguồn trỏ vào các branch chưa merge.
