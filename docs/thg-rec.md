# THG-Rec bản cơ bản và E3

THG-Rec giữ bộ mã hóa nội dung làm xương sống và thêm một GNN dị thể chạy trên đồ thị chỉ chứa dữ liệu trước mốc cắt (proposal mục 6). E3 so sánh các dạng đồ thị G0, G1, G2, G3, G5 trên cùng backbone, cùng protocol và cùng tham số.

Mã nguồn:

- [mind_graph.py](../src/graphs/mind_graph.py): dựng R1–R5 và hai snapshot.
- [thg_rec.py](../src/models/thg_rec.py): mô hình, vòng huấn luyện, chấm điểm.
- [run_thg_rec.py](../scripts/run_thg_rec.py): chạy một cấu hình E3.
- [build_graph_snapshots.py](../scripts/build_graph_snapshots.py): thống kê đồ thị và kiểm tra coverage.
- [summarize_thg.py](../scripts/summarize_thg.py): gom các lần chạy thành bảng E3.
- Test: [test_thg_graph.py](../tests/test_thg_graph.py) và [test_thg_rec.py](../tests/test_thg_rec.py).

## Đồ thị

| Quan hệ | Cạnh | Cách dựng |
|---|---|---|
| R1 | user – tin | History của mọi user; thêm click của impression trước mốc cắt khi chấm điểm |
| R2 | tin – thực thể | Entity trong title và abstract (lọc theo `--min-entity-confidence`, mặc định 0) |
| R3 | tin – subcategory – category | Từ metadata; subcategory có id `category::subcategory` như E0 |
| R4 | tin – tin | Hai click liên tiếp của cùng user: History trước, rồi các impression có đúng một click theo thời gian; timestamp trùng được xếp theo chuỗi ID impression. Impression có từ hai click trở lên là điểm ngắt. Giữ top-10 tin kế tiếp theo số lần |
| R5 | thực thể – thực thể | Hai entity cùng xuất hiện trong một tin |

Mỗi quan hệ truyền tin theo cả hai chiều, mỗi chiều có ma trận trọng số riêng. R5 dùng chung một ma trận cho cả hai chiều.

| Cấu hình | Quan hệ | Loại node của GNN |
|---|---|---|
| G0 | không có | không có GNN |
| G1 | R1 | user, tin |
| G2 | R4 | tin |
| G3 | R2 + R5 | tin, thực thể |
| G5 | R1–R5 | user, tin, thực thể, subcategory, category |
| G5_without_R1 | R2, R3, R4, R5 | tin, thực thể, subcategory, category |
| G5_without_R3 | R1, R2, R4, R5 | user, tin, thực thể |
| G5_without_R4 | R1, R2, R3, R5 | user, tin, thực thể, subcategory, category |
| G5_without_R2_R5 | R1, R3, R4 | user, tin, subcategory, category |

G4 cần R6 (user–user), thuộc mức "có thì tốt", nên chưa cài.

**Hai snapshot của bản cơ bản (mục 6.2).** Hai snapshot dùng chung một tập node:

- **`train` (Ghist):** History của mọi user, R4 lấy từ thứ tự History, cùng các quan hệ nội dung. Snapshot này không có click nào của impression. Vì vậy cạnh (u, tin được click) mà mô hình đang học dự đoán không bao giờ nằm sẵn trong đồ thị huấn luyện.
- **`score`:** Ghist, cộng thêm click của mọi impression trước 00:00 ngày đánh giá (R1, R4). Validation dùng click 09–13/11, test dùng click 09–14/11.

**Quy tắc chống leakage, đều có test:**

- Impression nguồn phải trước mốc cắt.
- Impression đánh giá chỉ góp user, History và id ứng viên. Đổi nhãn của ngày đánh giá thì đồ thị không đổi.
- Tin trong đồ thị chỉ lấy từ các impression của pha đó. Vì vậy lúc chạy validation, tin chỉ có ở ngày 15/11 không xuất hiện.
- Tin ứng viên mới chỉ nối vào đồ thị qua R2/R3.

**Khác với đồ thị E0 (`results/e0_eda/`):** cần báo Nhiệm ba điểm.

1. **User test có node.** Đồ thị thêm History của user chỉ xuất hiện ở ngày đánh giá, nên coverage user là 1.
2. **R4 ngắt chuỗi.** Ở impression có nhiều click, R4 ngắt chuỗi tại đó. `scripts/run_e0_eda.py` đã được sửa cùng chính sách ngày 04/12/2026. Mặc định dùng cùng quy tắc timestamp/ID với THG-Rec; `--r4-tie-policy timestamp_group` tái tạo đúng mọi cạnh và trọng số của ba đồ thị trong ZIP E0 lịch sử. Xem [đối chiếu hai chế độ E0](follow-up-experiments.md#kiểm-tra-tái-lập-trên-môi-trường-mới).
3. **Tập tin giới hạn theo pha.** Tin trong đồ thị giới hạn theo pha, không lấy toàn bộ `news.tsv`.

## Mô hình (d = 256)

1. **Text encoder z_T:**
   - **PLM:** embedding MiniLM đóng băng từ cache của B4, đi qua Linear 384 → 256.
   - **GloVe (chỉ G0):** news encoder kiểu NRMS trên title, gồm MHSA 16 × 16 và additive attention, tối đa 30 token. Vocabulary học trên phân vùng huấn luyện, như B6.
2. **Feature node:**
   - **Tin:** Linear([z_T; trung bình TransE của các entity]). Phần TransE có ở G3, G5 và các ablation còn giữ R2; bỏ R2+R5 thì bỏ cả đặc trưng thực thể.
   - **Thực thể:** Linear(TransE 100 chiều). Entity thiếu vector dùng một vector học được.
   - **Subcategory và category:** embedding học được.
   - **User:** trung bình z_T của 50 tin cuối trong History. Feature này không dùng user ID, nên chấm được cả user chỉ có ở ngày test.
3. **GNN theo quan hệ (R-GCN), 2 lớp:**
   `h' = LayerNorm(h + ReLU(W0_type h + Σ_r mean_{w ∈ N_r(v)} W_r h_w))`. W0 và LayerNorm riêng cho từng loại node.
4. **Cổng hợp nhất tin:** `h_n = z_T + σ(W_g[z_T; z_G]) ⊙ z_G`.
5. **User encoder:** `u_loc` là MHSA + additive attention trên `h_n` của 50 tin cuối trong History của impression, như B6/B7. Cấu hình có R1 có thêm cổng `u = u_loc + σ(W[u_loc; z_G(u)]) ⊙ z_G(u)`. Cấu hình không có node user dùng `u = u_loc`.
6. **Chấm điểm và loss:**
   - Điểm là `s = uᵀh_c`.
   - Mỗi click đi kèm K = 4 tin không click lấy từ cùng impression. Nếu thiếu thì lấy lặp, như B6.
   - Loss là softmax cross-entropy.
   - Tối ưu bằng Adam, lr mặc định 1e-4, batch 64 click, dropout 0,2.

## Chỗ khác với proposal 6.1–6.2

| Proposal | Bản cơ bản | Lý do |
|---|---|---|
| Lấy mẫu láng giềng kiểu GraphSAGE (fanout 10/5) | GNN chạy trên toàn bộ snapshot ở mỗi bước, với ma trận kề CSR cố định | Không cần PyTorch Geometric; đồ thị MIND-small vừa bộ nhớ GPU |
| Text encoder chọn theo B6/B7 cho mọi cấu hình | GloVe chỉ dùng cho G0. G1–G5 dùng PLM | Mã hóa GloVe cho toàn bộ khoảng 65 nghìn tin ở mỗi bước quá nặng. E3 so sánh trên backbone PLM; G0-GloVe là mốc tham chiếu |
| Feature tin luôn có TransE | TransE chỉ có ở G3, G5 | Giữ G1/G2 không có thông tin thực thể, để tách được đóng góp của R2 + R5 |
| Trọng số cạnh (confidence, số lần) | Trung bình đều theo công thức R-GCN `1/\|N(v, r)\|`. Trọng số chỉ dùng để chọn top-10 của R4 | Bản cơ bản |
| Batch 64 impression | Batch 64 click, mỗi click một mẫu | Giống B6 |
| — | Click không có History bị bỏ khi huấn luyện | Giống B6. Mọi cấu hình G dùng đúng cùng tập mẫu |

## Chạy

GPU chạy trên Kaggle hoặc Colab. Cài thư viện bằng `pip install -r requirements.txt`, không cần PyTorch Geometric. Trên máy Windows, nếu đường dẫn repo quá dài khiến `pip` báo `WinError 206`, hãy tạo venv ở thư mục ngắn hơn.

```bash
# 0. Test trên máy (torch CPU)
python -m pytest tests/test_thg_graph.py tests/test_thg_rec.py

# 1. Cache MiniLM (dùng chung với B4/B7) và thống kê đồ thị; coverage user/ứng viên phải bằng 1
python -m scripts.cache_plm_embeddings --output-dir data/cache/minilm
python -m scripts.build_graph_snapshots --output outputs/thg/graph_summary.json

# 2. G0 trên validation: chọn encoder và số epoch (chosen_epoch trong model_provenance.json)
python -m scripts.run_thg_rec --graph G0 --split validation --encoder plm --embedding-cache data/cache/minilm \
    --device cuda --output-dir outputs/thg/G0-plm-val
python -m scripts.run_thg_rec --graph G0 --split validation --encoder glove --glove data/cache/glove.6B.300d.txt \
    --device cuda --output-dir outputs/thg/G0-glove-val

# 3. G1, G2, G3, G5 trên validation (G3, G5 đọc data/raw/{train,dev}/entity_embedding.vec)
for G in G1 G2 G3 G5; do
  python -m scripts.run_thg_rec --graph $G --split validation --embedding-cache data/cache/minilm \
      --device cuda --output-dir outputs/thg/$G-plm-val
done

# 4. Test: huấn luyện lại 09–14/11 với --epochs = chosen_epoch của cấu hình đó, 5 seed
for SEED in 0 1 2 3 4; do
  python -m scripts.run_thg_rec --graph G5 --split test --epochs <chosen_epoch> --seed $SEED \
      --embedding-cache data/cache/minilm --device cuda --output-dir outputs/thg/G5-plm-test-s$SEED
done

# 5. Bảng E3 (mean ± std theo seed)
python -m scripts.summarize_thg outputs/thg/*-val outputs/thg/*-test-s* --output-dir outputs/thg/e3
```

Một số tham số chỉnh được: `--learning-rate` (grid {1e-4, 3e-4, 1e-3}), `--layers` ({1, 2}), `--batch-size`, `--r4-top-k`, `--min-entity-confidence`. Mọi giá trị dùng trong lần chạy đều được ghi vào `model_provenance.json`.

**Chọn epoch:**

- **Validation:** sau mỗi epoch, mô hình chấm ngày 14/11. Script giữ điểm của epoch có nDCG@10 tốt nhất và ghi `chosen_epoch` vào provenance.
- **Test:** huấn luyện đúng `--epochs` epoch rồi chấm ngày 15/11 một lần. Script không đọc nhãn test. Nhãn chỉ được bộ đánh giá chung đọc sau khi đã ghi xong điểm.

**Mỗi lần chạy ghi ra:**

- `candidate_scores.csv`;
- `model_provenance.json`, có cấu hình, `epoch_log`, hash mã nguồn và cờ `code_dirty`;
- `epoch_log.json`;
- `graph_summary.json`, gồm số node/cạnh, node cô lập và coverage;
- `metrics/`, do `evaluate_external` tạo;
- `per_impression/`.

Chỉ commit `metrics/` và `model_provenance.json`.

## Chi phí đo trên máy (CPU, chưa đo GPU)

Đo trên dữ liệu giả có kích thước như MIND-small test: 82 nghìn user, 65 nghìn tin, 35 nghìn thực thể, 2,7 triệu cạnh R1 mỗi chiều.

- Dựng snapshot: khoảng 40 giây.
- Tạo ma trận thưa: khoảng 15 giây.
- Một bước huấn luyện G5 (batch 64) trên CPU: khoảng 20 giây.

Vì vậy việc huấn luyện phải chạy trên GPU. Một epoch có khoảng 3 nghìn bước. Nếu epoch quá chậm, hãy tăng `--batch-size`, vì chi phí mỗi bước chủ yếu nằm ở GNN toàn đồ thị chứ không phụ thuộc kích thước batch.
