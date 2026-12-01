# B5–B8 trên MIND-small

Từ thư mục gốc, cài thư viện bằng `python -m pip install -r requirements.txt`. Các lệnh dưới đây đọc `behaviors.tsv` và `news.tsv` từ `data/raw/train/` và `data/raw/dev/` theo mặc định. Nếu dữ liệu nằm ở thư mục khác, truyền đường dẫn qua `--train-behaviors`, `--dev-behaviors` và `--news`.

## B5 LightGCN

```powershell
python -m scripts.run_neural_baselines --model B5_lightgcn --split validation --output-dir outputs/b5-validation
python -m scripts.run_neural_baselines --model B5_lightgcn --split test --output-dir outputs/b5-test
```

Validation huấn luyện trên các impression ngày 09–13/11/2019. Test huấn luyện lại trên dữ liệu 09–14/11/2019. Có thể đặt `--seed`, `--epochs`, `--batch-size` và `--learning-rate`. Mặc định dùng CPU. Dùng `--device cuda` với bản PyTorch hỗ trợ GPU.

B5 huấn luyện trên đồ thị hai phía `Ghist`, lấy History từ impression huấn luyện sớm nhất của mỗi user. BPR lấy bốn mẫu âm trong cùng impression từ các tin có ID trong snapshot, lấy lặp nếu thiếu. Khi chấm, LightGCN lan truyền embedding trên `Ghist` cộng các cạnh click trước cutoff. Cặp có embedding dùng sigmoid của tích vô hướng. Tin mới hoặc user chưa có embedding dùng điểm B2 tích lũy.

Mỗi lần chạy lưu `candidate_scores.csv`, `model_provenance.json`, `metrics/overall.csv`, `metrics/groups.csv`, `metrics/manifest.json` và kết quả theo impression. Bộ đánh giá dùng chung với B1–B4.

## Kết quả MIND-small

Chạy trên CPU với seed 0, 5 epoch và các tham số mặc định.

| Tập | Impressions | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Validation | 30.270 | 0,494454 | 0,199933 | 0,200360 | 0,261652 |
| Test | 73.152 | 0,532011 | 0,237500 | 0,245743 | 0,309199 |

[LightGCN](https://arxiv.org/abs/2002.02126)

## B6 NRMS-GloVe

Mã nguồn B6 nằm tại [b6_nrms_glove.py](../src/baselines/b6_nrms_glove.py).

Dùng tệp GloVe 300 chiều đã giải nén. Ví dụ bên dưới dùng `glove.6B.300d.txt` của Stanford. [Stanford GloVe](https://github.com/stanfordnlp/GloVe)

```powershell
python -m scripts.run_neural_baselines --model B6_nrms_glove --split validation --glove data/cache/glove.6B.300d.txt --output-dir outputs/b6-validation
python -m scripts.run_neural_baselines --model B6_nrms_glove --split test --glove data/cache/glove.6B.300d.txt --output-dir outputs/b6-test
```

B6 mã hóa tối đa 30 token mỗi tiêu đề và 50 tin trong History bằng multi-head self-attention và additive attention. Vocabulary học trên phân vùng huấn luyện, word embeddings khởi tạo từ GloVe và được cập nhật khi huấn luyện. Mỗi mẫu gồm một tin bấm và bốn tin chưa bấm cùng impression. Mô hình dùng tích vô hướng để xếp hạng toàn bộ ứng viên khi đánh giá. Đây là bản PyTorch tham chiếu kiến trúc và các thiết lập chính của Microsoft Recommenders. [NRMS trong Microsoft Recommenders](https://microsoft-recommenders.readthedocs.io/en/latest/_modules/recommenders/models/newsrec/models/nrms.html)

Kết quả MIND-small dùng seed 0, `--epochs 1 --device cuda`, PyTorch 2.10.0+cu128 và `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`.

| Tập | Impressions | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Validation | 30.270 | 0,636466 | 0,282727 | 0,301548 | 0,361934 |
| Test | 73.152 | 0,648586 | 0,310196 | 0,339312 | 0,401773 |

## B7 NRMS-PLM

B7 dùng embedding MiniLM 384 chiều của tiêu đề và tóm tắt từ cache B4. Embedding được giữ cố định trong lúc huấn luyện bộ mã hóa user NRMS. B7 dùng cùng cách lấy mẫu và giới hạn History như B6. [Mã nguồn B7](../src/baselines/b7_nrms_plm.py)

```powershell
python -m scripts.cache_plm_embeddings --output-dir data/cache/minilm
python -m scripts.run_neural_baselines --model B7_nrms_plm --split validation --embedding-cache data/cache/minilm --output-dir outputs/b7-validation
python -m scripts.run_neural_baselines --model B7_nrms_plm --split test --embedding-cache data/cache/minilm --output-dir outputs/b7-test
```

Kết quả MIND-small dùng cùng thiết lập chạy GPU như B6, với seed 0 và một epoch.

| Tập | Impressions | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Validation | 30.270 | 0,615795 | 0,269498 | 0,285907 | 0,345192 |
| Test | 73.152 | 0,625729 | 0,294076 | 0,321489 | 0,384864 |

## B8 Late Fusion

B8 dùng cùng cache MiniLM và tối đa 50 tin trong History như B7. B8 lấy trung bình embedding của các tin này rồi chấm điểm từng ứng viên bằng tích vô hướng. Khi History rỗng hoặc ứng viên thiếu embedding, điểm tương ứng là 0. Phương pháp này không cần huấn luyện. [Mã nguồn B8](../src/baselines/b8_late_fusion.py)

```powershell
python -m scripts.run_neural_baselines --model B8_late_fusion --split validation --embedding-cache data/cache/minilm --output-dir outputs/b8-validation
python -m scripts.run_neural_baselines --model B8_late_fusion --split test --embedding-cache data/cache/minilm --output-dir outputs/b8-test
```

Kết quả MIND-small dùng cùng cache với B7 và seed 0 cho bản ghi kết quả. B8 tính điểm trên CPU.

| Tập | Impressions | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Validation | 30.270 | 0,638904 | 0,294717 | 0,316727 | 0,375774 |
| Test | 73.152 | 0,633727 | 0,306672 | 0,335082 | 0,394115 |
