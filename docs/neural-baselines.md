# B5 LightGCN trên MIND-small

Từ thư mục gốc, cài thư viện bằng `python -m pip install -r requirements.txt`. Đặt `behaviors.tsv` và `news.tsv` của MIND-small vào `data/raw/train/` và `data/raw/dev/`.

```powershell
python -m scripts.run_neural_baselines --model B5_lightgcn --split validation --output-dir outputs/b5-validation
python -m scripts.run_neural_baselines --model B5_lightgcn --split test --output-dir outputs/b5-test
```

Validation huấn luyện trên các impression ngày 09–13/11/2019. Test huấn luyện lại trên dữ liệu 09–14/11/2019. Có thể đặt `--seed`, `--epochs`, `--batch-size` và `--learning-rate`. Mặc định dùng CPU. Dùng `--device cuda` với bản PyTorch hỗ trợ GPU.

B5 xây đồ thị hai phía từ các cạnh user–tin có nhãn click trước cutoff. BPR học embedding ID, với lan truyền tuyến tính chuẩn hóa theo bậc và trung bình qua các tầng. Cặp có embedding được chấm bằng sigmoid của tích vô hướng. Tin mới hoặc user chưa có embedding dùng điểm B2 tích lũy.

Mỗi lần chạy lưu `candidate_scores.csv`, `model_provenance.json`, `metrics/overall.csv`, `metrics/groups.csv`, `metrics/manifest.json` và kết quả theo impression. Bộ đánh giá dùng chung với B1–B4.

## Kết quả MIND-small

Chạy trên CPU với seed 0, 5 epoch và các tham số mặc định.

| Tập | Impressions | AUC | MRR | nDCG@5 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Validation | 30.270 | 0,515210 | 0,213841 | 0,215697 | 0,276205 |
| Test | 73.152 | 0,532524 | 0,238068 | 0,246220 | 0,309763 |

[LightGCN](https://arxiv.org/abs/2002.02126)
