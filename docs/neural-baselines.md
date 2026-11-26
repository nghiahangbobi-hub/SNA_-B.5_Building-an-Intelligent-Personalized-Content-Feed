# B5 LightGCN trên MIND-small

Từ thư mục gốc, cài thư viện bằng `python -m pip install -r requirements.txt`. Đặt `behaviors.tsv` và `news.tsv` của MIND-small vào `data/raw/train/` và `data/raw/dev/`.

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
