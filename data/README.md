# Data / Dữ liệu

The dataset used in the core study is **MIND-small** (Microsoft News Dataset). Obtain the official dataset separately from [MIND](https://msnews.github.io/). Review the provider's terms; this repository does not distribute raw input files or establish permission to redistribute derivative user-level data.

Dataset chính là **MIND-small**. Tải dataset từ nguồn chính thức, giải nén và kiểm tra checksum theo run contract. Không đưa input, cache hay API key lên Git.

## Local layout / Cấu trúc local

The training commands expect:

```text
data/
├── raw/
│   ├── train/    # behaviors.tsv, news.tsv and entity data as required
│   └── dev/
├── cache/       # GloVe, MiniLM and optional Qwen caches
└── splits/      # optional generated temporal partitions
```

The existing E0/Colab guide also accepts `data/MINDsmall_train/` and `data/MINDsmall_dev/`. Keep layouts consistent with each documented command or pass explicit paths. Do not move existing datasets merely for cosmetic consistency.

## Protocol / Phân vùng thời gian

- Fit: public train data, 09–13 November 2019.
- Validation: 14 November 2019.
- Final internal test: public dev data, 15 November 2019, after refit through 14 November.

Use the actual run contract and cutoff policy; do not select epochs/model variants using test outcomes. Preserve the original candidate sets, label availability and feature access assumptions. See [reproduction guide](../docs/reproduction_guide.md).

Use frozen text embeddings only with the correct encoder revision, cache manifest and article coverage. Local data and generated inputs are ignored by Git; this README is tracked.
