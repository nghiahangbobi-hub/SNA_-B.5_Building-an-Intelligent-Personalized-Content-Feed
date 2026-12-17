# Trạng thái bàn giao — 15/12/2026

Code nằm trực tiếp trong repo, nhánh làm việc `feat/thg-rec`.

| Hạng mục | Bằng chứng hiện có |
|---|---|
| G5/C01 integration | Code model/context/checkpoint/provenance và config đưa vào repo |
| C02 | Node/relation attention, mask quan hệ thiếu, K_v rescaling, CLI/config và provenance |
| L01 | Bộ tạo cache Qwen frozen384 theo revision cố định, kiểm coverage/hash, CLI/config |
| Notebook | 4 notebook có source nhúng; 71 file nguồn/config/thư viện + manifest; kiểm hash đối chiếu với repo và compile mọi cell/code trong snapshot |
| Hồi quy | 50 test model/graph có sẵn: PASS, torch CPU |
| Mở rộng | 17 test: PASS; khởi tạo/common params, gradient, isolation, context không đọc label đánh giá, cache sai/thiếu/tamper/fixture, train C01/C02/L01 synthetic và reload checkpoint, khóa main, summary 12 fit, Holm, chống ZIP traversal |
| Input thật | Kiểm trực tiếp bộ `Kaggle_Shared_Inputs.zip`; receipt riêng tại `research_3day_preflight.json` |
| GPU | Máy local dùng torch 2.15.0+cpu; không có CUDA. Chưa tạo cache Qwen thật hoặc chạy pilot/main GPU mới |
| Kết quả nghiên cứu | Chưa có kết quả C02/L01 mới; test synthetic không được dùng như kết quả MIND |
| Remote GitHub | Kết nối github.com:443 thất bại; GitHub CLI chưa đăng nhập. Chưa push trong phiên này |

Các bài test hồi quy chạy 50/50 trong 102,76 giây; bộ mở rộng cuối chạy 17/17 trong 18,73 giây. Có cảnh báo thông thường về Sparse CSR beta từ torch, không có test thất bại trong các lượt cuối.

Preflight từng từ chối thư mục MiniLM local khác checksum của reference. Đã đối chiếu được cache đúng ở bộ input bàn giao; không thay reference để chấp nhận cache sai. Receipt preflight kiểm file và coverage, chưa kiểm được môi trường CUDA/Kaggle hay runtime GPU.

Để nhóm bắt đầu ngay, dùng bốn notebook hiện có; không cần chờ GitHub vì mỗi notebook chứa source. Dataset cần được chủ tài khoản chia sẻ hoặc tự upload từ bộ input đã bàn giao. Chưa gửi tin nhắn hoặc task tới thành viên.

Để đẩy thay đổi lên remote từ terminal Windows đã có quyền ghi Git và đăng nhập GitHub, đứng tại repo và chạy:

```powershell
powershell -File scripts/publish_research.ps1
```

Script chỉ stage danh sách file bàn giao, từ chối nếu có file khác đang stage, commit và push nhánh `feat/thg-rec` thông thường. Không force push. Sau khi push thành công, thành viên có thể `git pull origin feat/thg-rec` và đọc `docs/research_3day.md`.

Mục tiêu 72 giờ cần nhóm tự bắt đầu notebook và giữ đủ quota. Hiện không có tiến trình GPU hay lịch tự chạy nền được tạo trong phiên này.


> Archive note (17 Dec 2026): the paths and branch in this report describe the original handoff. The current main-branch guide is [Research extensions](../experiments/research_extensions.md).
