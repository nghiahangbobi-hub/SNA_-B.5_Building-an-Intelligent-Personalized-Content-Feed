# Trạng thái triển khai T01 — 16/12/2026

Đã triển khai riêng graph cập nhật theo giờ theo yêu cầu Huy ưu tiên chất lượng gợi ý. Chưa training MIND, chưa chạy inference MIND mới, chưa sử dụng GPU/Kaggle hoặc thực hiện Main.

| Hạng mục | Kết quả thực tế |
|---|---|
| T01 | G5/MiniLM, R1/R4 thêm source clicks trước đầu giờ; baseline fusion/relations, không thêm tham số |
| T00 | Graph History cố định, cùng chia giờ/examples/RNG/negative sampling với T01 |
| Input | Cùng dataset MIND/MiniLM của bốn Pilot; không cần ZIP bổ sung |
| Kiểm tra mới | 11/11 PASS, 0 fail/skip, 21,575 giây; có cảnh báo sparse CSR từ torch |
| Hồi quy | 67/67 test cũ PASS trong lượt kết hợp; giữ log đầu có các lỗi fixture mới và cảnh báo decode Windows cũ |
| MIND thật | 126.695 source impressions, 30.270 validation impressions; 120 prefix giờ kiểm cutoff PASS |
| Đối chiếu graph độc lập | Khớp R1/R4 ở 09/11 00:00, 09/11 01:00, 10/11 00:00, 13/11 23:00 |
| Thời gian audit thật | 278,26 giây trên CPU; gồm đọc/kiểm input và dựng prefix, không phải runtime training |
| Notebook | Hai notebook compile mọi cell; 61 file Python trong source nhúng compile/hash; mỗi notebook đã thực thi preflight CPU trên input thật và xuất ZIP |
| Bảo toàn | Bốn notebook nghiên cứu cũ khớp checksum handoff cũ; không build lại hoặc thay snapshot trong chúng |
| Chưa kiểm | Ranking gain, GPU backward/runtime/VRAM, toàn bộ cache CSR MIND trên disk và quota Kaggle |

Lượt kiểm tra đầu tìm lỗi test fixture thiếu TransE và lỗi canonical ordering của cạnh đảo. Đã sửa, chạy lại toàn bộ 11 test mới thành công. Log thất bại ban đầu được giữ; không tính chúng là PASS. Verifier notebook local cũng được sửa chỗ resolve đường dẫn receipt sau khi cell đổi cwd; hai receipt cuối là kết quả thực thi lại thành công.

Source mới có ID riêng; không trộn kết quả T01/T00 với bốn Pilot cũ trong freeze/summarizer 12-fit. So sánh chính để đo tác dụng cập nhật graph là T01–T00 với cùng environment/seed/epoch budget, đánh giá validation trước khi quyết định Main. T01 không được gọi là C01 MVP hoặc coi là đã tăng điểm khi chưa có Pilot mới.

Notebook bàn giao:

- `notebooks/temporal_graph/huy-t01-hourly-pilot-seed-0.ipynb`
- `notebooks/temporal_graph/huy-t00-history-control-seed-0.ipynb`

Cách chạy và chi tiết protocol/cache trong `README_VI.md`. Cả hai mặc định preflight; Huy tự chọn T4, Internet off và đổi MODE sang pilot để chạy đúng một fit validation3epoch/seed0 mỗi version. Handoff chưa mở Main.
