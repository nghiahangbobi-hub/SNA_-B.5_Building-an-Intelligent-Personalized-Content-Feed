# Kết quả đối chứng tắt message passing

Nguồn: `results.zip`, chạy trên Kaggle (2 × Tesla T4, PyTorch 2.11.0+cu130), 9 lượt. Ngày đọc: 28/12/2026.

## Kết luận

1. **Chưa có bằng chứng rằng lan truyền trên mạng làm G5 tốt hơn.** G5 thấp hơn ATTR 0,001759 nDCG@10 và dấu đổi theo seed. Theo quy tắc đã chốt trước khi chạy, kết quả là "không rõ".
2. **Nhánh có thêm thuộc tính của chính nút tốt hơn nhánh tắt hết cạnh.** ATTR hơn SELF 0,011098 ở cả ba seed.
3. Vì vậy, chưa nên viết rằng mức tăng của G5 đến từ cấu trúc mạng nhiều bước. Cũng không được viết rằng G5 và ATTR tương đương.

## Điểm trung bình ba seed

| Nhánh | nDCG@10 | AUC | MRR | nDCG@5 |
|---|---:|---:|---:|---:|
| G5, đầy đủ | 0,423453 | 0,670069 | 0,328176 | 0,360872 |
| ATTR, chỉ thông tin của chính nút | 0,425211 | 0,671319 | 0,329787 | 0,363147 |
| SELF, tắt mọi thông điệp theo cạnh | 0,414113 | 0,662869 | 0,320061 | 0,351845 |

| nDCG@10 | Seed 0 | Seed 1 | Seed 2 |
|---|---:|---:|---:|
| G5 | 0,425614 | 0,427128 | 0,417616 |
| ATTR | 0,423973 | 0,428884 | 0,422777 |
| SELF | 0,414227 | 0,413802 | 0,414310 |

## Chênh lệch nDCG@10

| So sánh | Δ | Seed 0 / 1 / 2 | CI 95% theo người đọc | CI 95% theo seed (t, n = 3) |
|---|---:|---|---|---|
| **G5 − ATTR (chính)** | −0,001759 | +0,001641 / −0,001756 / −0,005161 | [−0,002550; −0,000967] | [−0,010207; +0,006690] |
| ATTR − SELF | +0,011098 | +0,009745 / +0,015081 / +0,008467 | [+0,009911; +0,012285] | [+0,002382; +0,019814] |
| G5 − SELF | +0,009339 | +0,011386 / +0,013326 / +0,003306 | [+0,008069; +0,010610] | [−0,003863; +0,022541] |

Hai loại CI trả lời hai câu hỏi khác nhau. CI theo người đọc giữ cố định ba bộ trọng số này, nên hẹp và không phản ánh việc huấn luyện lại. CI theo seed tính biến động đó nhưng chỉ có ba điểm, nên rất rộng. CI theo seed được tính thêm sau khi có số liệu, không thuộc quy tắc đã chốt. p đổi dấu theo seed lần lượt là 0,5, 0,25 và 0,25.

## Theo nhóm (G5 − ATTR, thăm dò)

| Nhóm | Số lượt | Δ | Seed 0 / 1 / 2 |
|---|---:|---:|---|
| History rỗng | 2.214 | +0,014133 | +0,026914 / +0,006353 / +0,009130 |
| History ngắn | 17.974 | −0,000802 | +0,001808 / −0,000806 / −0,003407 |
| History vừa | 35.034 | −0,002848 | −0,000119 / −0,002440 / −0,005985 |
| History dài | 17.930 | −0,002551 | +0,001792 / −0,002370 / −0,007075 |

Người có History rỗng là nhóm duy nhất trong bảng mà G5 hơn ở cả ba seed. Nhóm này chiếm 3% số lượt, và nhiều nhóm đã được xem cùng lúc. Đây là giả thuyết để kiểm tra tiếp, chưa phải kết luận.

## Điều cần thận trọng

- **ATTR − SELF không chỉ đo thông tin.** SELF có train loss thấp nhất (khoảng 1,18 so với 1,22–1,23) nhưng điểm test thấp nhất. Đây là dấu hiệu có thể overfit. Chín epoch có thể không hợp với SELF, và ATTR cũng có nhiều tham số hơn. Chưa tách được chủ đề, thực thể và click cá nhân.
- **ATTR vẫn dùng cạnh** để đưa thuộc tính về đúng chủ. Kết quả nói về lan truyền giữa các nút, không nói rằng dữ liệu quan hệ vô ích.
- **SHUFFLE chưa chạy.** Không có kết luận nào về cạnh thật so với cạnh giả.
- Huấn luyện lại G5 cùng seed lệch so với đợt Main +0,001912 / −0,000751 / −0,002607. Δ chính −0,001759 nằm trong cỡ dao động này.
- Một ngày test 15/11 đã được xem nhiều lần. Đây là phân tích thăm dò.
- Kết luận chỉ áp dụng cho cách lan truyền của THG-Rec (trung bình láng giềng, hai lớp), không cho mọi GNN.
- Không gộp các số này với G5 0,423073 của bảng E2–E3 hoặc 0,423934 của đợt Main.

## Đã kiểm tra

- Cả 9 lượt dùng 9 epoch, cùng mã nguồn, dữ liệu và cache MiniLM như đợt Main. SHA-256 của mọi tệp trong 9 ZIP đều khớp.
- Mỗi lượt có đủ 73.152 lượt hiển thị và 2.740.998 vị trí ứng viên, cùng ứng viên và nhãn.
- nDCG@10 được tính lại từ điểm và nhãn gốc bằng mã độc lập và khớp. CI theo người đọc được kiểm tra bằng bootstrap 1.000 lần, cho khoảng gần như trùng.
- AUC, MRR và nDCG@5 lấy từ bảng của notebook, chưa được tính lại độc lập.
- Nhánh ATTR chỉ dùng bốn loại cạnh thuộc tính, SELF không dùng cạnh nào, đúng thiết kế.
