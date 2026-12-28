# 📰 Personalized News Feed: THG-Rec

Demo bảng tin cá nhân hóa: mô hình G5 (THG-Rec) gợi ý tin dựa trên lịch sử đọc của từng người, dùng dữ liệu MIND-small.

## ✨ Tính năng

- Xem 18 chủ đề tin tức và những người đọc từng chủ đề
- Chuyển qua lại giữa 17 người đọc ẩn danh để so sánh gợi ý
- Tài khoản trống: đọc vài tin, tải lại trang để xem gợi ý thay đổi
- Xóa lịch sử để demo lại từ đầu

## 🛠 Công nghệ

Python, NumPy, HTML/CSS/JavaScript

## 📂 Thêm dữ liệu

Dữ liệu không có trên repo vì lấy từ MIND. Liên hệ nhóm để nhận thư mục `bundle`, rồi đặt cạnh `run_demo.bat`:

```
├── bundle/
│   ├── G5.npz
│   └── meta.json
├── src/
└── run_demo.bat
```

## 🚀 Chạy demo

Cần Python 3.11 trở lên, không cần GPU.

- **Windows:** bấm đúp `run_demo.bat`
- **Cách khác:**

```bash
pip install "numpy>=2.1,<3"
python -m src.demo.server --bundle bundle
```

Mở http://127.0.0.1:8050

## 📝 Lưu ý

Mô hình không học thêm khi bấm đọc tin, chỉ lịch sử của người đọc thay đổi.