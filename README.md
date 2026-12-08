# Đồ án Học máy – Phát hiện bình luận độc hại tiếng Việt

Bộ dữ liệu: ViHSD (Luu và cộng sự, 2021), ba nhãn CLEAN / OFFENSIVE / HATE. File dữ liệu gốc không bị chỉnh sửa; mọi bước xử lý đều nằm trong mã nguồn.

## Các file

| File | Nội dung |
|---|---|
| `Do_an_phat_hien_binh_luan_doc_hai.ipynb` | Toàn bộ đồ án trong một notebook: khảo sát dữ liệu → làm sạch → biểu diễn đặc trưng → huấn luyện và so sánh 10 mô hình → xử lý mất cân bằng → đánh giá trên test → phân tích lỗi, thiên lệch → dự đoán câu mới. Mỗi lựa chọn có thí nghiệm đi kèm ngay tại mục đó |
| `xu_ly_van_ban.py` | Các hàm do nhóm tự viết: làm sạch văn bản (11 bước, từ điển teencode và từ tục), làm sạch tập train (bỏ dòng rác, khử trùng lặp, xử lý câu mâu thuẫn nhãn), tạo đặc trưng (TF-IDF + 13 đặc trưng phụ), huấn luyện MLP có dừng sớm |

## Cách chạy

**Kaggle (khuyến nghị)**

1. *Create → New Dataset*, tải lên `xu_ly_van_ban.py` và `dataset.zip` (hoặc 3 file `ViHSD_*.csv`).
2. *Create → New Notebook*, *File → Import Notebook*, chọn `Do_an_phat_hien_binh_luan_doc_hai.ipynb`.
3. *Add Input*, chọn bộ dữ liệu vừa tạo. Không cần GPU.
4. *Save Version → Save & Run All (Commit)*. Chạy xong, tab *Output* của phiên bản đó có `ket_qua_do_an.zip`.

**Google Colab:** tải notebook lên, upload `xu_ly_van_ban.py` và `dataset.zip` vào thư mục làm việc, chọn *Thời gian chạy → Chạy tất cả*. Khi chạy xong, trình duyệt sẽ tải `ket_qua_do_an.zip` về (nếu không, lấy file này ở thanh Tệp bên trái).

Ô đầu tiên của notebook tự tìm dữ liệu và `xu_ly_van_ban.py` trong `/kaggle/input`, thư mục hiện tại và thư mục cha.

## Kết quả của một lần chạy

`ket_qua_do_an.zip` gồm:

- `ket_qua/`: các bảng CSV, tên file bắt đầu bằng số mục của notebook (ví dụ `5_so_sanh_mo_hinh.csv` là bảng ở mục 5).
- `hinh/`: các hình PNG, đặt tên theo cùng quy ước.
- `tom_tat.json`: các số chính, thời gian chạy từng mục và phiên bản thư viện của lần chạy.

File CSV lưu ở dạng UTF-8 có BOM, mở bằng Excel không bị lỗi chữ. Nếu mở 3 file dữ liệu gốc bằng Excel bị lỗi chữ, dùng *Data → From Text/CSV* và chọn mã hoá UTF-8.

## Thư viện

pandas, numpy, scikit-learn, matplotlib (có sẵn trên Kaggle và Colab). SMOTE ở mục 6 cần `imbalanced-learn`; nếu môi trường không có thư viện này, notebook bỏ qua dòng SMOTE và chạy tiếp.
