# BƯỚC 24: SẮP XẾP LẠI README THEO BỐ CỤC BÀI TRƯỚC VÀ CHÈN ẢNH

Chỉ làm bước 24. Chỉ sửa README.md (và thư mục docs/images nếu cần). Không đổi code, không đổi bất kỳ con số nào trong README.
Mục tiêu: README dễ đọc cho thầy, theo bố cục của repo bài trước (bảng thông tin đầu trang, các mục đánh số, bảng Markdown, khối lệnh), nhưng KHÔNG đổi cấu trúc thư mục của dự án.

## Bố cục mới (giữ nội dung hiện có, chỉ sắp xếp lại)
Đầu trang: tiêu đề + một câu mô tả + bảng thông tin (Môn học: Khai thác dữ liệu, Trường Đại học Giao thông vận tải; Bài toán; Dữ liệu; Giao diện: Streamlit; Ràng buộc: không dùng scikit-learn, tự viết bằng numpy và pandas).

1. Mục tiêu dự án: ba bài toán (phân khúc RFM + K-means; luật kết hợp Apriori; dự đoán khách rời bỏ) và điều kiện không dùng thư viện học máy.
2. Dữ liệu sử dụng và xử lý
   2.1 Nguồn dữ liệu (dữ liệu mẫu và Online Retail, UCI + Kaggle, giữ dòng "Trích dẫn: [DÁN TRÍCH DẪN TỪ NÚT Cite TRÊN TRANG UCI]" nguyên văn)
   2.2 Các quyết định làm sạch (dòng thiếu mã khách, dòng trùng, mã dịch vụ, đối trừ đơn hủy LIFO, vì sao dự đoán rời bỏ không đối trừ, ngoại lệ)
   2.3 Chuẩn hóa và đặt tên nhóm (min-max + log1p; ba mức thấp/cao/rất cao; ví dụ bốn cụm A,B,C,D)
3. Cấu trúc thư mục (khối cây thư mục kèm mô tả một dòng; giữ đúng thư mục thật của dự án, có thêm docs/images)
4. Điểm nhấn kỹ thuật: tự viết thuật toán bằng numpy/pandas; test tính tay; chống rò rỉ thông tin trong dự đoán rời bỏ; baseline số đông; kiểm tra chéo phân tầng; chuẩn hóa chỉ tính từ tập train; cache giao diện.
5. Đối chiếu với bài giảng: bảng "Theo bài giảng" / "Mở rộng ngoài bài giảng" và bảng ánh xạ thuật toán (đưa bảng ánh xạ vào thẻ <details> để README gọn).
6. Kết quả trên dữ liệu thật: bảng accuracy dự đoán rời bỏ; bảng silhouette và WSS/BSS (đưa bảng dài vào <details>); chèn bốn ảnh trong docs/images/ (01_lam_sach.png, 02_phan_khuc.png, 03_luat.png, 04_du_doan.png) bằng cú pháp ảnh Markdown đường dẫn tương đối, có chú thích ngắn dưới mỗi ảnh. Nếu file ảnh chưa tồn tại thì vẫn chèn tham chiếu và liệt kê file thiếu trong báo cáo; KHÔNG tạo ảnh giả.
7. Hướng dẫn chạy: A. Cài đặt; B. Chạy web (nêu rõ chạy bằng dữ liệu mẫu hoặc dữ liệu thật, cách chọn cột cho Online Retail: InvoiceNo, CustomerID, InvoiceDate, StockCode, Quantity, UnitPrice, tiền tố hủy C, cột sản phẩm cho luật Description); C. Chạy test và kiểm tra cấm import; D. Tái lập báo cáo bằng scripts/compare_cleaning.py.
8. Hạn chế (giữ nguyên nội dung).
9. Trích dẫn và quy trình làm việc (thư mục prompts/ làm minh chứng quá trình làm việc với công cụ AI).

## Yêu cầu
- Giữ nguyên mọi con số, tên nhóm, tham số thật đã có trong README.
- Không nhắc số bước nội bộ (bước 21, 22B...) và không nhắc tên hàm nội bộ trong phần dành cho người đọc, ngoại trừ bảng ánh xạ thuật toán.
- Đặt ngày chốt, cấu hình C và các số chính trong một chỗ duy nhất, các mục khác chỉ dẫn chiếu.
- Chạy toàn bộ test, kiểm tra cấm import, ast.parse app.py để chắc không có gì hỏng.

## Báo cáo cuối
Liệt kê file đã sửa/tạo, số test, danh sách ảnh còn thiếu trong docs/images nếu có, và các mục đã gộp hoặc di chuyển. Không commit, không push. Xong thì dừng.