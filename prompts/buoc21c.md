Làm bước 21C: loại rò rỉ thông tin hủy đơn khỏi phần dự đoán rời bỏ. Chỉ sửa app.py và scripts/compare_cleaning.py; không đổi thuật toán trong src. Đọc app.py và scripts/compare_cleaning.py trước khi sửa. Tự viết bằng numpy và pandas, không import thư viện học máy hay scipy. Chữ hiển thị bằng tiếng Việt.

Vấn đề: đối trừ đơn hủy toàn kỳ dùng các đơn hủy xảy ra sau ngày chốt để trừ các đơn mua trước ngày chốt (21B ghi nhận 736 lượt ghép như vậy ở ngày chốt mặc định). Đặc trưng khi đó biết thông tin của tương lai. Dự đoán rời bỏ chỉ được dùng thông tin có tại ngày chốt.

Phần 1, app.py:
(1) Mục 'Dự đoán khách rời bỏ' không dùng dữ liệu đã đối trừ đơn hủy. Nó dùng một bản làm sạch riêng từ dữ liệu gốc với cùng lựa chọn của người dùng (các cột, tiền tố hủy, ô bỏ trùng, danh sách mã dịch vụ bị loại) nhưng net_cancellations=False. Bản này chỉ tính khi cần và được cache, không làm chậm các mục khác. Các mục khác (tổng quan, phân khúc, luật) vẫn dùng bản theo ô tick đối trừ như hiện nay.
(2) Ghi chú tiếng Việt trong mục này: 'Dự đoán rời bỏ dùng dữ liệu chưa đối trừ đơn hủy, vì đối trừ dùng thông tin hủy đơn xảy ra sau ngày chốt. Dòng hủy chỉ bị bỏ, đơn mua vẫn tính.'
(3) Nếu bản làm sạch riêng không tạo được thì báo lỗi tiếng Việt, tuyệt đối không dùng bản đã đối trừ thay thế.

Phần 2, scripts/compare_cleaning.py (sửa, không viết lại): thêm cấu hình C (loại mã dịch vụ, net_cancellations=False) và dùng C cho phần kiểm tra chéo. In bảng so sánh mô hình của A, B và C cạnh nhau (accuracy trung bình, độ lệch chuẩn, số fold hơn baseline). In số đơn hủy xảy ra sau ngày chốt mà ghép được với đơn mua trước ngày chốt ở cấu hình B (để đối chiếu con số 736). Ghi kết quả vào data/compare_cleaning_report.txt (ghi đè).

Phần 3: chạy .venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider, kiểm tra cú pháp app.py bằng ast.parse, chạy script. Báo gọn các thay đổi và kết quả rồi dừng, không làm bước 20.