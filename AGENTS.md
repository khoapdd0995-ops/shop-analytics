# Dự án: Web phân tích khách hàng cho shop nhỏ (môn Khai thác dữ liệu)

## Mục tiêu
Web Streamlit cho người dùng upload file đơn hàng (CSV/Excel), rồi:
1. Phân khúc khách hàng (RFM + K-Means)
2. Luật kết hợp (Apriori) để gợi ý combo sản phẩm
3. Dự đoán khách rời bỏ (Decision Tree, Random Forest, KNN) và so sánh

## Công nghệ
Python, pandas, scikit-learn, mlxtend, plotly, streamlit, pytest, openpyxl, numpy.

## Quy tắc
- Chỉ tạo và sửa file bên trong thư mục project này.
- Không tạo file hoặc thư mục ở ngoài (ví dụ ổ C, thư mục home).
- Làm đúng một việc mỗi lần, không tự ý làm thêm.
- Tách code: src/data.py, src/rfm.py, src/rules.py, src/churn.py; giao diện ở app.py.
- Không hard-code tên cột, người dùng tự chọn cột trong giao diện.
- Hàm có docstring tiếng Việt ngắn, giải thích vì sao làm vậy.
- Mỗi module có test trong tests/ và phải chạy pass.
- Không cài thêm thư viện ngoài danh sách nếu chưa hỏi.
- Luôn chạy Python bằng `.venv\Scripts\python.exe`, không dùng Python hệ thống.
- Sau mỗi việc, tóm tắt bằng tiếng Việt: đã đổi file nào, chạy lệnh nào để kiểm tra.
- Người dùng là sinh viên cần hiểu để thuyết trình, nên giải thích đơn giản.

## Bổ sung vào kế hoạch đã thống nhất
13. Chạy thử toàn bộ web với bộ dữ liệu Online Retail thật: chọn và xử lý các cột như `InvoiceNo`, `StockCode`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`; nhận diện và xử lý đơn hủy có `InvoiceNo` bắt đầu bằng chữ `C`. Kiểm tra toàn bộ luồng upload, chọn cột, phân khúc khách hàng, luật kết hợp và dự đoán khách rời bỏ. Các tên cột này là ví dụ cho dữ liệu kiểm thử, không hard-code trong ứng dụng.
