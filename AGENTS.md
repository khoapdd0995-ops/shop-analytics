# Dự án: Web phân tích khách hàng cho shop nhỏ (môn Khai thác dữ liệu)

## Mục tiêu
Web Streamlit cho người dùng upload file đơn hàng (CSV/Excel), rồi:
1. Phân khúc khách hàng (RFM + K-Means)
2. Luật kết hợp (Apriori) để gợi ý combo sản phẩm
3. Dự đoán khách rời bỏ (Decision Tree, Random Forest, KNN) và so sánh

## Công nghệ
Python, pandas, scikit-learn, mlxtend, plotly, streamlit, pytest.

## Quy tắc
- Chỉ tạo và sửa file bên trong thư mục project này.
- Không tạo file hoặc thư mục ở ngoài (ví dụ ổ C, thư mục home).
- Làm đúng một việc mỗi lần, không tự ý làm thêm.
- Tách code: src/data.py, src/rfm.py, src/rules.py, src/churn.py; giao diện ở app.py.
- Không hard-code tên cột, người dùng tự chọn cột trong giao diện.
- Hàm có docstring tiếng Việt ngắn, giải thích vì sao làm vậy.
- Mỗi module có test trong tests/ và phải chạy pass.
- Không cài thêm thư viện ngoài danh sách nếu chưa hỏi.
- Sau mỗi việc, tóm tắt bằng tiếng Việt: đã đổi file nào, chạy lệnh nào để kiểm tra.
- Người dùng là sinh viên cần hiểu để thuyết trình, nên giải thích đơn giản.