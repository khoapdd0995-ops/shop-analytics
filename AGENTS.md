# Dự án: Web phân tích khách hàng cho shop nhỏ (môn Khai thác dữ liệu)

## Mục tiêu
Web Streamlit cho người dùng upload file đơn hàng (CSV/Excel), rồi:
1. Phân khúc khách hàng (RFM + K-Means)
2. Luật kết hợp (Apriori) để gợi ý combo sản phẩm
3. Dự đoán khách rời bỏ (Decision Tree, Random Forest, KNN) và so sánh

## Công nghệ
Ngôn ngữ: Python. Thư viện được phép: pandas, numpy, plotly, streamlit, openpyxl, pytest.

## Quy tắc
- Chỉ tạo và sửa file bên trong thư mục project này.
- Không tạo file hoặc thư mục ở ngoài (ví dụ ổ C, thư mục home).
- Làm đúng một việc mỗi lần, không tự ý làm thêm.
- Tách code: src/data.py, src/ml.py, src/rfm.py, src/rules.py, src/churn.py, src/stats.py (thống kê mô tả); giao diện ở app.py.
- src/ml.py chứa các hàm dùng chung: chuẩn hóa dữ liệu, chia train/test và tính các độ đo đánh giá mô hình.
- Không hard-code tên cột, người dùng tự chọn cột trong giao diện.
- Hàm có docstring tiếng Việt ngắn, giải thích vì sao làm vậy.
- Mỗi module có test trong tests/ và phải chạy pass.
- Không cài thêm thư viện ngoài danh sách nếu chưa hỏi.
- Cấm import scikit-learn (tên import là sklearn), mlxtend, scipy.cluster và mọi thư viện học máy có sẵn. Tự cài đặt K-Means, silhouette, Apriori, Decision Tree, Random Forest, KNN, chuẩn hóa dữ liệu, chia train/test và các độ đo bằng numpy và pandas.
- Mỗi thuật toán được làm ở một bước riêng, có test bằng ví dụ nhỏ tính tay được; không dùng thư viện học máy có sẵn làm đáp án đối chiếu.
- Chỉ tính tham số chuẩn hóa trên tập train rồi áp dụng cho tập test để tránh rò rỉ dữ liệu. Các mô hình so sánh phải dùng cùng tập train/test; cố định seed để tái lập kết quả.
- Hiệu năng: Apriori phải lọc sản phẩm hiếm theo ngưỡng support trước khi sinh tập ứng viên, có giới hạn độ dài tập sản phẩm. Random Forest phải giới hạn số cây và độ sâu, không huấn luyện không giới hạn.
- Luôn chạy Python bằng `.venv\Scripts\python.exe`, không dùng Python hệ thống.
- Sau mỗi việc, tóm tắt bằng tiếng Việt: đã đổi file nào, chạy lệnh nào để kiểm tra.
- Người dùng là sinh viên cần hiểu để thuyết trình, nên giải thích đơn giản.

## Kế hoạch mới thay thế kế hoạch 13 bước trước
Chỉ làm từng bước khi người dùng cho phép. Bước chuẩn bị môi trường trước đây đã chạy với scikit-learn và mlxtend; việc điều chỉnh requirements.txt và môi trường theo danh sách mới thuộc bước 1 dưới đây, chưa thực hiện trong lần cập nhật kế hoạch này.

Các lệnh Python trong bảng đều phải chạy bằng `.venv\Scripts\python.exe`. Lệnh kiểm thử một module: `.venv\Scripts\python.exe -m pytest tests/test_<module>.py -q`; chạy web: `.venv\Scripts\python.exe -m streamlit run app.py`.

| Bước | Công việc | File dự kiến tạo hoặc sửa | Cách kiểm tra |
| --- | --- | --- | --- |
| 1 | Điều chỉnh danh sách thư viện và môi trường theo công nghệ mới | requirements.txt | Cài từ requirements.txt, kiểm tra import 6 thư viện được phép bằng Python trong .venv. |
| 2 | Tạo dữ liệu đơn hàng giả để kiểm tra bằng tay | data/sample_orders.csv | Đối chiếu vài đơn, khách mua lặp lại và giỏ hàng có sản phẩm mua chung. |
| 3 | Đọc CSV/Excel, kiểm tra cột người dùng chọn và làm sạch dữ liệu | src/__init__.py, src/data.py, tests/test_data.py | Test dữ liệu nhỏ: thiếu cột, ngày sai, số sai, giá trị thiếu và đơn hủy; đối chiếu số dòng còn lại. |
| 4 | Giao diện upload, chọn cột và xem dữ liệu | app.py | Chạy web, upload CSV/Excel và kiểm tra thông báo lỗi khi chọn cột sai. |
| 5 | Tự cài chuẩn hóa bằng numpy/pandas | src/ml.py, tests/test_ml.py | Test giá trị trung bình, độ lệch chuẩn, cột hằng và áp dụng tham số train cho test trên ví dụ tính tay. |
| 6 | Tự cài chia train/test | src/ml.py, tests/test_ml.py | Test số dòng, không trùng mẫu, seed tái lập; xử lý dữ liệu hoặc số mẫu mỗi lớp quá ít. |
| 7 | Tự cài ma trận nhầm lẫn, accuracy, precision, recall, F1 | src/ml.py, tests/test_ml.py | Dùng nhãn thật và dự đoán ngắn để tính tay TP, FP, TN, FN và các độ đo; test mẫu số bằng 0. |
| 8 | Tính Recency, Frequency, Monetary | src/rfm.py, tests/test_rfm.py | Test vài khách với ngày chốt cố định, đếm đơn duy nhất và cộng tiền bằng tay. |
| 9 | Tự cài K-Means | src/rfm.py, tests/test_rfm.py | Test các điểm một chiều, tâm khởi tạo biết trước để đối chiếu gán cụm và tâm; test cụm rỗng, seed và giới hạn vòng lặp. |
| 10 | Tự cài silhouette | src/rfm.py, tests/test_rfm.py | Tính tay khoảng cách trung bình trong/ngoài cụm trên vài điểm; test cụm một điểm và số cụm không hợp lệ. |
| 11 | Giao diện RFM, K-Means và silhouette | app.py | Chạy web, chọn số cụm, xem biểu đồ, bảng đặc điểm nhóm và điểm silhouette. |
| 12 | Tự cài Apriori, sinh luật và tính support, confidence, lift | src/rules.py, tests/test_rules.py | Dùng vài giỏ hàng để tính tay tập phổ biến và luật; test lọc sản phẩm hiếm, giới hạn độ dài và không có luật. |
| 13 | Giao diện luật kết hợp | app.py | Chạy web, đổi ngưỡng support/confidence và kiểm tra gợi ý combo, trường hợp không có luật. |
| 14 | Tạo đặc trưng và nhãn khách rời bỏ theo thời gian | src/churn.py, tests/test_churn.py | Test vài lịch sử mua: đặc trưng chỉ dùng dữ liệu trước ngày chốt, nhãn dựa trên khoảng thời gian sau ngày chốt được quan sát đầy đủ. |
| 15 | Tự cài Decision Tree phân loại nhị phân bằng Gini | src/churn.py, tests/test_churn.py | Tính tay Gini, điểm chia và dự đoán của cây nhỏ; test độ sâu tối đa và nút chỉ có một lớp. |
| 16 | Tự cài Random Forest dùng Decision Tree tự viết | src/churn.py, tests/test_churn.py | Test bootstrap, chọn ngẫu nhiên tập đặc trưng với seed cố định, bỏ phiếu bằng ví dụ nhỏ; kiểm tra giới hạn số cây và độ sâu. |
| 17 | Tự cài KNN | src/churn.py, tests/test_churn.py | Tính tay khoảng cách, k láng giềng và bỏ phiếu; test hòa phiếu và k không hợp lệ; dùng chuẩn hóa từ train. |
| 17B | Bổ sung chuẩn hóa min-max và bộ chọn minmax/zscore/none; cho KNN và RFM dùng phương pháp chuẩn hóa được chọn, KNN chỉ học tham số từ train. | src/ml.py, src/churn.py, src/rfm.py, app.py, tests/test_ml.py, tests/test_churn.py, tests/test_rfm.py | Test min-max tính tay, cột hằng, áp tham số train lên test không cắt giá trị; kiểm tra KNN tương đương chuẩn hóa thủ công, đổi phương pháp RFM và ast.parse app.py. |
| 18 | So sánh ba mô hình trên cùng train/test | src/churn.py, tests/test_churn.py | Dùng dữ liệu nhỏ, đối chiếu dự đoán và độ đo tự tính; kiểm tra không rò rỉ dữ liệu. |
| 18 | Bổ sung triển khai thực tế: tự chia k-fold phân tầng, baseline số đông và kiểm tra chéo so sánh cây, rừng, KNN trên cùng fold; tổng hợp độ đo và ma trận nhầm lẫn cộng dồn. | src/ml.py, src/churn.py, tests/test_ml.py, tests/test_churn.py | Test mỗi mẫu làm test đúng một lần, seed tái lập, baseline theo train; đối chiếu độ đo theo fold và cộng dồn, kiểm tra chuẩn hóa chỉ fit trên train của từng fold. |
| 18B | Bổ sung chất lượng dữ liệu, thống kê mô tả, ngoại lệ IQR, bảng tần số/mode; tùy chọn bỏ dòng trùng, số đơn hỗ trợ luật và giao diện Tổng quan dữ liệu. | src/stats.py, src/data.py, src/rules.py, app.py, tests/test_stats.py, tests/test_data.py, tests/test_rules.py | Đối chiếu trung bình, trung vị, phân vị, độ lệch chuẩn mẫu và IQR bằng ví dụ tính tay; test thiếu/trùng, số đơn hỗ trợ luật; chạy dữ liệu mẫu, toàn bộ pytest và ast.parse app.py. |
| 19 | Giao diện dự đoán và so sánh mô hình | app.py | Chạy web, xem độ đo và ma trận nhầm lẫn; kiểm tra cảnh báo khi thiếu dữ liệu và giới hạn Random Forest. |
| 19 | Bổ sung triển khai thực tế: kết luận so với baseline theo số fold thắng, kiểm tra ổn định theo seed; form dự đoán, cache kết quả, CSV và ma trận nhầm lẫn cộng dồn. | src/churn.py, tests/test_churn.py, app.py, scripts/check_buoc19.py | Test compare_with_baseline và ranking_stability bằng ví dụ tính tay; chạy scripts/check_buoc19.py đối chiếu các ngày chốt và seed trên dữ liệu mẫu, toàn bộ pytest và ast.parse app.py. |
| 20 | Viết hướng dẫn và kiểm tra toàn dự án | README.md; .gitignore nếu cần | Chạy toàn bộ pytest và thử ứng dụng theo README; kiểm tra mã nguồn không import thư viện bị cấm. |
| 21 | Chạy thử toàn bộ web với Online Retail thật | tests/test_data.py và các file src/data.py, src/rfm.py, src/rules.py, src/churn.py, src/ml.py, app.py nếu phát hiện lỗi | Chọn các cột InvoiceNo, StockCode, Quantity, InvoiceDate, UnitPrice, CustomerID; kiểm tra xử lý đơn hủy có InvoiceNo bắt đầu bằng C, dữ liệu thiếu và số lượng/đơn giá không hợp lệ; chạy toàn bộ luồng web và pytest, theo dõi hiệu năng Apriori/Random Forest. |
| 21A | Kiểm chứng Online Retail thật và đo thời gian các luồng phân tích; bỏ qua dữ liệu thật trong Git, chuyển script kiểm tra vào scripts; chuẩn hóa mã số thực nguyên, giữ mã chữ. | .gitignore, scripts/check_buoc19.py, scripts/benchmark_real.py, src/data.py, tests/test_data.py | Kiểm tra git check-ignore; test mã khách dạng số thực và mã chữ; chạy script kiểm tra mẫu, benchmark theo mẫu khách rồi toàn bộ khi thời gian cho phép; chạy toàn bộ pytest. |
| 21B | Đếm đơn hủy trước số lượng không dương, loại mã dịch vụ theo danh sách; đối trừ hủy LIFO; thêm log1p, kích thước cụm nhỏ nhất và mô tả cụm theo trung vị. | src/data.py, src/rfm.py, app.py, tests/test_data.py, tests/test_rfm.py, scripts/compare_cleaning.py | Test mua 10 rồi 5, hủy 7 còn 8; test mã dịch vụ, log1p và cụm nhỏ; chạy toàn bộ pytest, ast.parse app.py và script so sánh A/B, bốn tổ hợp chuẩn hóa, đối chiếu khách thật. |
| 21C | Chặn rò rỉ thông tin hủy tương lai: dự đoán dùng bản làm sạch riêng có cache với net_cancellations=False; thêm cấu hình C và so sánh A/B/C. | app.py, scripts/compare_cleaning.py | Chạy toàn bộ pytest, ast.parse app.py và scripts/compare_cleaning.py; đối chiếu lượt ghép xuyên ngày chốt ở B, kết quả CV ở C và bảo đảm không dùng bản đã đối trừ thay thế khi lỗi. |
| 22 | Dọn giao diện và viết README: mặc định min-max + log1p, k=4; giữ hai mã sản phẩm thật; gợi ý tên theo đặc điểm RFM; định dạng ngày, tiền, số đếm, biểu đồ và bản sao hiển thị không attrs. | app.py, tests/test_app.py, README.md | Kiểm tra phiên bản Streamlit và width; test bản sao giữ nguyên attrs/dữ liệu gốc, định dạng, tên nhóm, biểu đồ; chạy toàn bộ pytest, kiểm tra import bị cấm và ast.parse app.py. |
| 22B | Chia mức RFM theo trung vị thành thấp/cao/rất cao; gợi ý tên theo thứ tự ưu tiên, phân biệt tên trùng theo mức chi tiêu, vẫn cho sửa tay; cập nhật README. | src/rfm.py, app.py, tests/test_rfm.py, tests/test_app.py, README.md | Test ranh giới ba mức, trung vị bằng 0, từng nhánh đặt tên, tên trùng và sửa tay; đối chiếu bốn cụm A/B/C/D bằng trung vị thật; chạy toàn bộ pytest, kiểm tra import bị cấm và ast.parse app.py. |
| 23 | Tính WSS/BSS/TSS, thêm WSS, BSS và BSS/TSS vào so sánh cụm; tùy chọn entropy cho cây/rừng trong form và cache, giữ Gini mặc định; đối chiếu bài giảng và tham số thật trong README. | src/rfm.py, src/churn.py, app.py, tests/test_rfm.py, tests/test_churn.py, tests/test_app.py, README.md | Test WSS+BSS=TSS và một cụm, Gini/entropy và information gain tính tay; kiểm tra cache theo tiêu chí; chạy toàn bộ pytest, import bị cấm, ast.parse và script so sánh để xác nhận Gini cũ, chạy entropy tham khảo trên C. |
| 24 | Sắp lại README thành bảng thông tin và chín mục, gộp nội dung liên quan, đưa bảng dài vào details; chèn tham chiếu bốn ảnh giao diện trong docs/images, giữ số liệu và code. | README.md, docs/images/ | Đối chiếu số liệu, bảng accuracy/silhouette, tham số và nội dung hạn chế trước/sau; kiểm tra tham chiếu ảnh, báo ảnh thiếu nếu có; chạy toàn bộ pytest, kiểm tra import bị cấm và ast.parse app.py. |

Các tên cột Online Retail là ví dụ cho bộ dữ liệu kiểm thử, không hard-code trong ứng dụng. Không lưu dữ liệu thật vào Git. Khi phát hiện lỗi ở bước 21, sửa từng lỗi và chạy lại test liên quan trước khi kiểm tra toàn bộ.
