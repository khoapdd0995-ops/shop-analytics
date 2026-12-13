# BƯỚC 22: DỌN DẸP GIAO DIỆN VÀ VIẾT README

Chỉ làm bước 22. Không đổi thuật toán, không đổi kết quả số. Mọi số liệu cũ phải giữ nguyên (476 test phải vẫn qua).

## A. Đổi mặc định
1. Phần phân khúc khách hàng: mặc định chuẩn hóa min-max + biến đổi log1p, k = 4. Vẫn cho chọn các tổ hợp khác.
2. Danh sách mã dịch vụ trong ô chọn nhiều: mặc định bỏ chọn DCGSSBOY và DCGSSGIRL (đây là sản phẩm thật của Online Retail). Đặt thành một hằng số có tên rõ ràng ở đầu app.py kèm chú thích tiếng Việt. Người dùng vẫn chọn lại được.
3. Tên nhóm (khách vàng, thân thiết...) phải gắn với đặc điểm của cụm (so R, F, M của cụm với median toàn bộ khách), không gắn với số thứ tự cụm. Nếu hiện đã làm vậy thì giữ nguyên và nói rõ trong báo cáo.

## B. Sửa cảnh báo và hiển thị
4. Thay use_container_width bằng tham số mới của Streamlit (width="stretch" hoặc "content") nếu phiên bản đang cài hỗ trợ. Kiểm tra phiên bản bằng .venv\Scripts\python.exe -m streamlit --version trước. Nếu phiên bản không hỗ trợ thì giữ nguyên và báo lại.
5. Sửa cảnh báo "Could not serialize pd.DataFrame.attrs: Timestamp not JSON serializable": trước khi đưa DataFrame vào st.dataframe thì dùng bản sao đã xóa attrs (df.copy(), rồi df.attrs = {}). Không được xóa attrs trên bảng gốc vì net_cancellations đang cần.
6. Biểu đồ accuracy theo fold: mỗi mô hình có kiểu đường và ký hiệu điểm khác nhau (ví dụ nét liền, nét đứt, nét chấm), để đường Cây không bị che dưới đường Rừng.
7. Ngày hiển thị không kèm 00:00:00 trong mọi bảng (chỉ giờ phút khi cột thật sự có giờ).
8. Biểu đồ scatter của luật kết hợp: trục confidence cố định trong [0, 1.05].
9. Số nguyên (số dòng, số khách, số đơn) hiển thị có dấu phân tách hàng nghìn. Cột Monetary luôn có 2 chữ số thập phân và dấu phân tách hàng nghìn.
10. Trong bảng so sánh mô hình dự đoán rời bỏ, dòng Baseline: Precision, Recall, F1 hiển thị "—" hoặc ghi chú ngay dưới bảng: "Baseline luôn đoán 'ở lại' nên không có dự đoán 'rời bỏ' nào; Precision, Recall, F1 của lớp rời bỏ lấy bằng 0 theo quy ước." Không đổi cách tính trong src.

## C. Test
11. Thêm test cho mọi hàm mới tách ra (ví dụ hàm tạo bản sao hiển thị đã xóa attrs, hàm định dạng ngày, hàm đặt tên nhóm nếu có thay đổi). Tổng test phải >= 476 và qua hết.
12. Kiểm tra cấm import: không có sklearn, scipy, mlxtend trong src, tests, scripts, app.py.
13. app.py phải parse được (ast.parse).

## D. README.md (ở thư mục gốc, tiếng Việt, rõ ràng, không viết quá dài)
Các mục:
1. Giới thiệu: ứng dụng Streamlit phân tích khách hàng cho cửa hàng nhỏ, môn Khai thác dữ liệu, Trường Đại học Giao thông vận tải. Không dùng scikit-learn; mọi thuật toán tự viết bằng numpy và pandas.
2. Chức năng: tải CSV/Excel, làm sạch, tổng quan dữ liệu, phân khúc RFM + K-Means, luật kết hợp Apriori, dự đoán khách rời bỏ (cây quyết định, rừng ngẫu nhiên, KNN so với baseline số đông).
3. Cách chạy trên Windows: tạo venv, cài thư viện từ requirements.txt, chạy streamlit, chạy test (lệnh .venv\Scripts\python.exe ...).
4. Cấu trúc thư mục (src, tests, scripts, data, prompts, app.py, AGENTS.md).
5. Dữ liệu:
   - data/sample_orders.csv: dữ liệu mẫu nhỏ (40 khách), chỉ để chạy thử, quá sạch (mọi luật có confidence 1.0).
   - Dữ liệu thật: Online Retail, 541,909 dòng, từ 01/12/2010 đến 09/12/2011, 8 cột. Nguồn gốc: Dr Daqing Chen, London South Bank University, đăng trên UCI Machine Learning Repository (https://archive.ics.uci.edu/dataset/352/online-retail). Bản dùng để tải là bản trên Kaggle (https://www.kaggle.com/datasets/tunguz/online-retail, giấy phép CC0). Nói rõ file không được đưa vào git (nằm trong .gitignore) và người dùng tự tải.
   - Chừa một dòng "Trích dẫn: [DÁN TRÍCH DẪN TỪ NÚT Cite TRÊN TRANG UCI]" để tôi tự điền. Không được tự bịa trích dẫn.
6. Các quyết định xử lý dữ liệu và lý do:
   - Bỏ dòng thiếu mã khách; bỏ dòng trùng hoàn toàn (có thể xóa nhầm quét lặp hợp lệ, ghi như một hạn chế).
   - Loại mã dịch vụ (StockCode không có chữ số), danh sách sửa được; DCGSSBOY, DCGSSGIRL được giữ vì là sản phẩm thật; C2 không tự phát hiện.
   - Trừ đơn hủy theo thứ tự LIFO (trừ vào lần mua gần nhất trước ngày hủy của cùng khách, cùng sản phẩm); khớp 7,484 / 8,905 dòng hủy (84.04%). Giải thích vì sao: bỏ riêng dòng hủy sẽ làm Monetary phình (khách 12346 và 16446).
   - Dự đoán rời bỏ dùng dữ liệu KHÔNG trừ đơn hủy, vì trừ đơn hủy dùng thông tin xảy ra sau ngày chốt (rò rỉ, 736 lượt ghép xuyên ngày chốt). Ảnh hưởng đo được dưới 1 điểm phần trăm.
   - Không xóa ngoại lệ (IQR đánh dấu 6.5-8% dòng, phần lớn là khách mua sỉ hợp lệ). Thay vào đó cho chọn log1p.
   - Chuẩn hóa mặc định min-max + log1p vì bài giảng dạy min-max và thang log cho phân phối lệch; z-score không log tạo cụm ngoại lệ rất nhỏ (22/22/11/4/6 khách).
   - Nhãn rời bỏ: không mua trong horizon_days (mặc định 90) sau ngày chốt; đặc trưng chỉ lấy từ trước ngày chốt.
7. Kết quả trên dữ liệu thật (cấu hình dùng chính thức, 3,368 khách, 1,449 rời bỏ = 43.02%, ngày chốt 11/09/2011, 5 fold, seed 42):
   baseline 0.5698; cây 0.6627 ± 0.0142; rừng 0.6731 ± 0.0125; KNN 0.6327 ± 0.0160; cả ba hơn baseline ở 5/5 fold.
   Bảng silhouette bốn tổ hợp chuẩn hóa (min-max/z-score x không log/log1p, k = 2..6) kèm cột cụm nhỏ nhất. Số lấy từ data/compare_cleaning_report.txt, chạy lại scripts/compare_cleaning.py nếu cần xác nhận. Không tự bịa số.
8. Hạn chế (viết trung thực):
   - Dữ liệu mẫu 40 khách nên so sánh mô hình không đáng tin; dữ liệu thật mới có ý nghĩa.
   - Silhouette 0.33-0.45 với min-max + log1p cho thấy cấu trúc cụm yếu; phân khúc dùng để mô tả, không phải cụm tách rạch ròi; không dùng silhouette để chọn k.
   - Cửa sổ nhãn (11/09-09/12/2011) trùng mùa Giáng sinh.
   - Accuracy 0.66-0.67 là khiêm tốn (ít đặc trưng, độ sâu mặc định 3).
   - LIFO chỉ khớp 84% dòng hủy.
   - Kết quả là hiệu năng kiểm tra chéo, không phải hiệu năng triển khai thật.
9. Kiểm thử: số test, lệnh chạy, quy tắc cấm sklearn/scipy/mlxtend.
10. Quy trình làm việc: thư mục prompts chứa các prompt dùng khi làm với công cụ AI, giữ lại làm minh chứng quá trình.

## E. Báo cáo cuối
Liệt kê: file đã sửa/tạo, số test, kết quả kiểm tra cấm import, kết quả ast.parse, phiên bản Streamlit và mục nào ở phần B không làm được (nếu có) kèm lý do. Không commit, không push. Xong thì dừng.