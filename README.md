# Web phân tích khách hàng cho shop nhỏ

Bài tập môn **Khai thác dữ liệu, Trường Đại học Giao thông vận tải**. Ứng dụng Streamlit giúp cửa hàng nhỏ đọc lịch sử đơn hàng và hiểu khách hàng. Không dùng scikit-learn hay thư viện học máy có sẵn: các thuật toán được tự viết bằng **numpy và pandas**.

## Chức năng

- Tải CSV/Excel `.xlsx`, chọn cột và làm sạch dữ liệu.
- Tổng quan chất lượng dữ liệu, thống kê mô tả, phân phối và sản phẩm bán chạy.
- Phân khúc khách hàng bằng RFM + K-Means; so sánh silhouette và kích thước cụm.
- Tìm luật kết hợp Apriori, gợi ý combo bằng support, confidence, lift.
- Dự đoán khách rời bỏ bằng cây quyết định, rừng ngẫu nhiên, KNN; so với baseline số đông bằng kiểm tra chéo phân tầng.

## Chạy trên Windows

Mở terminal PowerShell tại thư mục project. Nếu chưa có `.venv`, tạo bằng lệnh đầu bên dưới (cần cài Python có trình khởi chạy `py`). Có thể dùng **Python: Create Environment → Venv** trong VS Code thay thế. Sau khi tạo, mọi lệnh đều gọi trực tiếp Python của `.venv`, không cần kích hoạt môi trường.

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Chọn file mẫu hoặc tải file, ánh xạ các cột rồi bấm **Làm sạch dữ liệu**. Mặc định phân khúc: **min-max + log1p, k = 4**; vẫn có thể đổi. Bấm **Phân cụm** để xem kết quả. Mở ô **Mở phần dự đoán khách rời bỏ** khi cần so sánh mô hình; dữ liệu dự đoán được chuẩn bị riêng và cache.

## Cấu trúc thư mục

```text
app.py          Giao diện và định dạng hiển thị
AGENTS.md       Quy tắc, phạm vi và kế hoạch từng bước
requirements.txt
src/            Đọc/làm sạch, thống kê, chuẩn hóa, RFM, luật, dự đoán
tests/          Ví dụ nhỏ tính tay và kiểm thử hồi quy
scripts/        Chạy đối chiếu, benchmark trên dữ liệu thật
data/           File mẫu; dữ liệu thật và báo cáo cục bộ bị Git bỏ qua
prompts/        Prompt theo từng bước, minh chứng quá trình làm với công cụ AI
```

## Dữ liệu

- `data/sample_orders.csv`: dữ liệu mẫu nhỏ, **40 khách**, chỉ để chạy thử. Dữ liệu được dựng quá sạch; ở cấu hình chạy thử, các luật thu được có confidence 1.0, không phản ánh độ khó của dữ liệu thật.
- **Online Retail**: 541.909 dòng, 8 cột, từ **01/12/2010 đến 09/12/2011**. Nguồn gốc: **Dr Daqing Chen, London South Bank University**, đăng trên [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online-retail). Bản dùng để tải là [bản trên Kaggle của tunguz](https://www.kaggle.com/datasets/tunguz/online-retail), ghi giấy phép CC0; trang UCI gốc ghi CC BY 4.0. Giữ thông tin nguồn khi sử dụng dữ liệu.
- Người dùng **tự tải** dữ liệu thật. Giao diện nhận CSV hoặc XLSX; script so sánh đọc `data/online_retail.csv` với các cột InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country. File thật **không đưa vào Git**, đã nằm trong `.gitignore`; chỉ file mẫu được giữ lại.

Trích dẫn: [DÁN TRÍCH DẪN TỪ NÚT Cite TRÊN TRANG UCI]

## Quyết định xử lý dữ liệu

- Bỏ dòng thiếu mã khách vì không thể gắn lịch sử mua cho đúng người. Có tùy chọn bỏ dòng trùng hoàn toàn; hạn chế là có thể xóa nhầm lần quét lặp hợp lệ.
- Gợi ý loại mã dịch vụ theo quy tắc **StockCode không chứa chữ số**, danh sách sửa được. Mặc định giữ **DCGSSBOY, DCGSSGIRL** vì là sản phẩm thật. **C2** có chữ số nên không tự được phát hiện; người dùng có thể chọn thêm.
- Đối trừ đơn hủy theo **LIFO**: trừ vào lần mua gần nhất, có ngày nhỏ hơn hoặc bằng ngày hủy, cùng khách và cùng sản phẩm; giữ giá dòng mua. Ghép được **7.484 / 8.905 dòng hủy (84,04%)** trong báo cáo 21B/21C. Chỉ bỏ dòng hủy sẽ làm Monetary phình: khách **12346** mua rồi hủy hết 74.215 sản phẩm; khách **16446** có đơn 80.995 sản phẩm bị hủy hết, phần mua còn lại chỉ 2,90.
- **Dự đoán rời bỏ không đối trừ hủy**: dùng bản sạch riêng, chỉ bỏ dòng hủy và giữ dòng mua. Đối trừ toàn kỳ có **736 lượt ghép xuyên ngày chốt**, làm đặc trưng biết thông tin tương lai. Khi so B với C, accuracy trung bình đổi dưới **1 điểm phần trăm** (cây khoảng 0,61; rừng 0,93; KNN 0,47 điểm). Đây là đối chiếu có tập khách khác nhau, không phải phép đo tác động riêng của một yếu tố.
- **Không xóa khách ngoại lệ**: IQR đánh dấu khoảng **6,5–8%** dòng theo đại lượng trong lần kiểm tra dữ liệu thật; nhiều giá trị lớn có thể là giao dịch mua sỉ hợp lệ. Dấu IQR chỉ là gợi ý kiểm tra, không chứng minh dữ liệu sai. Cho chọn **log1p = ln(1+x)** thay vì xóa khách.
- Mặc định **min-max + log1p** vì bài giảng dạy min-max và dùng thang log cho phân phối lệch; đây là quyết định phương pháp, không chọn theo điểm cao nhất. Z-score không log tạo cụm nhỏ nhất chỉ **22/22/11/4/6 khách** ở k = 2/3/4/5/6.
- **Tên nhóm dựa trên đặc điểm, không theo mã cụm**. So R/F/M trung bình cụm trên thang gốc với trung vị toàn bộ khách: **thấp** khi dưới trung vị, **cao** từ trung vị đến dưới 3 lần trung vị, **rất cao** từ 3 lần trung vị trở lên. Nếu trung vị bằng 0: số âm là thấp, 0 là cao, dương là rất cao, không chia cho 0. Tên được chọn theo quy tắc ưu tiên dưới đây, vẫn sửa tay được và luôn được phân biệt khi trùng. Chỉ thay nhãn mô tả, không thay RFM hay kết quả K-Means. API `summarize_clusters(reference="mean")` giữ cách tóm tắt hai mức cũ; giao diện dùng `reference="median"` với ba mức.
- Gợi ý tên theo thứ tự ưu tiên: (1) R thấp, F hoặc M rất cao → **Khách vàng**; (2) R thấp, F và M cao → **Khách thường xuyên, mức chi vừa**; (3) cả ba thấp → **Khách mới hoặc chi ít**; (4) R rất cao, F và M cao trở lên → **Khách giá trị cao lâu chưa quay lại**; (5) R cao, F và M cao trở lên → **Khách giá trị khá, đang xa dần**; (6) R cao/rất cao, F và M thấp → **Khách ít mua lâu chưa quay lại**; còn lại → **Khách nhóm trung gian**. Người dùng vẫn sửa tay được. Tên trùng được phân biệt theo Monetary trung bình bằng hậu tố **chi nhiều hơn/chi ít hơn**, hoặc đánh số nếu nhiều cụm/bằng tiền; tên nhập tay trùng cũng được xử lý để mọi bảng, biểu đồ và CSV dùng tên duy nhất.
- Đối chiếu bước 22B: trung vị thực của 4.324 khách sau làm sạch/đối trừ, ngày chốt 10/12/2011 là **R = 51, F = 2, M = 652,995**. Với trung bình cụm A (64,1; 3,1; 1174), B (15,8; 2,8; 859), C (10,3; 13,8; 7719), D (228,6; 1,4; 435): A là **Khách giá trị khá, đang xa dần**, B là **Khách thường xuyên, mức chi vừa**, C là **Khách vàng**, D là **Khách ít mua lâu chưa quay lại**. Đây là tên tính từ đặc điểm, không phải ánh xạ cố định A/B/C/D trong code.
- **Nhãn rời bỏ** = không mua trong `horizon_days` (mặc định 90) sau ngày chốt. Đặc trưng chỉ dùng giao dịch trước ngày chốt; cửa sổ nhãn là `[cutoff, cutoff + horizon_days)`. Chỉ dùng cửa sổ được quan sát đầy đủ. Chuẩn hóa cho mô hình chỉ tính từ tập train của từng fold.

## Kết quả trên dữ liệu thật

Số dưới đây giữ nguyên từ `data/compare_cleaning_report.txt` của **bước 21C**, không tính lại hay chọn tham số theo kết quả. Cấu hình dự đoán chính thức **C**: loại mã dịch vụ, không đối trừ hủy; **3.368 khách**, **1.449 rời bỏ (43,02%)**, ngày chốt **11/09/2011**, horizon 90 ngày, 5 fold, seed 42. Cây/rừng có độ sâu 3; rừng 25 cây; KNN k=5, min-max tính trên train.

| Mô hình | Accuracy trung bình ± độ lệch chuẩn mẫu | Fold hơn baseline |
| --- | ---: | ---: |
| Baseline số đông | 0,5698 | — |
| Cây quyết định | 0,6627 ± 0,0142 | 5/5 |
| Rừng ngẫu nhiên | 0,6731 ± 0,0125 | 5/5 |
| KNN | 0,6327 ± 0,0160 | 5/5 |

Baseline trong lần chạy này luôn đoán ở lại nên Precision, Recall, F1 của lớp rời bỏ bằng 0 theo quy ước. Với dữ liệu khác, baseline vẫn theo lớp số đông của tập train, có thể là lớp rời bỏ.

Bảng phân cụm lịch sử dùng **cấu hình B** (đối trừ và loại mã dịch vụ): **4.324 khách**, ngày chốt RFM 10/12/2011. Silhouette lấy mẫu tối đa 3.000 khách với seed cố định; cụm nhỏ nhất tính trên toàn bộ khách. Số liệu giữ nguyên theo báo cáo; giao diện hiện giữ thêm hai mã sản phẩm thật.

| Chuẩn hóa | Biến đổi | k | Silhouette | Cụm nhỏ nhất |
| --- | --- | ---: | ---: | ---: |
| Min-max | Không | 2 | 0,721904 | 1.073 |
| Min-max | Không | 3 | 0,650459 | 627 |
| Min-max | Không | 4 | 0,568540 | 500 |
| Min-max | Không | 5 | 0,552258 | 318 |
| Min-max | Không | 6 | 0,565297 | 23 |
| Min-max | log1p | 2 | 0,446682 | 1.890 |
| Min-max | log1p | 3 | 0,369317 | 1.003 |
| Min-max | log1p | 4 | 0,333141 | 671 |
| Min-max | log1p | 5 | 0,363918 | 438 |
| Min-max | log1p | 6 | 0,356914 | 360 |
| Z-score | Không | 2 | 0,894034 | 22 |
| Z-score | Không | 3 | 0,590525 | 22 |
| Z-score | Không | 4 | 0,617535 | 11 |
| Z-score | Không | 5 | 0,600705 | 4 |
| Z-score | Không | 6 | 0,522211 | 6 |
| Z-score | log1p | 2 | 0,432731 | 1.655 |
| Z-score | log1p | 3 | 0,338725 | 736 |
| Z-score | log1p | 4 | 0,338528 | 706 |
| Z-score | log1p | 5 | 0,319004 | 376 |
| Z-score | log1p | 6 | 0,313007 | 330 |

Có thể tái lập báo cáo cục bộ (cần file dữ liệu thật):

```powershell
.\.venv\Scripts\python.exe scripts\compare_cleaning.py
```

## Hạn chế

- Mẫu 40 khách quá ít để so sánh mô hình đáng tin; dữ liệu thật mới có ý nghĩa cho đánh giá này.
- Silhouette khoảng **0,33–0,45** với min-max + log1p cho thấy cấu trúc cụm yếu. Phân khúc dùng để mô tả, không phải những nhóm tách rạch ròi; **không dùng silhouette để tự chọn k**. Giao diện chỉ thông báo k có điểm cao nhất để tham khảo.
- Cửa sổ nhãn **11/09–09/12/2011** trùng mùa mua sắm Giáng sinh, có thể làm lệch cách hiểu rời bỏ.
- Accuracy **0,66–0,67** còn khiêm tốn: ít đặc trưng, độ sâu mặc định 3, chưa chứng minh hiệu quả kinh doanh.
- LIFO chỉ khớp khoảng **84%** dòng hủy; không có mã tham chiếu hoàn trả nên ghép gần nhất chưa chắc là đơn được hoàn thật.
- Kết quả là **hiệu năng kiểm tra chéo**, không phải hiệu năng triển khai thật hoặc kiểm chứng dự báo trên một giai đoạn tương lai độc lập.

## Kiểm thử

**540 test đã đạt** theo kết quả chạy pytest thực tế: kiểm thử hồi quy, định dạng giao diện, ngày, attrs, tên nhóm, biểu đồ và luồng giao diện không cần server. Có test cho mọi tổ hợp RFM ba mức, từng nhánh ưu tiên đặt tên, tên trùng/sửa tay và trung vị bằng 0. Không dùng thư viện học máy làm đáp án đối chiếu; ví dụ nhỏ được tính tay.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
.\.venv\Scripts\python.exe -c "import ast; ast.parse(open('app.py', encoding='utf-8').read())"
```

Cấm import **sklearn, scipy, mlxtend** trong `src/`, `tests/`, `scripts/`, `app.py`. Thư viện cho phép: pandas, numpy, plotly, streamlit, openpyxl, pytest. Giao diện đã kiểm tra với **Streamlit 1.68.0**.

## Quy trình làm việc

Thư mục `prompts/` giữ các prompt đã dùng với công cụ AI theo từng bước, làm minh chứng quá trình. Chỉ thực hiện bước được cho phép, kiểm tra rồi báo cáo; người học cần đọc và giải thích được thuật toán, lựa chọn dữ liệu và các hạn chế trên.
