# Web phân tích khách hàng cho shop nhỏ

Bài tập môn **Khai thác dữ liệu, Trường Đại học Giao thông vận tải**. Ứng dụng Streamlit giúp cửa hàng nhỏ đọc lịch sử đơn hàng và hiểu khách hàng. Không dùng scikit-learn hay thư viện học máy có sẵn: các thuật toán được tự viết bằng **numpy và pandas**.

## Chức năng

- Tải CSV/Excel `.xlsx`, chọn cột và làm sạch dữ liệu.
- Tổng quan chất lượng dữ liệu, thống kê mô tả, phân phối và sản phẩm bán chạy.
- Phân khúc khách hàng bằng RFM + K-Means; so sánh silhouette và kích thước cụm.
- Tìm luật kết hợp Apriori, gợi ý combo bằng support, confidence, lift.
- Dự đoán khách rời bỏ bằng cây quyết định, rừng ngẫu nhiên, KNN; so với baseline số đông bằng kiểm tra chéo phân tầng.

## Đối chiếu với bài giảng

Phạm vi đối chiếu là 5 bài giảng đã học; các nội dung bổ sung được tách rõ:

| Theo bài giảng | Mở rộng ngoài bài giảng |
| --- | --- |
| Tiền xử lý, thống kê mô tả, chuẩn hóa min-max, thang log (bài 2) | — |
| Cây quyết định Gini/entropy, confusion matrix, precision/recall/F, k-fold; accuracy có thể gây hiểu lầm khi lệch lớp (bài 3) | Rừng ngẫu nhiên; baseline số đông làm mốc so sánh |
| KNN và chuẩn hóa thang đo trước khi tính khoảng cách (bài 4) | — |
| K-Means, SSE (= WSS), WSS/BSS, đường khuỷu (bài 5; slide 93, 100) | Silhouette, chỉ số đánh giá nội bộ bổ sung |
| — | Luật kết hợp Apriori: support, confidence, lift |

**Chỉ số đánh giá cụm theo bài giảng là SSE (WSS), BSS và đường khuỷu; silhouette nằm ngoài bài giảng.** Trên cùng dữ liệu dùng phân cụm: WSS + BSS = TSS, với TSS là tổng bình phương khoảng cách đến tâm chung. WSS giảm khi tăng k ở nghiệm tối ưu nên không dùng riêng để chọn k; K-Means chạy hữu hạn có thể chưa đạt tối ưu. WSS/BSS giữa các cách chuẩn hóa không so trực tiếp; chỉ so sánh tỉ lệ BSS/TSS. Khi TSS = 0, quy ước tỉ lệ bằng 0.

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

## Ánh xạ thuật toán

Tham số dưới đây đọc từ chữ ký hàm/lớp và cách giao diện gọi, phân biệt mặc định API với mặc định giao diện:

| Thuật toán; hàm/lớp; file | Mặc định và quy tắc thực tế |
| --- | --- |
| K-Means — `kmeans`, `normalize_rfm`, `choose_k`; `src/rfm.py` | API bắt buộc truyền k; giao diện k=4, min-max + log1p. `seed=42`, `max_iter=100`, `tol=1e-4`, `n_init=10`, `initial_centroids=None`. Chọn ngẫu nhiên k **chỉ số** khác nhau; cụm rỗng lấy điểm xa tâm đang gán nhất. Dừng khi độ dịch chuyển lớn nhất của tâm ≤ tol hoặc đủ vòng; lấy lần inertia nhỏ nhất. `choose_k`: k=2..6; giao diện giảm k tối đa khi ít khách. |
| Silhouette — `silhouette_samples`, `silhouette_score`; `src/rfm.py` | Khoảng cách Euclid; `max_samples=3000`, `seed=42` cho điểm trung bình, lấy mẫu khi vượt giới hạn; cụm đơn có điểm 0. Không tự đổi k phân cụm theo điểm cao nhất. |
| Cây quyết định — `DecisionTree`; `src/churn.py` | Lớp: `max_depth=5`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features=None`, `seed=42`, `criterion='gini'`. Giao diện/factory dùng **độ sâu 3**, Gini; chọn được entropy cơ số 2. `max_depth=None` giới hạn 50 tầng; 0 là một lá. Ngưỡng liên tục là trung điểm hai giá trị khác nhau liên tiếp, tính độ tạp có trọng số bằng đếm lớp cộng dồn. Chỉ chia nếu mức giảm > `1e-12`, đủ mẫu ở nút và hai lá; hòa ưu tiên chỉ số đặc trưng rồi ngưỡng nhỏ hơn. Lá hòa chọn nhãn nhỏ hơn. |
| Rừng ngẫu nhiên — `RandomForest`; `src/churn.py` | Lớp: `n_estimators=25`, `max_depth=5`, `min_samples_split=2`, `min_samples_leaf=1`, `max_features='sqrt'`, `bootstrap=True`, `seed=42`, `criterion='gini'`. Giao diện/factory: **25 cây, độ sâu 3**, cùng tiêu chí cây đã chọn. Mỗi nút lấy `max(1, floor(sqrt(số đặc trưng)))` đặc trưng không lặp; mỗi cây nhận seed và mẫu bootstrap riêng. Lớp giới hạn 1..200 cây, độ sâu 1..20; giao diện tối đa 100 cây. Bỏ phiếu, hòa chọn nhãn nhỏ hơn; xác suất là tỉ lệ phiếu, có OOB khi bootstrap. |
| KNN — `KNNClassifier`; `src/churn.py` | `k=5`, `weights='uniform'`, `chunk_size=500`; `normalization=None` mặc định suy ra z-score từ `standardize=True` ngầm định. Giao diện/factory dùng **k=5, uniform, min-max**, chỉ fit tham số trên train của từng fold. Euclid, sắp xếp ổn định: cùng khoảng cách ưu tiên chỉ số train nhỏ hơn; hòa phiếu chọn nhãn nhỏ hơn. Tùy chọn distance dùng 1/khoảng cách; nếu có khoảng cách 0 chỉ các điểm trùng bỏ phiếu. |
| K-fold phân tầng — `stratified_kfold_indices`; `src/ml.py`; `cross_validate_models`; `src/churn.py` | `n_splits=5`, `seed=42` ở API và giao diện. Xáo từng lớp rồi `array_split`, phần đầu nhận dư; mỗi mẫu test đúng một lần. Mọi mô hình dùng cùng fold trong một lần so sánh; tạo mô hình mới và fit chuẩn hóa riêng trên train mỗi fold. |
| Apriori — `build_baskets`, `apriori`, `association_rules`; `src/rules.py` | API: `min_support=0.05`, `max_len=3`, `max_items=300`, `min_confidence=0.3`; giao diện: **support=0.1, confidence=0.5, max_len=3**, tối đa 300 sản phẩm. Đơn × sản phẩm boolean, lặp sản phẩm trong một đơn chỉ tính một lần; lọc support thấp, giới hạn sản phẩm trước, ghép và tỉa ứng viên theo tập con. Dừng khi hết tập phổ biến hoặc đạt max_len; luật sắp lift giảm rồi confidence giảm. |

Chưa có tự động tìm siêu tham số, dừng sớm bằng tập validation, khởi tạo K-Means++ hay cắt tỉa cây sau huấn luyện; không giả định các tính năng này đã được cài đặt.

## Dữ liệu

- `data/sample_orders.csv`: dữ liệu mẫu nhỏ, **40 khách**, chỉ để chạy thử. Dữ liệu được dựng quá sạch; ở cấu hình chạy thử, các luật thu được có confidence 1.0, không phản ánh độ khó của dữ liệu thật.
- **Online Retail**: 541.909 dòng, 8 cột, từ **01/12/2010 đến 09/12/2011**. Nguồn gốc: **Dr Daqing Chen, London South Bank University**, đăng trên [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online-retail). Bản dùng để tải là [bản trên Kaggle của tunguz](https://www.kaggle.com/datasets/tunguz/online-retail), ghi giấy phép CC0; trang UCI gốc ghi CC BY 4.0. Giữ thông tin nguồn khi sử dụng dữ liệu.
- Người dùng **tự tải** dữ liệu thật. Giao diện nhận CSV hoặc XLSX; script so sánh đọc `data/online_retail.csv` với các cột InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country. File thật **không đưa vào Git**, đã nằm trong `.gitignore`; chỉ file mẫu được giữ lại.

Trích dẫn: [DÁN TRÍCH DẪN TỪ NÚT Cite TRÊN TRANG UCI]

## Quyết định xử lý dữ liệu

- Bỏ dòng thiếu mã khách vì không thể gắn lịch sử mua cho đúng người. Có tùy chọn bỏ dòng trùng hoàn toàn; hạn chế là có thể xóa nhầm lần quét lặp hợp lệ.
- Gợi ý loại mã dịch vụ theo quy tắc **StockCode không chứa chữ số**, danh sách sửa được. Mặc định giữ **DCGSSBOY, DCGSSGIRL** vì là sản phẩm thật. Hai mã chỉ có **24 dòng** trong Online Retail, cả **24 dòng thiếu mã khách** và đã bị loại khi bỏ dòng thiếu mã khách; kết quả không phụ thuộc việc giữ hay loại hai mã này. **C2** có chữ số nên không tự được phát hiện; người dùng có thể chọn thêm.
- Đối trừ đơn hủy theo **LIFO**: trừ vào lần mua gần nhất, có ngày nhỏ hơn hoặc bằng ngày hủy, cùng khách và cùng sản phẩm; giữ giá dòng mua. Ghép được **7.484 / 8.905 dòng hủy (84,04%)** trong báo cáo 21B/21C. Chỉ bỏ dòng hủy sẽ làm Monetary phình: khách **12346** mua rồi hủy hết 74.215 sản phẩm; khách **16446** có đơn 80.995 sản phẩm bị hủy hết, phần mua còn lại chỉ 2,90.
- **Dự đoán rời bỏ không đối trừ hủy**: dùng bản sạch riêng, chỉ bỏ dòng hủy và giữ dòng mua. Đối trừ toàn kỳ có **736 lượt ghép xuyên ngày chốt**, làm đặc trưng biết thông tin tương lai. Khi so B với C, accuracy trung bình đổi dưới **1 điểm phần trăm** (cây khoảng 0,61; rừng 0,93; KNN 0,47 điểm). Đây là đối chiếu có tập khách khác nhau, không phải phép đo tác động riêng của một yếu tố.
- **Không xóa khách ngoại lệ**: IQR đánh dấu khoảng **6,5–8%** dòng theo đại lượng trong lần kiểm tra dữ liệu thật; nhiều giá trị lớn có thể là giao dịch mua sỉ hợp lệ. Dấu IQR chỉ là gợi ý kiểm tra, không chứng minh dữ liệu sai. Cho chọn **log1p = ln(1+x)** thay vì xóa khách.
- Mặc định **min-max + log1p** vì bài giảng dạy min-max và dùng thang log cho phân phối lệch; đây là quyết định phương pháp, không chọn theo điểm cao nhất. Z-score không log tạo cụm nhỏ nhất chỉ **22/22/11/4/6 khách** ở k = 2/3/4/5/6.
- **Tên nhóm** theo R/F/M trung bình cụm trên thang gốc: **thấp** < trung vị; **cao** từ trung vị đến dưới 3 lần trung vị; **rất cao** ≥ 3 lần trung vị. Trung vị 0: âm là thấp, 0 là cao, dương là rất cao. Tên không theo mã cụm, sửa tay được; tên trùng được thêm hậu tố theo Monetary trung bình hoặc đánh số.
- **Ưu tiên đặt tên**: (1) R thấp, F hoặc M rất cao → **Khách vàng**; (2) R thấp, F/M đều cao → **Khách thường xuyên, mức chi vừa**; (3) cả ba thấp → **Khách mới hoặc chi ít**; (4) R rất cao, F/M cao trở lên → **Khách giá trị cao lâu chưa quay lại**; (5) R cao, F/M cao trở lên → **Khách giá trị khá, đang xa dần**; (6) R cao/rất cao, F/M thấp → **Khách ít mua lâu chưa quay lại**; còn lại → **Khách nhóm trung gian**.
- **Ví dụ**: 4.324 khách, ngày chốt 10/12/2011, trung vị **R=51, F=2, M=652,995**. A (64,1; 3,1; 1174) → **Khách giá trị khá, đang xa dần**; B (15,8; 2,8; 859) → **Khách thường xuyên, mức chi vừa**; C (10,3; 13,8; 7719) → **Khách vàng**; D (228,6; 1,4; 435) → **Khách ít mua lâu chưa quay lại**.
- **Nhãn rời bỏ** = không mua trong `horizon_days` (mặc định 90) sau ngày chốt. Đặc trưng chỉ dùng giao dịch trước ngày chốt; cửa sổ nhãn là `[cutoff, cutoff + horizon_days)`. Chỉ dùng cửa sổ được quan sát đầy đủ. Chuẩn hóa cho mô hình chỉ tính từ tập train của từng fold.

## Kết quả trên dữ liệu thật

Số dưới đây giữ nguyên từ `data/compare_cleaning_report.txt`, không chọn tham số theo kết quả. Cấu hình dự đoán chính thức **C**: loại mã dịch vụ, không đối trừ hủy; **3.368 khách**, **1.449 rời bỏ (43,02%)**, ngày chốt **11/09/2011**, horizon 90 ngày, 5 fold, seed 42. Theo mặc định thật của giao diện: cây/rừng **Gini, độ sâu 3**; rừng **25 cây**; KNN **k=5, min-max** tính trên train. Entropy chỉ là tùy chọn tham khảo, không thay bảng kết quả chính.

| Mô hình | Accuracy trung bình ± độ lệch chuẩn mẫu | Fold hơn baseline |
| --- | ---: | ---: |
| Baseline số đông | 0,5698 | — |
| Cây quyết định | 0,6627 ± 0,0142 | 5/5 |
| Rừng ngẫu nhiên | 0,6731 ± 0,0125 | 5/5 |
| KNN | 0,6327 ± 0,0160 | 5/5 |

Baseline trong lần chạy này luôn đoán ở lại nên Precision, Recall, F1 của lớp rời bỏ bằng 0 theo quy ước. Với dữ liệu khác, baseline vẫn theo lớp số đông của tập train, có thể là lớp rời bỏ.

Bảng phân cụm lịch sử dùng **cấu hình B** (đối trừ và loại mã dịch vụ): **4.324 khách**, ngày chốt RFM 10/12/2011. Silhouette lấy mẫu tối đa 3.000 khách với seed cố định; cụm nhỏ nhất tính trên toàn bộ khách. Số liệu không đổi khi giữ DCGSSBOY/DCGSSGIRL, vì cả 24 dòng của hai mã đã bị loại do thiếu mã khách.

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

**564 test đã đạt** theo kết quả chạy pytest thực tế: kiểm thử hồi quy, định dạng giao diện, ngày, attrs, tên nhóm, biểu đồ và luồng giao diện không cần server. Có test cho mọi tổ hợp RFM ba mức, từng nhánh ưu tiên đặt tên, tên trùng/sửa tay, trung vị bằng 0; WSS/BSS/TSS; Gini/entropy, information gain và cache riêng theo tiêu chí. Không dùng thư viện học máy làm đáp án đối chiếu; ví dụ nhỏ được tính tay.

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
.\.venv\Scripts\python.exe -c "import ast; ast.parse(open('app.py', encoding='utf-8').read())"
```

Cấm import **sklearn, scipy, mlxtend** trong `src/`, `tests/`, `scripts/`, `app.py`. Thư viện cho phép: pandas, numpy, plotly, streamlit, openpyxl, pytest. Giao diện đã kiểm tra với **Streamlit 1.68.0**.

## Quy trình làm việc

Thư mục `prompts/` giữ các prompt đã dùng với công cụ AI theo từng bước, làm minh chứng quá trình. Chỉ thực hiện bước được cho phép, kiểm tra rồi báo cáo; người học cần đọc và giải thích được thuật toán, lựa chọn dữ liệu và các hạn chế trên.
