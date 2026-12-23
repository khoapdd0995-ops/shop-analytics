# BÁO CÁO ĐỒ ÁN MÔN KHAI THÁC DỮ LIỆU (DATA MINING)
**Đề tài:** Web phân tích khách hàng cho cửa hàng nhỏ (Shop Analytics)
**Tập dữ liệu:** Online Retail (UCI Machine Learning Repository, id 352)
**Trường:** Đại học Giao thông vận tải

## 1.1. GIỚI THIỆU (INTRODUCTION)
### 1.1.1. Định nghĩa bài toán (Problem Definition)
Cửa hàng nhỏ thường chỉ có một bảng đơn hàng nhưng không biết khách của mình gồm những nhóm nào, sản phẩm nào hay được mua cùng nhau và khách nào sắp ngừng mua. Đồ án xây dựng một **ứng dụng web (Streamlit)**: người dùng tải file đơn hàng lên, hệ thống tự làm sạch dữ liệu rồi trả về ba kết quả:
1. **Phân khúc khách hàng** bằng RFM và K-means.
2. **Luật kết hợp sản phẩm** bằng Apriori.
3. **Dự đoán khách rời bỏ** bằng cây quyết định, rừng ngẫu nhiên và KNN.

### 1.1.2. Bối cảnh ứng dụng (Business Context)
- Biết nhóm khách giúp chọn đối tượng chăm sóc, khuyến mãi phù hợp.
- Biết sản phẩm hay mua chung giúp gợi ý bán kèm, sắp xếp gian hàng.
- Biết khách có nguy cơ rời bỏ giúp giữ chân khách trước khi mất.
- **Ràng buộc:** cửa hàng nhỏ không có đội kỹ thuật, nên ứng dụng phải chạy được chỉ với một file CSV/XLSX và giải thích kết quả bằng ngôn ngữ dễ hiểu.

### 1.1.3. Mục tiêu của đồ án (Objectives)
1. Thực hiện đầy đủ quy trình khai thác dữ liệu: thu thập → tiền xử lý → khai thác → hậu xử lý (Bài 2).
2. **Tự cài đặt toàn bộ thuật toán bằng numpy và pandas**, không dùng scikit-learn, scipy hay mlxtend (kiểm tra bằng lệnh tìm chuỗi `sklearn|scipy|mlxtend` trong mã nguồn, kết quả rỗng).
3. Áp dụng các kỹ thuật trong bài giảng: chuẩn hóa min-max, K-means và WSS/BSS (Bài 5), cây quyết định với Gini/entropy, k-fold (Bài 3), KNN (Bài 4).
4. Mở rộng thêm ngoài bài giảng: Apriori, rừng ngẫu nhiên, hệ số silhouette.
5. Kiểm soát rò rỉ dữ liệu (data leakage) và so sánh mọi mô hình với một mốc cơ sở (baseline).
6. Viết kiểm thử tự động cho các mô-đun (`pytest`, xem mục 1.11).

### 1.1.4. Loại bài toán (Task Type)
| Chức năng | Loại bài toán |
| :--- | :--- |
| Phân khúc khách hàng | Học không giám sát: phân cụm (clustering) |
| Luật kết hợp | Khai thác mẫu thường xuyên (frequent pattern mining) |
| Dự đoán rời bỏ | Học có giám sát: phân loại nhị phân (`churn` = 1 nếu khách không mua trong 90 ngày sau mốc cắt) |

## 1.2. MÔ TẢ TẬP DỮ LIỆU & QUY TRÌNH DỰ ÁN (DATASET & WORKFLOW)
### 1.2.1. Nguồn dữ liệu
Online Retail do Dr Daqing Chen (London South Bank University) thu thập, đăng trên UCI. Bản sử dụng được tải từ Kaggle (tunguz, CC0) do mạng không truy cập được UCI.
> Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33

### 1.2.2. Cấu trúc tập dữ liệu
**541.909 dòng × 8 cột**, từ 01/12/2010 08:26 đến 09/12/2011 12:50. Mỗi dòng là một dòng hàng trên hóa đơn.

| Cột | Ý nghĩa | Kiểu (Bài 2, slide 5) |
| :--- | :--- | :--- |
| `InvoiceNo` | Mã hóa đơn (tiền tố `C` là đơn hủy) | Định danh (nominal) |
| `StockCode` | Mã sản phẩm | Định danh |
| `Description` | Tên sản phẩm | Định danh |
| `Quantity` | Số lượng | Số (numeric) |
| `InvoiceDate` | Thời điểm mua | Thời gian |
| `UnitPrice` | Đơn giá | Số |
| `CustomerID` | Mã khách | Định danh |
| `Country` | Quốc gia | Định danh |

### 1.2.3. Quy trình thực hiện (Pipeline)
```text
 File đơn hàng (CSV/XLSX)
        |
 [1] LÀM SẠCH  -> bỏ thiếu CustomerID, đơn hủy, mã dịch vụ, trùng lặp, giá <= 0
        |
        +--> [2a] Bảng RFM (mỗi khách 1 dòng) -> min-max + log1p -> K-means (k=4) -> đặt tên nhóm
        |
        +--> [2b] Ma trận giỏ hàng (đơn x sản phẩm) -> Apriori -> luật (support, confidence, lift)
        |
        +--> [2c] Đặc trưng trước mốc cắt + nhãn churn sau mốc cắt -> cây / rừng / KNN -> k-fold -> so với baseline
        |
 [3] HẬU XỬ LÝ -> biểu đồ, tên nhóm, cảnh báo luật ít bằng chứng, bảng so sánh với baseline
```

### 1.2.4. Ràng buộc học thuật cốt lõi (Academic Constraints)
- Không dùng thư viện học máy có sẵn; mọi thuật toán tự viết.
- Tham số huấn luyện (min-max, ngưỡng) chỉ học trên tập huấn luyện của từng fold.
- Mọi con số trong báo cáo đều tái lập được bằng seed cố định (42).

## 1.3. NẠP DỮ LIỆU & LÀM SẠCH (DATA INGESTION & CLEANING)
Tập thô có 541.909 dòng. Các bước làm sạch theo thứ tự:

| Bước | Dòng bị loại | Lý do |
| :--- | :---: | :--- |
| Thiếu `CustomerID` | 135.080 | Không gán được cho khách nào, không thể phân khúc hay dự đoán |
| Đơn hủy (`InvoiceNo` bắt đầu bằng `C`) | 8.905 (có mã khách) | Không phải giao dịch mua; được dùng để bù trừ (xem dưới) |
| Mã dịch vụ (`StockCode` không có chữ số: POST, M, D, BANK CHARGES…) | 1.786 | Không phải sản phẩm |
| Bù trừ đơn hủy theo nguyên tắc vào-sau-ra-trước (LIFO) | 7.484/8.905 khớp (84,04%) | Trừ lại số lượng đã mua; 4.555 dòng giảm một phần, 2.813 dòng mua bị hủy hết |
| Dòng trùng lặp hoàn toàn | 5.124 | Nhiễu |
| Đơn giá không dương | 31 | Dữ liệu sai |

**Kết quả: 388.535 dòng, 4.324 khách** (cấu hình B, dùng cho phân khúc và luật).

**Ba cấu hình làm sạch** (đã so sánh bằng `scripts/compare_cleaning.py`):

| Cấu hình | Mô tả | Số dòng | Số khách |
| :--- | :--- | :---: | :---: |
| A | Chỉ bỏ thiếu mã khách, đơn hủy, dịch vụ, trùng, giá ≤ 0 | 392.692 | 4.338 |
| **B** | A + bù trừ đơn hủy (mặc định) | **388.535** | **4.324** |
| C | A, không bù trừ (dùng cho dự đoán rời bỏ) | 391.283 | 4.334 |

![Làm sạch dữ liệu](images/01_lam_sach.png)

**Vì sao dự đoán rời bỏ dùng cấu hình C?** Bù trừ đơn hủy dùng thông tin xảy ra *sau* mốc cắt (736 cặp khớp nằm vắt qua mốc), tức là rò rỉ dữ liệu từ tương lai. Cấu hình C tránh việc này; chênh lệch kết quả dưới 1 điểm phần trăm.

**Ngoại lai.** Quy tắc IQR phát hiện khoảng 6,5–8% giá trị ngoại lai ở các cột số. Một cặp mua–hủy có `line_total` 168.469,60 là ví dụ điển hình của "lỗi nhập liệu hay khách triệu phú" (Bài 2, slide 33); đồ án giữ lại và dùng log1p để giảm ảnh hưởng thay vì xóa.

## 1.4. PHÂN KHÚC KHÁCH HÀNG (RFM + K-MEANS)
### 1.4.1. Đặc trưng RFM
Mỗi khách được mô tả bởi ba số: **R** (số ngày từ lần mua gần nhất đến ngày tham chiếu), **F** (số hóa đơn), **M** (tổng tiền chi). Bảng RFM có kích thước 4.324 × 3.
Ngày chốt RFM là 10/12/2011. Trung vị: R = 51 ngày, F = 2, M = 652,995.

### 1.4.2. Chuẩn hóa
Mặc định dùng **log1p rồi min-max về [0, 1]** (Bài 2, slide 57). Lý do: R, F, M lệch phải rất mạnh (trung bình M khoảng 2.049, trung vị 669). Thử z-score không log thì K-means sinh các cụm ngoại lai rất nhỏ (22, 22, 11, 4, 6 khách), không có ý nghĩa kinh doanh.

### 1.4.3. Thuật toán K-means tự cài đặt
Lloyd, khởi tạo ngẫu nhiên, **10 lần khởi tạo**, sai số dừng 1e-4, tối đa 100 vòng, chọn lần có tổng bình phương sai số (SSE/WSS) nhỏ nhất. Cùng seed cho cùng kết quả.

### 1.4.4. Kết quả (k = 4)
SSE = 109,5993. Hệ số silhouette ≈ 0,333 (phần mở rộng, không có trong bài giảng; k được chọn theo khả năng diễn giải, không chọn theo silhouette). Ứng dụng còn hiển thị WSS, BSS, TSS (Bài 5, slide 93).

| Nhóm (tên tự động) | Số khách |
| :--- | :---: |
| Khách vàng (R ≈ 10,3 ngày; F ≈ 13,8; M ≈ 7.719) | 671 |
| Khách thường xuyên mức chi vừa | 904 |
| Khách giá trị khá đang xa dần | 1.495 |
| Khách ít mua lâu chưa quay lại | 1.254 |

Tên nhóm được đặt tự động bằng cách so từng giá trị R, F, M của nhóm với trung vị toàn bộ khách theo ba mức *thấp / cao / rất cao* (rất cao là từ 3 lần trung vị trở lên), có xử lý để mỗi nhóm có tên duy nhất.

![Phân khúc](images/02_phan_khuc.png)

## 1.5. LUẬT KẾT HỢP (APRIORI)
### 1.5.1. Dữ liệu đầu vào
Ma trận giỏ hàng nhị phân: **18.271 đơn × 3.646 sản phẩm** (mỗi ô cho biết đơn có chứa sản phẩm hay không). Ma trận này rất thưa (mật độ chỉ khoảng 0,6%, ước tính từ 388.535 dòng) nên được lưu dạng tập hợp.

### 1.5.2. Thuật toán
Apriori tự cài đặt: sinh tập mục thường xuyên theo từng cấp, cắt tỉa theo tính chất "tập con của tập thường xuyên cũng thường xuyên". Ba độ đo:
- **support** = tỉ lệ đơn chứa cả hai vế.
- **confidence** = P(vế phải | vế trái).
- **lift** = confidence / P(vế phải); lift > 1 nghĩa là mua cùng nhau nhiều hơn mức ngẫu nhiên.

Tham số mặc định của ứng dụng: support 0,1; confidence 0,5; tối đa 3 mục; tối đa 300 sản phẩm phổ biến nhất. Trên dữ liệu thật dùng support **0,01** (với 0,1 gần như không có luật nào). Giới hạn 300 sản phẩm để tránh bùng nổ tổ hợp (C(3646,2) = 6.644.835 so với C(300,2) = 44.850 cặp).

### 1.5.3. Kết quả
Ví dụ điển hình: các cặp tách trà Regency (teacup) có **lift 23,83**, tức mua cùng nhau gấp gần 24 lần so với ngẫu nhiên. Mỗi luật hiển thị thêm `rule_count` và `antecedent_count`; luật có dưới 5 đơn làm bằng chứng được **cảnh báo** là chưa đáng tin.

Dữ liệu mẫu nhỏ (40 khách) được dựng quá sạch nên ở cấu hình chạy thử mọi luật có confidence = 1,0; đây là lý do cần dữ liệu thật để đánh giá đúng. Repo còn giữ `data/online_retail_sample.csv` (10% khách, seed 42, 437 khách, 60.863 dòng) để chạy thử dữ liệu thật; **các số trong báo cáo này tính trên bộ đầy đủ**, không phải mẫu.

![Luật kết hợp](images/03_luat.png)

## 1.6. DỰ ĐOÁN KHÁCH RỜI BỎ (CHURN PREDICTION)
### 1.6.1. Định nghĩa nhãn và chống rò rỉ
- **Mốc cắt:** 11/09/2011. **Khoảng dự đoán:** 90 ngày sau mốc.
- Đặc trưng chỉ tính từ dữ liệu **trước** mốc cắt; nhãn `churn = 1` nếu khách **không mua** trong 90 ngày sau mốc.
- Chỉ giữ khách đã mua trước mốc: **3.368 khách, 1.449 rời bỏ (43,02%)**.
- Sáu đặc trưng: `recency`, `frequency`, `monetary`, `avg_order_value`, `n_products`, `tenure_days`.

### 1.6.2. Mô hình và đánh giá
Phân tầng 5-fold (stratified k-fold, seed 42), đo độ chính xác (accuracy) trung bình.

| Mô hình | Cài đặt | Accuracy trung bình ± độ lệch chuẩn mẫu |
| :--- | :--- | :---: |
| Baseline | Luôn đoán lớp đa số | 0,5698 |
| Cây quyết định | Gini (có tùy chọn entropy), sâu tối đa 3 | 0,6627 ± 0,0142 |
| Rừng ngẫu nhiên | 25 cây, sâu 3 (phần mở rộng) | **0,6731 ± 0,0125** |
| KNN | k = 5, min-max tính trên tập huấn luyện của từng fold | 0,6327 ± 0,0160 |

**Cả ba mô hình đều vượt baseline ở 5/5 fold** (hàm `compare_with_baseline`), và thứ hạng ổn định qua các seed khác nhau (`ranking_stability`). Lớp rừng giới hạn 1–200 cây và độ sâu 1–20; giao diện cho tối đa 100 cây, để tránh treo máy.

![Dự đoán](images/04_du_doan.png)

### 1.6.3. Nhận xét
Accuracy 0,67 là mức vừa phải, vì 6 đặc trưng chỉ mô tả hành vi mua, chưa có thông tin như loại sản phẩm hay khuyến mãi. Giá trị của kết quả nằm ở chỗ nó **ổn định và thắng baseline có kiểm chứng**, không phải ở con số tuyệt đối.

## 1.7. ĐỐI CHIẾU VỚI BÀI GIẢNG

| Nội dung đồ án | Bài giảng | Ghi chú |
| :--- | :---: | :--- |
| Làm sạch, dữ liệu thiếu/trùng/ngoại lai | Bài 2 | slide 33 |
| Chuẩn hóa min-max, log | Bài 2 | slide 57 |
| Thống kê mô tả, bảng tần suất, mode | Bài 2 | slide 63–72 |
| Lấy mẫu 10% khách để có file thật rút gọn | Bài 2 | slide 34–42 |
| Cây quyết định, Gini, entropy, k-fold | Bài 3 | |
| KNN | Bài 4 | |
| K-means, SSE/WSS/BSS | Bài 5 | slide 93 |
| Apriori, rừng ngẫu nhiên, silhouette | Ngoài bài giảng | Phần mở rộng |

## 1.8. HẠN CHẾ
- Một tập dữ liệu duy nhất (bán lẻ quà tặng ở Anh, 2010–2011); chưa kiểm tra trên cửa hàng khác.
- 135.080 dòng thiếu mã khách phải loại, có thể làm lệch tập khách.
- Phân cụm phụ thuộc cách chuẩn hóa và k; silhouette chỉ ≈ 0,333, nghĩa là các nhóm có chồng lấn.
- Dự đoán rời bỏ chỉ dùng 6 đặc trưng và accuracy 0,67.
- Mô hình tự cài đặt chậm hơn thư viện chuyên dụng trên dữ liệu rất lớn nên có giới hạn an toàn (300 sản phẩm, 200 cây).
- Một phần mã được hỗ trợ bởi công cụ AI (Codex) và đã được kiểm chứng bằng kiểm thử tự động và tính tay.

## 1.9. KẾT LUẬN
1. **Hoàn thành đủ quy trình khai thác dữ liệu** trên dữ liệu thật 541.909 dòng, từ làm sạch đến hậu xử lý.
2. **Không dùng thư viện học máy:** mọi thuật toán tự viết bằng numpy/pandas.
3. **Phân khúc rõ nghĩa:** 4 nhóm khách, trong đó "Khách vàng" (671 khách) chi tiêu cao, mua gần đây và thường xuyên.
4. **Luật kết hợp có kiểm soát:** đo bằng lift và cảnh báo luật ít bằng chứng.
5. **Dự đoán rời bỏ có kiểm chứng:** cả ba mô hình thắng baseline 5/5 fold, tốt nhất là rừng ngẫu nhiên (0,6731 so với 0,5698).
6. **Chống rò rỉ dữ liệu:** dùng cấu hình làm sạch C cho dự đoán rời bỏ và học tham số chuẩn hóa chỉ trên tập huấn luyện.

## 1.10. CẤU TRÚC TRIỂN KHAI
- `app.py`: giao diện Streamlit.
- `src/data.py`, `rfm.py`, `rules.py`, `churn.py`, `ml.py`, `stats.py`: làm sạch, RFM + K-means, Apriori, dự đoán rời bỏ, thuật toán học máy, thống kê.
- `tests/`: kiểm thử tự động, ví dụ nhỏ tính tay (chạy bằng `pytest`).
- `scripts/`: `prepare_online_retail.py` (chuyển file gốc), `make_real_sample.py` (lấy mẫu 10% khách), `compare_cleaning.py`, `benchmark_real.py`, `check_buoc19.py`.
- `data/sample_orders.csv`, `data/online_retail_sample.csv`: dữ liệu mẫu có trong kho; file đầy đủ `data/online_retail.csv` (khoảng 46 MB) không đưa lên git.
- `docs/images/`: ảnh minh họa giao diện; `docs/BAO_CAO.md`: báo cáo này.

## 1.11. CÁCH CHẠY
```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
.\.venv\Scripts\python.exe -m pytest tests -q -p no:cacheprovider
```
Chi tiết (chọn cột Online Retail, tái lập báo cáo) xem mục 7 của `README.md`.
