# BƯỚC 23: ĐỐI CHIẾU VỚI BÀI GIẢNG (WSS/BSS, ENTROPY) VÀ HOÀN THIỆN README

Chỉ làm bước 23. Mặc định mọi thứ giữ nguyên, kết quả số hiện có không được đổi (tiêu chí cây mặc định vẫn là Gini).
Phạm vi bài giảng của thầy chỉ gồm 5 bài: (1) giới thiệu; (2) dữ liệu, tiền xử lý, chuẩn hóa, lấy mẫu; (3) phân loại, cây quyết định, đánh giá; (4) KNN, SVM, hồi quy logistic, Naive Bayes; (5) phân cụm, K-means, phân cấp, DBSCAN, đánh giá cụm. Không có bài về luật kết hợp, rừng ngẫu nhiên hay silhouette.

## A. Thêm WSS và BSS vào so sánh phân cụm (bài 5, slide 93)
1. Với mỗi kết quả K-means (trên dữ liệu đã chuẩn hóa/biến đổi dùng để phân cụm), tính:
   - WSS = tổng bình phương khoảng cách từ mỗi điểm đến tâm cụm của nó (chính là inertia hiện có).
   - BSS = tổng của m_i * ||c_i - c||^2 với m_i là số điểm của cụm i, c_i là tâm cụm i, c là trung bình toàn bộ.
   - TSS = tổng bình phương khoảng cách từ mọi điểm đến c. Phải thỏa WSS + BSS = TSS (sai số số học nhỏ).
   - Tỉ lệ BSS/TSS.
2. Thêm 3 cột WSS, BSS, BSS/TSS vào bảng so sánh các tổ hợp chuẩn hóa và bảng chọn k. Ghi chú ngay dưới bảng: WSS luôn giảm khi tăng k nên không thể dùng một mình để chọn k; tìm "khuỷu" (bài 5, slide 100); WSS và BSS của các cách chuẩn hóa khác nhau không so sánh trực tiếp được, chỉ so sánh tỉ lệ BSS/TSS.
3. Hàm tính đặt trong src/rfm.py (hoặc nơi hợp lý), docstring tiếng Việt, test: ví dụ nhỏ tính tay (ít nhất 6 điểm 1 chiều hoặc 2 chiều, 2 cụm) kiểm WSS, BSS, TSS và WSS+BSS=TSS; test trường hợp k=1 (BSS=0).

## B. Tùy chọn tiêu chí chia của cây: Gini hoặc entropy (bài 3, slide 38-40)
1. Thêm tham số criterion = "gini" (mặc định) hoặc "entropy" cho cây quyết định và rừng ngẫu nhiên trong src/churn.py. Entropy dùng log cơ số 2, quy ước 0*log0 = 0. Chọn điểm cắt bằng mức giảm độ tạp (information gain khi dùng entropy), cùng cách tính trung bình có trọng số các nút con như hiện nay.
2. Giao diện phần dự đoán rời bỏ: thêm hộp chọn "Tiêu chí chia của cây" (Gini / Entropy), mặc định Gini. Giá trị này phải nằm trong khóa cache và form hiện có.
3. Test tính tay theo ví dụ bài giảng (slide 40): nút có phân bố (0,6): Gini 0, entropy 0; (1,5): Gini 0.278, entropy 0.650; (2,4): Gini 0.444, entropy 0.918. Thêm test một lần chia nhỏ tính tay information gain, và test cả hai tiêu chí trả về cây hợp lệ trên dữ liệu mẫu. Test mặc định (không truyền criterion) cho kết quả y hệt trước đây.
4. Trong báo cáo cuối, chạy thử trên dữ liệu thật cấu hình C (ngày chốt 11/09/2011, 5 fold, seed 42, độ sâu 3) với entropy và ghi accuracy từng mô hình để tham khảo. Không đưa kết quả entropy vào phần kết quả chính của README và không đổi mặc định.

## C. README.md
1. Thêm mục "Đối chiếu với bài giảng" gồm bảng hai cột nhóm: "Theo bài giảng" và "Mở rộng ngoài bài giảng":
   - Theo bài giảng: tiền xử lý, thống kê mô tả, chuẩn hóa min-max, thang log (bài 2); cây quyết định với Gini/entropy, confusion matrix, precision/recall/F, k-fold, nhận xét accuracy gây hiểu lầm khi lệch lớp (bài 3); KNN và chuẩn hóa thang đo (bài 4); K-means, SSE, WSS/BSS, đường khuỷu (bài 5).
   - Mở rộng: silhouette, rừng ngẫu nhiên, luật kết hợp Apriori (support, confidence, lift), baseline số đông dùng làm mốc so sánh.
   Ghi rõ silhouette là chỉ số nội bộ bổ sung ngoài bài giảng; chỉ số theo bài là SSE (WSS), BSS và đường khuỷu.
2. Thêm bảng "Ánh xạ thuật toán": mỗi thuật toán tự viết (K-means, silhouette, cây quyết định, rừng ngẫu nhiên, KNN, k-fold phân tầng, Apriori) gồm: tên hàm/lớp, file, tham số mặc định THẬT đọc từ code và giao diện (số cây, k của KNN, độ sâu, ngưỡng dừng như min_samples_leaf nếu có, cách khởi tạo tâm cụm, tiêu chí hội tụ, cách xử lý hòa phiếu của KNN, cách chọn điểm cắt liên tục). Chỗ nào code chưa có thì ghi "chưa có". Không đoán.
3. Sửa dòng "rừng 25 cây; KNN k=5" trong mục kết quả cho đúng với giá trị mặc định thật.
4. Mục xử lý dữ liệu: ghi rõ DCGSSBOY và DCGSSGIRL chỉ có 24 dòng trong Online Retail, cả 24 dòng đều thiếu mã khách nên bị loại ở bước bỏ dòng thiếu mã khách; kết quả không phụ thuộc việc giữ hay loại hai mã này. Sửa câu "giao diện hiện giữ thêm hai mã sản phẩm thật" ở mục bảng phân cụm lịch sử cho khớp (bỏ nhắc số bước).
5. Rút gọn các mục về tên nhóm (hiện 3 gạch đầu dòng dài): bỏ tên hàm/API nội bộ và chữ "bước 22B"; giữ: định nghĩa ba mức, thứ tự ưu tiên đặt tên, bốn cụm ví dụ kèm tên (A,B,C,D) và trung vị thật (R=51, F=2, M=652.995), tên sửa tay được. Giữ nguyên mọi con số.
6. Giữ dòng "Trích dẫn: [DÁN TRÍCH DẪN TỪ NÚT Cite TRÊN TRANG UCI]" nguyên văn. Cập nhật số test đúng kết quả pytest thật.

## D. Kiểm tra
- Chạy toàn bộ test, kiểm tra cấm import sklearn/scipy/mlxtend, ast.parse app.py.
- Chạy scripts/compare_cleaning.py và xác nhận cấu hình C vẫn ra baseline 0.5698, cây 0.6627, rừng 0.6731, KNN 0.6327 (mặc định Gini).

## E. Báo cáo cuối
Liệt kê file đã sửa/tạo, số test, kiểm tra cấm import, số của cấu hình C sau thay đổi, kết quả entropy tham khảo, và bảng ánh xạ thuật toán (tham số thật). Không commit, không push. Xong thì dừng.