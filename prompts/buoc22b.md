# BƯỚC 22B: SỬA CÁCH ĐẶT TÊN NHÓM KHÁCH HÀNG

Chỉ làm bước 22B. Không đổi thuật toán K-Means, không đổi số liệu nào khác.

## Vấn đề
Cách gán mức hiện chỉ có "cao" và "thấp" so với trung vị toàn bộ khách, nên hai cụm rất khác nhau (M 859 và M 7,719) cùng bị gọi là "Khách vàng", và một cụm có R 64 ngày (chỉ nhỉnh hơn trung vị) bị gọi là "lâu chưa quay lại".

## Yêu cầu
1. Mỗi chỉ số R, F, M có 3 mức so với trung vị toàn bộ khách (tính trên thang gốc, như hiện nay):
   - "thấp": nhỏ hơn trung vị
   - "cao": từ trung vị đến dưới 3 lần trung vị
   - "rất cao": từ 3 lần trung vị trở lên
   Nếu trung vị bằng 0 thì xử lý hợp lý và ghi chú trong docstring.
2. Tên gợi ý theo thứ tự ưu tiên sau (dùng mức đã tính, dòng nào khớp trước thì lấy):
   - F hoặc M "rất cao" và R "thấp": "Khách vàng"
   - R "thấp", F và M "cao": "Khách thường xuyên, mức chi vừa"
   - R "thấp", F và M "thấp": "Khách mới hoặc chi ít"
   - R "rất cao", F và M "cao" trở lên: "Khách giá trị cao lâu chưa quay lại"
   - R "cao", F và M "cao" trở lên: "Khách giá trị khá, đang xa dần"
   - R "cao" hoặc "rất cao", F và M "thấp": "Khách ít mua lâu chưa quay lại"
   - Các trường hợp còn lại: "Khách nhóm trung gian"
3. Tên phải duy nhất. Nếu hai cụm vẫn trùng tên thì thêm hậu tố phân biệt theo tổng tiền trung bình, ví dụ " (chi nhiều hơn)" và " (chi ít hơn)", hoặc số thứ tự 1, 2. Không được để hai cụm cùng một tên.
4. Bảng "Đặc điểm từng cụm": cột Mức R, Mức F, Mức M hiển thị 3 mức mới. Chú thích dưới bảng nói rõ "cao" nghĩa là từ trung vị đến dưới 3 lần trung vị, "rất cao" là từ 3 lần trung vị trở lên.
5. Tên vẫn sửa tay được và vẫn gắn với đặc điểm cụm, không gắn với số thứ tự cụm.
6. Cập nhật README: mục nói về đặt tên nhóm (nếu có) cho khớp với cách mới.
7. Test mới: ít nhất 6 test cho hàm đặt tên (mỗi nhánh trong bước 2, tên duy nhất khi trùng, trung vị bằng 0). Chạy toàn bộ test, kiểm tra cấm import sklearn/scipy/mlxtend, ast.parse app.py.

## Kiểm tra trên dữ liệu thật
Với bốn cụm (R, F, M) sau, tên phải ra khác nhau và hợp lý (dùng trung vị thật của dữ liệu, không hard-code):
  cụm A: 64.1, 3.1, 1174 | cụm B: 15.8, 2.8, 859 | cụm C: 10.3, 13.8, 7719 | cụm D: 228.6, 1.4, 435
Mong đợi: C là "Khách vàng", D là "Khách ít mua lâu chưa quay lại", A và B có tên khác nhau và khác C.

## Báo cáo cuối
Liệt kê file đã sửa, số test, kết quả cấm import, ast.parse, và tên nhóm thực tế cho bốn cụm trên. Không commit, không push. Xong thì dừng.