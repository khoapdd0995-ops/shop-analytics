"""Bước 21C: đối chiếu A/B/C và dự đoán không đối trừ thông tin hủy tương lai."""

from contextlib import redirect_stdout
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data import clean_orders, detect_service_codes, read_orders, service_code_summary
from src.rfm import calculate_rfm, compare_rfm_normalizations, kmeans, normalize_rfm, summarize_clusters
from src.churn import build_churn_dataset, compare_with_baseline, cross_validate_models, default_cutoff, default_model_factories

PATH = ROOT / "data" / "online_retail.csv"
REPORT = ROOT / "data" / "compare_cleaning_report.txt"
COLUMNS = dict(order_col="InvoiceNo", customer_col="CustomerID", date_col="InvoiceDate",
               product_col="StockCode", quantity_col="Quantity", price_col="UnitPrice",
               total_col="line_total", drop_duplicates=True, cancel_prefix="C")
RFM_COLUMNS = dict(customer_col="CustomerID", order_col="InvoiceNo", date_col="InvoiceDate", total_col="line_total")
LABELS = {
    "rows": "Số dòng sạch", "customers": "Số khách", "orders": "Số đơn", "products": "Số mã sản phẩm",
    "revenue": "Tổng doanh thu", "max_line_total": "Thành tiền dòng lớn nhất",
    "product_code": "Mã dịch vụ", "row_count": "Số dòng gốc", "total_amount": "Tổng tiền gốc",
    "ly_do": "Lý do", "so_dong_bo": "Số dòng bỏ", "normalization": "Chuẩn hóa",
    "transform": "Biến đổi", "k": "Số cụm", "silhouette": "Silhouette", "inertia": "Quán tính",
    "smallest_cluster": "Cụm nhỏ nhất", "max_cluster_size": "Cụm lớn nhất", "n_customers": "Số khách",
    "customer_count": "Số khách", "percentage": "Tỉ lệ (%)", "R_mean": "R trung bình",
    "F_mean": "F trung bình", "M_mean": "M trung bình", "R_level": "Mức R", "F_level": "Mức F", "M_level": "Mức M",
    "Recency": "R (ngày)", "Frequency": "F (đơn)", "Monetary": "M (tiền)", "cluster": "Cụm",
    "model": "Mô hình", "accuracy_mean": "Accuracy TB", "accuracy_std": "Độ lệch chuẩn accuracy",
    "precision_mean": "Precision TB", "precision_std": "Độ lệch chuẩn precision",
    "recall_mean": "Recall TB", "recall_std": "Độ lệch chuẩn recall", "f1_mean": "F1 TB", "f1_std": "Độ lệch chuẩn F1",
    "pooled_accuracy": "Accuracy cộng dồn", "pooled_precision": "Precision cộng dồn",
    "pooled_recall": "Recall cộng dồn", "pooled_f1": "F1 cộng dồn",
    "folds_beating_baseline": "Fold thắng mốc số đông", "mean_accuracy": "Accuracy trung bình",
    "baseline_mean": "Accuracy mốc số đông", "diff": "Chênh lệch", "wins": "Fold thắng", "folds": "Số fold", "verdict": "Kết luận",
}
MODEL_NAMES = {"baseline": "Mốc số đông", "DecisionTree": "Cây quyết định", "RandomForest": "Rừng ngẫu nhiên", "KNN": "KNN"}


class Tee:
    """Ghi cùng nội dung ra màn hình và báo cáo UTF-8 trong project."""

    def __init__(self, console, report):
        """Giữ hai luồng do chương trình sở hữu, không tạo file ngoài project."""
        self.console, self.report = console, report

    def write(self, text):
        """Không biến đổi số liệu khi sao nội dung sang báo cáo."""
        self.console.write(text)
        self.report.write(text)
        return len(text)

    def flush(self):
        """Đẩy kết quả từng phần để vẫn đọc được khi phép tính kéo dài."""
        self.console.flush()
        self.report.flush()


def show(title, table):
    """In nhãn tiếng Việt và số liệu đủ độ chính xác để kiểm tra lại."""
    print(f"\n{title}", flush=True)
    if isinstance(table, pd.Series):
        table = table.to_frame("Giá trị")
    if table.empty:
        print("Không có dòng nào.", flush=True)
        return
    table = table.copy()
    if "model" in table:
        table["model"] = table["model"].replace(MODEL_NAMES)
    if "verdict" in table:
        table["verdict"] = table["verdict"].str.replace("baseline", "mốc số đông", regex=False)
    table = table.rename(columns=LABELS, index=LABELS)
    if table.index.name in LABELS:
        table.index.name = LABELS[table.index.name]
    print(table.to_string(float_format=lambda value: f"{value:.6f}", na_rep="Không áp dụng"), flush=True)


def overview(clean):
    """Tóm tắt cùng đại lượng cho A/B để thấy đối trừ ảnh hưởng đến đâu."""
    return dict(rows=len(clean), customers=clean.CustomerID.nunique(), orders=clean.InvoiceNo.nunique(),
                products=clean.StockCode.nunique(), revenue=clean.line_total.sum(), max_line_total=clean.line_total.max())


def main():
    """Đối chiếu theo cấu hình đã chốt, không tự chọn cách chuẩn hóa hay tham số."""
    print("BƯỚC 21C — SO SÁNH A/B/C; DỰ ĐOÁN DÙNG C KHÔNG ĐỐI TRỪ; SEED 42", flush=True)
    raw = read_orders(PATH)
    print(f"Nguồn tại chỗ: {len(raw)} dòng, {len(raw.columns)} cột. Không tải hay sửa dữ liệu nguồn.")
    codes = detect_service_codes(raw.StockCode)
    show("1. DANH SÁCH MÃ DỊCH VỤ THEO QUY TẮC KHÔNG CÓ CHỮ SỐ", service_code_summary(
        raw, product_col="StockCode", quantity_col="Quantity", price_col="UnitPrice", codes=codes))
    print("Mã có chữ số như 85123A và C2 không tự bị loại theo quy tắc này; danh sách trong giao diện vẫn chỉnh được.")
    a, stats_a = clean_orders(raw, **COLUMNS, exclude_products=[], net_cancellations=False)
    b, stats_b = clean_orders(raw, **COLUMNS, exclude_products=codes, net_cancellations=True)
    c, stats_c = clean_orders(raw, **COLUMNS, exclude_products=codes, net_cancellations=False)
    show("A: không đối trừ/không loại mã; B: đối trừ/loại mã; C: không đối trừ/loại mã", pd.DataFrame({"A": overview(a), "B": overview(b), "C": overview(c)}).T)
    show("Lý do bỏ dòng cấu hình A", stats_a)
    show("Lý do bỏ dòng cấu hình B", stats_b)
    show("Lý do bỏ dòng cấu hình C (dùng cho dự đoán)", stats_c)
    print("Đơn hủy được đếm trước số lượng không dương; dòng giảm một phần không phải dòng bị loại. Đối trừ chạy trước bỏ trùng, cùng khách/sản phẩm, ngày mua <= ngày hủy, giữ giá dòng mua.")
    info = stats_b.attrs["net_cancellations"]
    cancelled = raw.InvoiceNo.astype("string").str.startswith("C", na=False)
    with_customer = cancelled & raw.CustomerID.notna() & raw.CustomerID.astype("string").str.strip().ne("").fillna(False)
    denominator = int(with_customer.sum())
    print(f"\nSố dòng hủy gốc có mã khách: {denominator}; hủy hợp lệ sau loại mã/kiểm tra kiểu: {info['cancellation_rows']}.")
    print(f"Số dòng hủy khớp ít nhất một mua: {info['matched_cancellation_rows']}; tỉ lệ trên toàn bộ hủy có khách: {info['matched_cancellation_rows'] / denominator:.2%}.")
    print(f"Số dòng mua giảm một phần: {info['partially_reduced_purchase_rows']}; bị hủy hết: {info['fully_cancelled_purchase_rows']}.")
    print(f"Số lượng ghép được: {info['matched_quantity']:g}; chưa ghép được: {info['unmatched_quantity']:g}; dòng hủy không khớp: {info['unmatched_cancellation_rows']}.")
    vanished = sorted(set(c.CustomerID) - set(b.CustomerID))
    service_only = sorted(set(a.CustomerID) - set(c.CustomerID))
    print(f"Khách biến mất do mọi dòng mua còn hợp lệ sau loại mã bị hủy hết: {len(vanished)}; tối đa 10 mã: {', '.join(vanished[:10])}.")
    print(f"Khách chỉ còn mã dịch vụ nên bị loại riêng: {len(service_only)}; không gộp vào số khách mất vì hủy.")

    rfm_a = calculate_rfm(a, **RFM_COLUMNS)
    rfm_b = calculate_rfm(b, **RFM_COLUMNS)
    comparison = compare_rfm_normalizations(rfm_b, k_min=2, k_max=6, seed=42)
    comparison["transform"] = np.where(comparison.log_transform, "log1p", "none")
    show("2. BỐN TỔ HỢP TRÊN B — KHÔNG CHỌN PHƯƠNG PHÁP THEO KẾT QUẢ", comparison[[
        "normalization", "transform", "k", "silhouette", "inertia", "smallest_cluster", "n_customers",
    ]])
    for method in ("minmax", "zscore"):
        for transform in ("none", "log1p"):
            values, _ = normalize_rfm(rfm_b, method, transform=transform)
            for k in (2, 3, 4):
                labels, _, _, _ = kmeans(values, k, seed=42)
                sizes = pd.Series(np.bincount(labels, minlength=k), index=pd.Index(range(k), name="cluster"), name="Số khách")
                show(f"Kích thước từng cụm: {method}, biến đổi {transform}, k={k}", sizes)
                if k == 4 and ((method == "minmax" and transform == "none") or (method == "zscore" and transform == "log1p")):
                    show(f"3. ĐẶC ĐIỂM K=4, {method}/{transform}, THANG GỐC, MỐC TRUNG VỊ", summarize_clusters(
                        rfm_b.assign(cluster=labels), reference="median"))
    print("Các nhãn cao/thấp so trung bình cụm với trung vị toàn bộ khách; không xóa khách ngoại lệ. Inertia khác thang đo không so trực tiếp.")

    cutoff = default_cutoff(c, date_col="InvoiceDate", horizon_days=90)
    print(f"\n4. KIỂM TRA CHÉO: dùng chung ngày chốt {cutoff.date()}, 90 ngày, 5 fold, seed 42 và tham số mô hình cố định.")
    features = ["recency", "frequency", "monetary", "avg_order_value", "n_products", "tenure_days"]
    results = {}
    side_by_side = []
    for configuration, clean in (("A", a), ("B", b), ("C", c)):
        dataset = build_churn_dataset(clean, cutoff, **RFM_COLUMNS, product_col="StockCode", horizon_days=90)
        print(f"Cấu hình {configuration}: {len(dataset)} khách; {int(dataset.churn.sum())} rời bỏ ({dataset.churn.mean():.2%}).", flush=True)
        results[configuration] = cross_validate_models(
            dataset[features], dataset.churn, default_model_factories(42), n_splits=5, seed=42)
        current_summary = results[configuration][1].set_index("model")
        columns = {"accuracy_mean": "Accuracy TB", "accuracy_std": "Độ lệch chuẩn", "folds_beating_baseline": "Số fold hơn mốc số đông"}
        side_by_side.append(current_summary[list(columns)].rename(columns={
            name: f"{configuration}: {label}" for name, label in columns.items()}))
    show("SO SÁNH MÔ HÌNH A/B/C CẠNH NHAU (B chỉ để đối chiếu vì có rò rỉ)", pd.concat(side_by_side, axis=1).reset_index())
    print("Mỗi cấu hình chia phân tầng trên tập khách của chính nó; trong mỗi cấu hình, mọi mô hình dùng cùng các fold. Tập khách A/B/C khác nhau nên chênh lệch không chỉ do đặc trưng.")
    folds, summary = results["C"]
    show("CẤU HÌNH C: trung bình và độ lệch chuẩn mẫu từng mô hình", summary[["model"] + [
        f"{metric}_{stat}" for metric in ("accuracy", "precision", "recall", "f1") for stat in ("mean", "std")]])
    show("CẤU HÌNH C: ma trận nhầm lẫn và độ đo cộng dồn", summary[["model", "TP", "FP", "TN", "FN", "pooled_accuracy", "pooled_precision", "pooled_recall", "pooled_f1"]])
    show("CẤU HÌNH C: kết luận so với mốc số đông", compare_with_baseline({
        name: folds.loc[folds.model == name].sort_values("fold").accuracy.tolist()
        for name in ("baseline", "DecisionTree", "RandomForest", "KNN")
    }, baseline_name="baseline"))
    allocations = pd.DataFrame(info["allocations"])
    if not allocations.empty:
        crossing = (pd.to_datetime(allocations.purchase_date) < cutoff) & (pd.to_datetime(allocations.cancellation_date) >= cutoff)
        print(f"\nLưu ý kiểm chứng thời gian: {int(crossing.sum())} lượt ghép đã trừ vào mua trước cutoff bằng hủy từ cutoff trở đi, tổng {allocations.loc[crossing, 'quantity'].sum():g} đơn vị.")
        return_rows = allocations.loc[crossing, "cancellation_row"].astype(int)
        print(f"Tương ứng {return_rows.nunique()} dòng hủy và {raw.iloc[return_rows.unique()].InvoiceNo.nunique()} mã đơn hủy khác nhau; 736 là số lượt ghép, không phải số mã đơn hủy.")
        print("Cấu hình B chỉ là đối chứng có rò rỉ. Kết quả dự đoán chính dùng C: dòng hủy bị bỏ, đơn mua không bị sửa bởi các lần hủy trong tương lai.")

    print("\n5. ĐỐI CHIẾU TAY BỐN KHÁCH", flush=True)
    customer_text = raw.CustomerID.astype("string")
    for customer in ("12346", "16446", "17940", "13017"):
        original = raw.loc[customer_text == customer]
        print(f"\nKhách {customer}: gốc {len(original)} dòng; A {int(a.CustomerID.eq(customer).sum())} dòng; B {int(b.CustomerID.eq(customer).sum())} dòng.")
        show(f"Tối đa 25 dòng gốc khách {customer}", original.head(25))
        for name, rfm in (("A", rfm_a), ("B", rfm_b)):
            if customer in rfm.index:
                show(f"RFM {name}, ngày chốt {rfm.attrs['snapshot_date'].date()}", rfm.loc[[customer]])
            else:
                print(f"Cấu hình {name}: khách {customer} không còn trong dữ liệu sạch.")
    print("\nDự đoán dùng C, không đối trừ đơn hủy. Tổng quan/phân khúc/luật vẫn có thể dùng B. Danh sách mã loại và tổ hợp chuẩn hóa/log vẫn do người dùng quyết định; không chọn theo kết quả mô hình.")
    print("KẾT THÚC BƯỚC 21C; KHÔNG CHẠY STREAMLIT, KHÔNG LÀM BƯỚC 20.", flush=True)


if __name__ == "__main__":
    if not PATH.is_file():
        raise SystemExit("DỪNG: không có data/online_retail.csv; không tự tải dữ liệu.")
    with REPORT.open("w", encoding="utf-8") as report:
        with redirect_stdout(Tee(sys.stdout, report)):
            main()
