"""Đo bước 21A trên Online Retail tại chỗ; không thay đổi hay tối ưu thuật toán."""

from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.data import read_orders, clean_orders, data_quality_report
from src.stats import describe_numeric, detect_outliers_iqr
from src.rfm import calculate_rfm, normalize_rfm, choose_k, kmeans, summarize_clusters
from src.rules import build_baskets, apriori, association_rules, format_itemset
from src.churn import (
    build_churn_dataset, default_cutoff, cross_validate_models,
    default_model_factories, compare_with_baseline,
)

SEED = 42
LIMIT_SECONDS = 300
PATH = ROOT / "data" / "online_retail.csv"
CLEAN_COLUMNS = dict(
    order_col="InvoiceNo", customer_col="CustomerID", date_col="InvoiceDate",
    product_col="StockCode", quantity_col="Quantity", price_col="UnitPrice",
    total_col="line_total", cancel_prefix="C", drop_duplicates=True,
)
RFM_COLUMNS = dict(customer_col="CustomerID", order_col="InvoiceNo", date_col="InvoiceDate", total_col="line_total")
CHURN_COLUMNS = dict(**RFM_COLUMNS, product_col="StockCode")
FEATURES = ["recency", "frequency", "monetary", "avg_order_value", "n_products", "tenure_days"]
MODELS = ["baseline", "DecisionTree", "RandomForest", "KNN"]
MODEL_NAMES = {"baseline": "Mốc số đông", "DecisionTree": "Cây quyết định", "RandomForest": "Rừng ngẫu nhiên", "KNN": "KNN"}
LABELS = {
    "column": "Cột", "missing": "Số ô thiếu", "missing_ratio": "Tỉ lệ thiếu",
    "ly_do": "Lý do", "so_dong_bo": "Số dòng bỏ", "n": "Số giá trị",
    "mean": "Trung bình", "trimmed_mean": "Trung bình cắt ngọn", "median": "Trung vị",
    "std": "Độ lệch chuẩn mẫu", "min": "Nhỏ nhất", "max": "Lớn nhất",
    "p25": "Phân vị 25%", "p75": "Phân vị 75%", "range": "Khoảng biến thiên",
    "below": "Ngoại lệ thấp", "above": "Ngoại lệ cao", "total": "Tổng ngoại lệ",
    "ratio": "Tỉ lệ ngoại lệ", "lower_fence": "Cận dưới IQR", "upper_fence": "Cận trên IQR",
    "rows": "Số dòng", "orders": "Số đơn", "money": "Tổng tiền", "model": "Mô hình",
    "k": "Số cụm", "silhouette": "Điểm silhouette", "inertia": "Tổng bình phương khoảng cách",
    "customer_count": "Số khách", "percentage": "Tỉ lệ khách (%)",
    "R_mean": "R trung bình", "F_mean": "F trung bình", "M_mean": "M trung bình",
    "R_level": "Mức R", "F_level": "Mức F", "M_level": "Mức M",
    "antecedents": "Đã mua", "consequents": "Mua thêm", "support": "Tỉ lệ đơn mua chung",
    "confidence": "Tỉ lệ mua thêm", "lift": "Độ nâng", "rule_count": "Số đơn mua chung",
    "antecedent_count": "Số đơn có vế trái", "phase": "Giai đoạn", "scope": "Phạm vi",
    "customers": "Số khách", "seconds": "Thời gian (giây)", "estimate": "Ngoại suy (giây)",
    "status": "Trạng thái", "verdict": "Kết luận", "wins": "Số fold thắng", "folds": "Số fold",
    "mean_accuracy": "Accuracy trung bình", "baseline_mean": "Accuracy mốc", "diff": "Chênh lệch",
    "accuracy_mean": "Accuracy TB", "accuracy_std": "Accuracy lệch chuẩn",
    "precision_mean": "Precision TB", "precision_std": "Precision lệch chuẩn",
    "recall_mean": "Recall TB", "recall_std": "Recall lệch chuẩn",
    "f1_mean": "F1 TB", "f1_std": "F1 lệch chuẩn",
    "pooled_accuracy": "Accuracy cộng dồn", "pooled_precision": "Precision cộng dồn",
    "pooled_recall": "Recall cộng dồn", "pooled_f1": "F1 cộng dồn",
    "Recency": "R (ngày chưa mua)", "Frequency": "F (số đơn)", "Monetary": "M (tổng tiền)",
    "cluster": "Cụm", "CustomerID": "Mã khách", "StockCode": "Mã sản phẩm",
    "Description": "Tên sản phẩm", "InvoiceNo": "Mã đơn", "InvoiceDate": "Ngày mua",
    "Quantity": "Số lượng", "UnitPrice": "Đơn giá", "Country": "Quốc gia",
}
PHASES = [
    ("read", "Đọc CSV, chọn khách và làm sạch", 1),
    ("rfm", "Tính RFM", 1),
    ("choose_minmax", "Thử k=2–6, min-max", 2),
    ("choose_zscore", "Thử k=2–6, z-score", 2),
    ("kmeans", "K-Means k=4, min-max", 1),
    ("baskets", "Dựng giỏ theo Description", 1),
    ("apriori_0.01", "Apriori và sinh luật, support=0.01", 2),
    ("apriori_0.02", "Apriori và sinh luật, support=0.02", 2),
    ("churn", "Tạo đặc trưng và nhãn rời bỏ 90 ngày", 1),
] + [(f"cv_{name}", f"Kiểm tra chéo 5 fold: {MODEL_NAMES[name]}", 2 if name == "KNN" else 1.2)
     for name in MODELS]


def show(title, table):
    """In bảng tiếng Việt và giữ số gốc trong dữ liệu dùng phân tích."""
    print(f"\n{title}", flush=True)
    if isinstance(table, pd.Series):
        table = table.to_frame("Giá trị")
    if table.empty:
        print("Không có dòng nào.", flush=True)
        return
    table = table.copy()
    if "model" in table.columns:
        table["model"] = table["model"].replace(MODEL_NAMES)
    if "verdict" in table.columns:
        table["verdict"] = table["verdict"].str.replace("baseline", "mốc số đông", regex=False)
    table = table.rename(columns=LABELS, index=LABELS)
    if table.index.name in LABELS:
        table.index.name = LABELS[table.index.name]
    print(table.to_string(float_format=lambda value: f"{value:.6f}", na_rep="Không áp dụng"), flush=True)


def stage(context, key):
    """Gọi nguyên hàm hiện có, giữ kết quả để báo chất lượng mà không chạy lại."""
    out = context["out"]
    if key == "read":
        raw = read_orders(PATH)
        if context["ids"] is not None:
            raw = raw.loc[raw["CustomerID"].isin(context["ids"])].copy()
        return clean_orders(raw, **CLEAN_COLUMNS)
    clean = out["read"][0]
    if key == "rfm":
        return calculate_rfm(clean, **RFM_COLUMNS)
    if key.startswith("choose_"):
        normalized, _ = normalize_rfm(out["rfm"], method=key.removeprefix("choose_"))
        return choose_k(normalized, k_min=2, k_max=6, seed=SEED)
    if key == "kmeans":
        normalized, _ = normalize_rfm(out["rfm"], method="minmax")
        labels, _, inertia, iterations = kmeans(normalized, 4, seed=SEED)
        return summarize_clusters(out["rfm"].assign(cluster=labels)), inertia, iterations
    if key == "baskets":
        return build_baskets(clean, order_col="InvoiceNo", product_col="Description")
    if key.startswith("apriori_"):
        frequent = apriori(out["baskets"][0], min_support=float(key.split("_")[1]), max_len=3, max_items=300)
        rules = association_rules(frequent, min_confidence=0.3)
        print(f"  Tập phổ biến: {len(frequent)}; luật: {len(rules)}; confidence tối thiểu 0.3.", flush=True)
        return frequent, rules
    if key == "churn":
        cutoff = default_cutoff(clean, date_col="InvoiceDate", horizon_days=90)
        return build_churn_dataset(clean, cutoff, horizon_days=90, **CHURN_COLUMNS)
    if key.startswith("cv_"):
        dataset = out["churn"]
        name = key.removeprefix("cv_")
        return cross_validate_models(dataset[FEATURES], dataset["churn"],
                                     {name: default_model_factories(SEED)[name]}, n_splits=5, seed=SEED)
    raise ValueError("Giai đoạn đo không hợp lệ.")


def measure(context, key, label, times, estimate=np.nan):
    """Đo thời gian thực, không giảm cấu hình thuật toán để làm đẹp số đo."""
    print(f"\nĐang đo {context['scope']}: {label}...", flush=True)
    started = perf_counter()
    status = "Đã chạy"
    try:
        context["out"][key] = stage(context, key)
    except Exception as error:
        status = f"Lỗi thực thi: {error}"
    elapsed = perf_counter() - started
    actual = (context["out"]["read"][0]["CustomerID"].nunique()
              if "read" in context["out"] else context["customers"])
    times.append(dict(key=key, phase=label, scope=context["scope"], customers=actual,
                      seconds=elapsed, estimate=estimate, status=status))
    print(f"  {status}; {elapsed:.3f} giây; {actual} khách.", flush=True)


def best_scope(contexts, required):
    """Chọn toàn bộ hoặc mẫu lớn nhất có đủ kết quả, không trộn phạm vi mô hình."""
    for context in reversed(contexts):
        if all(key in context["out"] for key in required):
            return context
    return None


def quality_report(raw, contexts):
    """Báo chất lượng dữ liệu và kết quả, không tự loại ngoại lệ hay chọn tham số."""
    context = best_scope(contexts, ["read"])
    clean, stats = context["out"]["read"]
    print(f"\n1. KẾT QUẢ LÀM SẠCH — {context['scope']}", flush=True)
    print(f"Số dòng sạch: {len(clean)}; khách: {clean.CustomerID.nunique()}; đơn: {clean.InvoiceNo.nunique()}; sản phẩm theo mã: {clean.StockCode.nunique()}.")
    print(f"Ngày đầu: {clean.InvoiceDate.min()}; ngày cuối: {clean.InvoiceDate.max()}.")
    show("Lý do bỏ dòng (mỗi dòng chỉ tính một lần)", stats)
    print("Lọc theo thứ tự hàm hiện có: thiếu khách, ngày/số sai, số lượng không dương, đơn giá không dương, đơn hủy, dòng trùng. Đơn hủy âm có thể đã được tính ở số lượng không dương, nên không cộng lại.")
    print("\n2. THỐNG KÊ VÀ NGOẠI LỆ (chỉ nhận diện, không loại bỏ)", flush=True)
    for column in ("Quantity", "UnitPrice", "line_total"):
        show(f"Thống kê {column}", describe_numeric(clean[column]))
        show(f"Ngoại lệ IQR {column}", detect_outliers_iqr(clean[column]))
    spending = clean.groupby("CustomerID")["line_total"].sum()
    print(f"Tổng chi tiêu mỗi khách: trung bình {spending.mean():.6f}; trung vị {spending.median():.6f}; tỉ số {spending.mean() / spending.median():.3f}.")
    unusual = clean.loc[~clean.StockCode.str.fullmatch(r"[0-9]{5}", na=False)]
    unusual_table = unusual.groupby("StockCode").agg(rows=("InvoiceNo", "size"), money=("line_total", "sum"))
    show("10 mã không đúng dạng 5 chữ số, xếp theo số dòng; không loại bỏ", unusual_table.sort_values("rows", ascending=False).head(10))
    special = unusual_table.loc[unusual_table.index.isin(["POST", "D", "M", "BANK CHARGES"])]
    show("Đối chiếu thêm các mã dịch vụ/điều chỉnh có trong dữ liệu sạch", special)

    print("\n4. CHẤT LƯỢNG KẾT QUẢ", flush=True)
    popular = clean.groupby("Description").agg(orders=("InvoiceNo", "nunique"))
    show(f"10 sản phẩm bán chạy theo số đơn — {context['scope']}", popular.sort_values("orders", ascending=False).head(10))
    for support in (0.01, 0.02):
        key = f"apriori_{support}"
        chosen = best_scope(contexts, [key])
        if chosen is None:
            continue
        frequent, rules = chosen["out"][key]
        top = rules.loc[rules.rule_count >= 30].head(10).copy()
        for column in ("antecedents", "consequents"):
            top[column] = top[column].map(format_itemset)
        show(f"10 luật lift cao nhất, số đơn mua chung >=30, support {support} — {chosen['scope']}", top)
    chosen = best_scope(contexts, ["kmeans"])
    if chosen is not None:
        summary, inertia, iterations = chosen["out"]["kmeans"]
        show(f"Đặc điểm k=4 trên thang gốc — {chosen['scope']}", summary)
        print(f"Tổng bình phương khoảng cách: {inertia:.6f}; số vòng lần tốt nhất: {iterations}.")
    chosen = best_scope(contexts, ["choose_minmax", "choose_zscore"])
    if chosen is not None:
        left = chosen["out"]["choose_minmax"][0].set_index("k").add_suffix(" min-max")
        right = chosen["out"]["choose_zscore"][0].set_index("k").add_suffix(" z-score")
        comparison = left.join(right).rename(columns={
            "silhouette min-max": "Silhouette min-max", "inertia min-max": "Quán tính min-max",
            "silhouette z-score": "Silhouette z-score", "inertia z-score": "Quán tính z-score",
        })
        show(f"So sánh chuẩn hóa k=2–6 — {chosen['scope']}", comparison)
    chosen = best_scope(contexts, ["churn"])
    if chosen is not None:
        dataset = chosen["out"]["churn"]
        print(f"\nNhãn mặc định — {chosen['scope']}: chốt {dataset.attrs['cutoff'].date()}, kết thúc trước {dataset.attrs['window_end'].date()}; {len(dataset)} khách có lịch sử, {int(dataset.churn.sum())} rời bỏ ({dataset.churn.mean():.2%}).")
    chosen = best_scope(contexts, [f"cv_{name}" for name in MODELS])
    if chosen is not None:
        summaries = pd.concat([chosen["out"][f"cv_{name}"][1] for name in MODELS], ignore_index=True)
        accuracies = {name: chosen["out"][f"cv_{name}"][0].sort_values("fold").accuracy.tolist() for name in MODELS}
        conclusions = compare_with_baseline(accuracies, baseline_name="baseline")
        show(f"So sánh mô hình trên cùng 5 fold — {chosen['scope']}", summaries.drop(columns="folds_beating_baseline"))
        show("Kết luận từng mô hình bằng compare_with_baseline", conclusions)
        print("Các cấu hình mặc định được cố định trước; không dùng kết quả này chọn tham số hay ngày chốt.")

    print("\n5. ĐỐI CHIẾU BẰNG TAY", flush=True)
    chosen = best_scope(contexts, ["rfm", "read"])
    if chosen is None:
        return
    clean = chosen["out"]["read"][0]
    rfm = chosen["out"]["rfm"]
    raw_counts = raw.groupby("CustomerID").size()
    for desired in (1, 10):
        candidates = rfm.loc[rfm.Frequency == desired].copy()
        if candidates.empty:
            candidates = rfm.loc[rfm.Frequency.between(9, 11)].copy()
        if candidates.empty:
            print("Không có khách phù hợp để đối chiếu.")
            continue
        candidates["rows"] = raw_counts.reindex(candidates.index).fillna(0)
        customer = candidates.sort_values("rows", kind="stable").index[0]
        original = raw.loc[raw.CustomerID == customer]
        show(f"Khách {customer}: {len(original)} dòng gốc, hiện tối đa 20 dòng", original.head(20))
        show(f"RFM khách {customer}, chốt {rfm.attrs['snapshot_date'].date()} — {chosen['scope']}", rfm.loc[[customer]])
        print("Đối chiếu F bằng số InvoiceNo khác nhau sau làm sạch; M bằng tổng Quantity × UnitPrice của các dòng giữ lại; R dùng ngày mua cuối. Không tính lại các dòng hủy/không hợp lệ/trùng đã bỏ.")


def main():
    """Đo mẫu trước, ngoại suy rồi mới quyết định từng giai đoạn toàn bộ khách."""
    if not PATH.is_file():
        raise SystemExit("DỪNG: không có data/online_retail.csv; không tự tải dữ liệu.")
    print("BƯỚC 21A — ONLINE RETAIL UCI, BẢN KAGGLE CỦA TUNGUZ; SEED 42", flush=True)
    raw = read_orders(PATH)
    expected = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
    if len(raw) != 541909 or raw.columns.tolist() != expected:
        raise SystemExit("DỪNG: kích thước hoặc thứ tự 8 cột khác thông tin dữ liệu đã cung cấp.")
    missing, duplicate_count = data_quality_report(raw)
    print(f"\n0. TỔNG QUAN GỐC: {len(raw)} dòng, {len(raw.columns)} cột; dòng trùng hoàn toàn: {duplicate_count}.")
    show("Bảng thiếu theo cột", missing)
    quantity = pd.to_numeric(raw.Quantity, errors="coerce")
    price = pd.to_numeric(raw.UnitPrice, errors="coerce")
    cancelled = raw.InvoiceNo.astype("string").str.startswith("C", na=False)
    print(f"Số dòng đơn hủy: {int(cancelled.sum())}; số mã đơn hủy khác nhau: {raw.loc[cancelled, 'InvoiceNo'].nunique()}.")
    print(f"Số dòng số lượng âm nhưng không hủy: {int(((quantity < 0) & ~cancelled).sum())}; số dòng đơn giá bằng 0: {int((price == 0).sum())}.")
    # Chọn khách đã có ít nhất một giao dịch mua dương để mỗi mẫu đủ số khách.
    # Đây chỉ là chọn đối tượng đo; mọi dòng của khách, kể cả dòng lỗi, đều vào clean_orders.
    eligible = raw.loc[raw.CustomerID.notna() & (quantity > 0) & (price > 0) & ~cancelled, "CustomerID"].unique()
    selected = np.random.default_rng(SEED).permutation(np.sort(eligible))
    total_customers = len(selected)
    contexts, times = [], []
    print(f"\n3. ĐO HIỆU NĂNG: {total_customers} khách có giao dịch mua hợp lệ.")
    print("Mẫu lồng nhau 500/1000/2000 khách, lấy toàn bộ dòng của các khách được chọn; mỗi lần đọc vẫn quét toàn CSV. Đo bằng perf_counter, không khởi động Streamlit.")
    for size in (500, 1000, 2000):
        if size > total_customers:
            continue
        context = dict(ids=selected[:size], scope=f"Mẫu {size} khách", customers=size, out={})
        contexts.append(context)
        for key, label, _ in PHASES:
            measure(context, key, label, times)
    full = dict(ids=None, scope="Toàn bộ khách", customers=total_customers, out={})
    print("\nNgoại suy bảo thủ: lấy lớn nhất trong thời gian mẫu × (N/n)^p; p=1 cho đọc/làm sạch, RFM, K-Means, giỏ, nhãn; p=2 cho silhouette, Apriori và KNN; p=1.2 cho cây/rừng. Ngoại suy là ước lượng, không phải bảo đảm thời gian.")
    for key, label, power in PHASES:
        measurements = [row for row in times if row['key'] == key and row['status'] == "Đã chạy"]
        estimate = max((row["seconds"] * (total_customers / row["customers"]) ** power
                        for row in measurements), default=np.inf)
        if estimate < LIMIT_SECONDS and (key == "read" or "read" in full["out"]):
            measure(full, key, label, times, estimate)
        else:
            status = "Bỏ qua vì ngoại suy quá lâu" if estimate >= LIMIT_SECONDS else "Bỏ qua vì chưa có dữ liệu sạch toàn bộ"
            times.append(dict(key=key, phase=label, scope=full["scope"], customers=total_customers,
                              seconds=np.nan, estimate=estimate, status=status))
            print(f"{label}: {status}; ngoại suy {estimate:.3f} giây.", flush=True)
    contexts.append(full)
    table = pd.DataFrame(times)
    show("BẢNG THỜI GIAN THEO KÍCH THƯỚC MẪU", table.drop(columns="key"))
    projection = table.loc[table.scope == full["scope"], ["phase", "estimate", "seconds", "status"]]
    show("BẢNG NGOẠI SUY VÀ QUYẾT ĐỊNH TOÀN BỘ (ngưỡng dưới 300 giây)", projection)
    quality_report(raw, contexts)
    failures = table.loc[table.status.str.startswith("Lỗi")]
    show("LỖI THỰC THI GẶP KHI ĐO", failures.drop(columns="key"))
    print("\nCẦN CHỦ SHOP QUYẾT ĐỊNH: có giữ mã dịch vụ/điều chỉnh làm sản phẩm; có xử lý ngoại lệ giá/số lượng; chọn min-max hay z-score theo mục tiêu. Bước này chỉ báo cáo, không tự loại hay tối ưu.")
    print("KẾT THÚC BƯỚC 21A; KHÔNG CHẠY SERVER, KHÔNG LÀM BƯỚC 20.", flush=True)
    if not failures.empty:
        raise SystemExit("Có lỗi thực thi trong bảng trên; cần báo cáo rõ, không coi là chạy thành công toàn bộ.")


if __name__ == "__main__":
    main()
