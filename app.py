"""Giao diện chuẩn bị dữ liệu và phân khúc khách hàng theo RFM."""

from hashlib import sha256
from copy import deepcopy
from datetime import date, datetime
from io import BytesIO
from math import isfinite
from pathlib import Path
import unicodedata

import streamlit as st
import pandas as pd
from pandas.io.formats.style import Styler
import plotly.express as px
import plotly.graph_objects as go

from src.data import (
    clean_orders, data_quality_report, detect_service_codes, read_orders,
    service_code_summary, validate_columns,
)
from src.stats import (
    describe_numeric, detect_outliers_iqr, frequency_table, histogram_values, mode_of,
)
from src.rfm import (
    calculate_rfm, choose_k, compare_rfm_normalizations, kmeans, normalize_rfm, summarize_clusters,
)
from src.rules import (
    apriori, association_rules, build_baskets, format_itemset, rules_for_product,
)
from src.churn import (
    build_churn_dataset, default_cutoff, default_model_factories,
    cross_validate_models, compare_with_baseline, ranking_stability,
)
from src.ml import stratified_kfold_indices


# Hai mã không có chữ số này là sản phẩm thật, mặc định giữ lại để phân tích.
SERVICE_CODE_DEFAULT_EXCEPTIONS = frozenset({"DCGSSBOY", "DCGSSGIRL"})


def default_service_exclusions(values):
    """Gợi ý loại dịch vụ nhưng giữ hai sản phẩm thật; người dùng vẫn sửa được."""
    return [code for code in detect_service_codes(values) if code not in SERVICE_CODE_DEFAULT_EXCEPTIONS]


def display_copy(frame, date_columns=()):
    """Chỉ đổi bản sao hiển thị: bỏ attrs và giờ 0, giữ nguyên bảng dùng tính toán."""
    result = frame.copy()
    result.attrs = {}
    for column in result.columns:
        values = result[column]
        present = values.dropna()
        is_date = pd.api.types.is_datetime64_any_dtype(values) or (
            len(present) > 0 and present.map(lambda value: isinstance(value, (date, datetime))).all()
        )
        if not is_date and len(present):
            is_date = present.astype(str).str.match(r"^\d{4}-\d{2}-\d{2}(?:$|[ T])").any()
        if column not in date_columns and not is_date:
            continue
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
        result[column] = [
            ("—" if pd.isna(original) else str(original)) if pd.isna(value)
            else value.strftime("%Y-%m-%d %H:%M" if value != value.normalize() else "%Y-%m-%d")
            for original, value in zip(values, parsed)
        ]
    return result


def format_integer(value):
    """Thêm dấu hàng nghìn cho số đếm, giữ giá trị lỗi ở bảng gốc để kiểm tra."""
    if pd.isna(value):
        return "—"
    try:
        number = float(value)
    except (ValueError, TypeError):
        return str(value)
    if not isfinite(number):
        return str(value)
    return f"{number:,.0f}" if number.is_integer() else f"{number:,}"


def format_money(value):
    """Tiền luôn có hai số thập phân trên giao diện, không làm tròn dữ liệu gốc."""
    if pd.isna(value):
        return "—"
    try:
        return f"{float(value):,.2f}"
    except (ValueError, TypeError):
        return str(value)


def prepare_display(data, *, date_columns=(), integer_columns=(), identifier_columns=(), monetary_columns=()):
    """Giữ kiểu định dạng riêng của bảng, chỉ thống nhất ngày, số đếm và tiền trên bản sao."""
    if isinstance(data, Styler):
        styled = deepcopy(data)
        styled.data = display_copy(data.data, date_columns)
    else:
        styled = display_copy(data, date_columns).style
    frame = styled.data
    money_names = {"Monetary", "M_mean", "M trung bình", "M (tiền)", "Thành tiền", "Tổng tiền gốc"}
    formats = {}
    for column in frame.columns:
        if column in identifier_columns:
            continue
        if column in money_names or column in monetary_columns:
            formats[column] = format_money
        elif (column in integer_columns or pd.api.types.is_integer_dtype(frame[column])
              or str(column).startswith("Số ")
              or column in {"n", "missing", "iqr_total", "smallest_cluster", "min_cluster_size", "max_cluster_size", "n_customers"}):
            formats[column] = format_integer
    if formats:
        styled.format(formats, subset=list(formats), na_rep="—")
    return styled


def display_table(data, **kwargs):
    """Mọi bảng qua bản sao không attrs; ánh xạ cột vẫn do người dùng chọn."""
    mapping = st.session_state.get("column_mapping", {})
    options = st.session_state.get("cleaning_options", {})
    styled = prepare_display(
        data, date_columns=(mapping.get("date_col"),),
        integer_columns=(mapping.get("quantity_col"),),
        identifier_columns=tuple(mapping.get(role) for role in ("order_col", "customer_col", "product_col")),
        monetary_columns=(mapping.get("price_col"), options.get("total_col")),
    )
    return st.dataframe(styled, width="stretch", **kwargs)


def suggest_cluster_name(row):
    """Ưu tiên từng quy tắc R/F/M ba mức, không đặt tên theo số thứ tự cụm."""
    r, f, m = (row.get(f"{name}_level") for name in ("R", "F", "M"))
    if any(level not in ("thấp", "cao", "rất cao") for level in (r, f, m)):
        raise ValueError("Mức R, F, M phải là 'thấp', 'cao' hoặc 'rất cao'.")
    if r == "thấp" and "rất cao" in (f, m):
        return "Khách vàng"
    if r == "thấp" and f == m == "cao":
        return "Khách thường xuyên, mức chi vừa"
    if r == "thấp" and f == m == "thấp":
        return "Khách mới hoặc chi ít"
    if r == "rất cao" and f != "thấp" and m != "thấp":
        return "Khách giá trị cao lâu chưa quay lại"
    if r == "cao" and f != "thấp" and m != "thấp":
        return "Khách giá trị khá, đang xa dần"
    if r in ("cao", "rất cao") and f == m == "thấp":
        return "Khách ít mua lâu chưa quay lại"
    return "Khách nhóm trung gian"


def unique_cluster_names(summary, names=None):
    """Phân biệt tên trùng theo M trung bình; áp dụng cả tên gợi ý lẫn tên sửa tay.

    Hai cụm khác mức tiền dùng hậu tố chi ít/nhiều hơn. Khi có nhiều cụm hoặc
    bằng tiền, đánh số theo M, R, F tăng dần; không gắn tên kinh doanh với mã cụm.
    """
    bases = {cluster: str((names or {}).get(cluster, "")).strip() or suggest_cluster_name(row)
             for cluster, row in summary.iterrows()}
    used = set()
    reserved = set(bases.values())
    result = {}
    for base in dict.fromkeys(bases.values()):
        members = [cluster for cluster in summary.index if bases[cluster] == base]
        ordered = summary.loc[members].sort_values(["M_mean", "R_mean", "F_mean"], kind="stable")
        for position, cluster in enumerate(ordered.index, 1):
            candidate = base
            if len(members) == 2 and ordered.M_mean.nunique() == 2:
                candidate += " (chi ít hơn)" if position == 1 else " (chi nhiều hơn)"
            elif len(members) > 1:
                candidate += f" ({position})"
            suffix = 1
            original = candidate
            while candidate in used or (candidate != base and candidate in reserved):
                candidate = f"{original} ({suffix})"
                suffix += 1
            result[cluster] = candidate
            used.add(candidate)
    return result


def fold_accuracy_figure(by_fold):
    """Phân biệt mô hình bằng cả nét và điểm, kể cả khi accuracy trùng nhau."""
    chart = go.Figure()
    styles = [("dashdot", "circle-open", 12), ("solid", "circle", 11),
              ("dash", "diamond-open", 8), ("dot", "x", 7)]
    for index, (name, label) in enumerate(CHURN_MODEL_LABELS.items()):
        records = by_fold.loc[by_fold.model == name].sort_values("fold")
        dash, symbol, size = styles[index]
        chart.add_trace(go.Scatter(
            x=records.fold, y=records.accuracy, name=label, mode="lines+markers",
            line=dict(color="gray" if name == "baseline" else CLUSTER_COLORS[index - 1], dash=dash),
            marker=dict(symbol=symbol, size=size),
        ))
    chart.update_layout(title="Accuracy theo từng fold", xaxis_title="Fold kiểm tra", yaxis_title="Accuracy (tỉ lệ đoán đúng)")
    chart.update_xaxes(tickmode="linear", tick0=1, dtick=1)
    return chart


ROLES = {
    "order_col": ("Mã đơn", ("order_id", "InvoiceNo", "invoice_id", "ma_don", "ma_don_hang")),
    "customer_col": ("Mã khách", ("customer_id", "CustomerID", "ma_khach", "ma_khach_hang")),
    "date_col": ("Ngày mua", ("order_date", "InvoiceDate", "date", "ngay", "ngay_mua")),
    "product_col": ("Mã sản phẩm", ("product_id", "StockCode", "sku", "ma_san_pham")),
    "quantity_col": ("Số lượng", ("quantity", "qty", "so_luong")),
    "price_col": ("Đơn giá", ("unit_price", "UnitPrice", "price", "don_gia")),
}
RESULT_KEYS = (
    "clean_data", "cleaning_stats", "column_mapping", "cleaning_options",
    "source_name", "rows_before", "cleaning_signature", "raw_data",
)
# Màu gắn với mã cụm, không phụ thuộc thứ tự xuất hiện hay tên nhóm người dùng đặt.
CLUSTER_COLORS = {
    0: "#636EFA", 1: "#EF553B", 2: "#00CC96", 3: "#AB63FA",
    4: "#FFA15A", 5: "#19D3F3", 6: "#FF6692", 7: "#B6E880",
}


@st.cache_data(show_spinner=False, max_entries=3)
def load_data(content, file_type):
    """Cache theo nội dung file để không dùng nhầm dữ liệu khi file thay đổi."""
    return read_orders(BytesIO(content), file_type=file_type)


@st.cache_data(show_spinner=False, max_entries=3)
def cached_churn_data(raw, mapping, options):
    """Làm sạch riêng khi cần dự đoán, không dùng thông tin đối trừ hủy toàn kỳ."""
    prediction_options = dict(options, net_cancellations=False)
    clean, _ = clean_orders(raw, **mapping, **prediction_options)
    return clean


@st.cache_data(show_spinner=False, max_entries=5)
def cached_choose_k(normalized, k_max, seed=42, method="minmax", log_transform=False):
    """Cache gồm cả phương pháp để đổi chuẩn hóa luôn tạo lần so sánh mới."""
    return choose_k(normalized, k_min=2, k_max=k_max, seed=seed)


@st.cache_data(show_spinner=False, max_entries=5)
def cached_compare_rfm(rfm, k_max, seed=42):
    """Giữ bảng bốn tổ hợp để người dùng xem rồi tự quyết định, không chọn mặc định."""
    return compare_rfm_normalizations(rfm, k_max=k_max, seed=seed)


@st.cache_data(show_spinner=False, max_entries=3)
def cached_baskets(clean, order_col, product_col):
    """Giữ giỏ hàng để đổi ngưỡng không phải dựng lại ma trận đơn và sản phẩm."""
    return build_baskets(clean, order_col=order_col, product_col=product_col)


@st.cache_data(show_spinner=False, max_entries=5)
def cached_apriori(baskets, min_support, max_len, max_items=300):
    """Giữ tập phổ biến để đổi confidence không cần đếm support lại."""
    return apriori(baskets, min_support=min_support, max_len=max_len, max_items=max_items)


def clear_association_results():
    """Xóa luật cũ khi dữ liệu hoặc ngưỡng đổi để không gợi ý combo từ nguồn cũ."""
    for key in ("association_result", "association_signature", "association_product"):
        st.session_state.pop(key, None)


def clear_segmentation():
    """Xóa phân cụm và tên nhóm cũ khi đầu vào đổi để tránh gắn nhãn nhầm khách."""
    st.session_state.pop("segmentation_result", None)
    st.session_state.pop("segmentation_signature", None)
    for key in list(st.session_state):
        if key.startswith("cluster_name_"):
            st.session_state.pop(key, None)


def normalize_name(name):
    """Bỏ dấu và ký tự phân cách để gợi ý cột từ nhiều cách đặt tên."""
    normalized = unicodedata.normalize("NFD", str(name).lower().replace("đ", "d"))
    return "".join(char for char in normalized if char.isalnum())


def guess_column(columns, aliases):
    """Chỉ gợi ý khi tên khớp, tránh tự chọn cột không liên quan."""
    for alias in aliases:
        for index, column in enumerate(columns):
            if normalize_name(column) == normalize_name(alias):
                return index
    return None


def clear_clean_data():
    """Xóa kết quả cũ khi nguồn hoặc lựa chọn đổi để tránh dùng sai dữ liệu."""
    for key in RESULT_KEYS:
        st.session_state.pop(key, None)
    clear_segmentation()
    st.session_state.pop("rfm_snapshot_date", None)
    clear_association_results()
    st.session_state.pop("rules_product_column", None)
    clear_churn_results()


def clear_churn_results():
    """Xóa kết quả và điều khiển khi dữ liệu đổi để không dùng nhầm lịch sử khách."""
    for key in list(st.session_state):
        if key.startswith("churn_"):
            st.session_state.pop(key, None)


def render_overview():
    """Gọi thống kê trong src để người dùng hiểu dữ liệu trước khi khai thác."""
    st.divider()
    st.header("Tổng quan dữ liệu")
    if "clean_data" not in st.session_state or st.session_state["clean_data"].empty:
        st.info("Hãy chọn cột và bấm Làm sạch dữ liệu để xem tổng quan dữ liệu.")
        return
    clean = st.session_state["clean_data"]
    mapping = st.session_state["column_mapping"]
    total_col = st.session_state["cleaning_options"]["total_col"]
    st.subheader("Chất lượng dữ liệu gốc")
    quality, duplicates = data_quality_report(st.session_state["raw_data"])
    display_table(quality.rename(columns={
        "column": "Cột", "missing": "Số giá trị thiếu", "missing_ratio": "Tỉ lệ thiếu",
    }).style.format({"Tỉ lệ thiếu": "{:.2%}"}), hide_index=True)
    st.metric("Số dòng trùng hoàn toàn trong dữ liệu gốc", format_integer(duplicates))
    st.subheader("Thống kê mô tả")
    quantities = {
        "Số lượng": clean[mapping["quantity_col"]],
        "Đơn giá": clean[mapping["price_col"]],
        "Thành tiền mỗi dòng": clean[total_col],
    }
    descriptions = {}
    for label, values in quantities.items():
        description = describe_numeric(values)
        descriptions[label] = pd.concat([
            description, detect_outliers_iqr(values).add_prefix("iqr_"),
        ])
        if description["mean"] > 2 * description["median"]:
            st.info(f"{label}: trung bình bị kéo lên bởi giá trị lớn, nên đọc thêm trung vị để hiểu mức điển hình.")
    display_table(pd.DataFrame(descriptions).T.rename_axis("Đại lượng"))
    st.caption("n: số hợp lệ; missing: số thiếu; trimmed_mean: trung bình bỏ một giá trị mỗi đầu; std: độ lệch chuẩn mẫu; p25/p75: phân vị; iqr_total/ratio: số và tỉ lệ ngoại lệ.")
    st.caption("Ví dụ chi tiêu 60, 70, 10000: trung bình bị kéo lên bởi 10000, còn trung vị vẫn là 70.")
    try:
        rfm = calculate_rfm(
            clean, customer_col=mapping["customer_col"], order_col=mapping["order_col"],
            date_col=mapping["date_col"], total_col=total_col,
        )
        quantities.update({
            "Tổng chi tiêu mỗi khách": rfm["Monetary"],
            "Số đơn mỗi khách": rfm["Frequency"],
            "Số ngày từ lần mua cuối mỗi khách": rfm["Recency"],
        })
        st.caption(f"RFM tính đến ngày {rfm.attrs['snapshot_date'].date()} (ngày mua cuối cộng một ngày).")
    except ValueError as error:
        st.warning(str(error))
    measure = st.selectbox("Đại lượng histogram", list(quantities))
    log = st.checkbox("Thang log", value=False)
    values, removed = histogram_values(quantities[measure], log=log)
    if log:
        st.caption(f"Đang biểu diễn log10; đã loại {removed:,} giá trị nhỏ hơn hoặc bằng 0.")
    if len(values):
        st.plotly_chart(px.histogram(
            x=values, labels={"x": f"log10({measure})" if log else measure,
                              "y": "Số lần"}, title=f"Phân bố {measure}",
        ), width="stretch")
    else:
        st.info("Không có giá trị phù hợp để vẽ histogram.")
    st.subheader("Sản phẩm bán chạy")
    product_col = st.selectbox(
        "Cột sản phẩm trong tổng quan", list(clean.columns),
        index=list(clean.columns).index(mapping["product_col"]),
    )
    display_table(frequency_table(clean[product_col], top=10).rename(columns={
        "value": "Sản phẩm", "count": "Số lần", "percentage": "Phần trăm",
    }).style.format({"Phần trăm": "{:.2f}"}), hide_index=True)
    st.write(f"Sản phẩm xuất hiện nhiều nhất (mode): {mode_of(clean[product_col])}")
    st.caption("Số lần là số dòng sản phẩm xuất hiện, không phải tổng số lượng bán.")


def render_segmentation():
    """Hiển thị phân khúc từ dữ liệu sạch, giao việc tính toán cho các module src."""
    st.divider()
    st.header("Phân khúc khách hàng")
    if "clean_data" not in st.session_state or st.session_state["clean_data"].empty:
        clear_segmentation()
        st.info("Hãy quay lại phần chuẩn bị dữ liệu phía trên, chọn cột và bấm Làm sạch dữ liệu trước khi phân khúc khách hàng.")
        return
    clean = st.session_state["clean_data"]
    mapping = st.session_state["column_mapping"]
    options = st.session_state["cleaning_options"]
    rfm_columns = {
        "customer_col": mapping["customer_col"], "order_col": mapping["order_col"],
        "date_col": mapping["date_col"], "total_col": options["total_col"],
    }
    try:
        default_rfm = calculate_rfm(clean, **rfm_columns)
        default_date = default_rfm.attrs["snapshot_date"].date()
        cutoff = st.date_input(
            "Ngày chốt RFM", value=default_date, key="rfm_snapshot_date",
            help="Mặc định là ngày mua lớn nhất cộng một ngày. R là số ngày khách chưa quay lại tính đến ngày chốt.",
        )
        rfm = (default_rfm if cutoff == default_date
               else calculate_rfm(clean, snapshot_date=cutoff, **rfm_columns))
    except ValueError as error:
        clear_segmentation()
        st.error(str(error))
        return
    except Exception:
        clear_segmentation()
        st.error("Không tính được RFM. Hãy kiểm tra ngày chốt và dữ liệu đã làm sạch.")
        return

    st.subheader("20 khách đầu trong bảng RFM")
    st.caption("R: số ngày từ lần mua cuối; F: số đơn khác nhau; M: tổng thành tiền. Bảng này giữ thang dữ liệu gốc.")
    display_table(rfm.head(20))
    n_customers = len(rfm)
    if n_customers < 3:
        clear_segmentation()
        st.warning(f"Chỉ có {n_customers:,} khách. Cần ít nhất 3 khách để đánh giá và phân khúc; hãy bổ sung dữ liệu rồi làm sạch lại.")
        return
    st.subheader("So sánh bốn tổ hợp chuẩn hóa")
    k_max = min(6, n_customers - 1)
    try:
        with st.spinner("Đang so sánh min-max/z-score, có và không lấy log..."):
            four_methods = cached_compare_rfm(rfm, k_max, seed=42)
        comparison_display = four_methods.drop(columns=["min_cluster_size"]).replace({
            "normalization": {"minmax": "Min-max", "zscore": "Z-score"},
            "log_transform": {False: "Không log", True: "Log1p(R,F,M)"},
        }).rename(columns={
            "normalization": "Chuẩn hóa", "log_transform": "Biến đổi trước",
            "k": "Số cụm", "silhouette": "Silhouette", "inertia": "Inertia",
            "smallest_cluster": "Cụm nhỏ nhất", "max_cluster_size": "Cụm lớn nhất",
            "n_customers": "Số khách",
        })
        display_table(comparison_display.style.format({"Silhouette": "{:.4f}", "Inertia": "{:.4f}", "WSS": "{:.4f}", "BSS": "{:.4f}", "BSS/TSS": "{:.4f}"}), hide_index=True)
        st.caption("WSS (SSE) luôn giảm khi tăng k ở nghiệm tối ưu, nên không dùng riêng để chọn k; hãy tìm khuỷu của đường WSS (bài 5, slide 100). WSS và BSS khác cách chuẩn hóa không so sánh trực tiếp; chỉ so sánh tỉ lệ BSS/TSS. K-Means chạy hữu hạn có thể chưa đạt nghiệm tối ưu.")
        st.caption("Cụm nhỏ nhất bằng 0 nghĩa là có cụm rỗng. Log1p = ln(1+x), giữ giá trị 0 và mọi khách; không cắt ngoại lệ. Không so trực tiếp inertia giữa các thang đo khác nhau.")
    except ValueError as error:
        st.warning(str(error))
    normalization_names = {"minmax": "Min-max", "zscore": "Z-score"}
    method = st.selectbox(
        "Phương pháp chuẩn hóa", ["minmax", "zscore"],
        format_func=normalization_names.get, key="rfm_normalization_choice",
        index=0,
        on_change=clear_segmentation,
    )
    transform_names = {"none": "Không", "log1p": "log1p"}
    transform = st.selectbox(
        "Biến đổi trước khi chuẩn hóa", ["none", "log1p"],
        index=1,
        format_func=transform_names.get, on_change=clear_segmentation,
    )
    log_transform = transform == "log1p"
    st.caption("Min-max đưa mỗi cột về khoảng 0 đến 1 và nhạy với ngoại lệ; Z-score đưa mỗi cột về trung bình 0.")
    if method is None:
        clear_segmentation()
        st.info("Hãy chọn phương pháp chuẩn hóa để phân cụm; mặc định là Min-max.")
        return
    try:
        normalized, scaler_params = normalize_rfm(rfm, method=method, transform=transform)
    except ValueError as error:
        clear_segmentation()
        st.error(str(error))
        return

    st.subheader("So sánh số cụm")
    k_max = min(6, n_customers - 1)
    if k_max < 6:
        st.info(f"Có {n_customers:,} khách nên chỉ thử k từ 2 đến {k_max}; silhouette cần số cụm nhỏ hơn số khách.")
    try:
        with st.spinner("Đang so sánh silhouette và inertia..."):
            comparison, suggested = cached_choose_k(normalized, k_max, seed=42, method=method, log_transform=log_transform)
        display_table(comparison.rename(columns={
            "k": "Số cụm", "silhouette": "Silhouette", "inertia": "Quán tính",
            "smallest_cluster": "Cụm nhỏ nhất",
        }), hide_index=True)
        st.caption("WSS chính là inertia (SSE). WSS luôn giảm khi tăng k ở nghiệm tối ưu, nên tìm khuỷu thay vì dùng riêng WSS để chọn k (bài 5, slide 100). Không so trực tiếp WSS/BSS giữa các cách chuẩn hóa; chỉ so sánh BSS/TSS. K-Means chạy hữu hạn có thể chưa đạt nghiệm tối ưu.")
        figure = go.Figure()
        figure.add_trace(go.Scatter(
            x=comparison["k"], y=comparison["silhouette"],
            name="Silhouette", mode="lines+markers",
            line={"color": CLUSTER_COLORS[0]},
        ))
        figure.add_trace(go.Scatter(
            x=comparison["k"], y=comparison["inertia"],
            name="Inertia", mode="lines+markers", yaxis="y2",
            line={"color": CLUSTER_COLORS[1]},
        ))
        figure.update_layout(
            xaxis={"title": "Số cụm k", "dtick": 1},
            yaxis={"title": "Silhouette"},
            yaxis2={"title": "Inertia", "overlaying": "y", "side": "right", "showgrid": False},
            legend={"orientation": "h", "y": 1.15},
        )
        st.plotly_chart(figure, width="stretch")
        st.info(f"Silhouette cao nhất ở k = {suggested}")
        st.caption("Silhouette càng cao, các nhóm càng rõ. Inertia càng thấp, nhóm càng gọn; hai đường dùng hai trục tung khác nhau. Khi quá 3.000 khách, silhouette được ước lượng trên mẫu có seed cố định.")
    except ValueError as error:
        st.warning(str(error))
    except Exception:
        st.warning("Chưa so sánh được số cụm. Bạn vẫn có thể chọn k và thử phân cụm bên dưới.")

    k = st.number_input("Số cụm k", min_value=2, max_value=8, value=4, step=1)
    signature = (st.session_state["cleaning_signature"], cutoff.isoformat(), k, method, log_transform)
    if st.session_state.get("segmentation_signature") != signature:
        clear_segmentation()
    enough_customers = n_customers >= k
    if not enough_customers:
        st.warning(f"Có {n_customers:,} khách, ít hơn k = {k}. Hãy giảm số cụm hoặc bổ sung khách hàng.")
    if st.button("Phân cụm", disabled=not enough_customers, type="primary"):
        clear_segmentation()
        try:
            with st.spinner("Đang phân cụm khách hàng..."):
                labels, centroids, inertia, iterations = kmeans(normalized, k, seed=42)
                customers = rfm.assign(cluster=labels)
                summary = summarize_clusters(customers, reference="median")
            st.session_state["segmentation_result"] = {
                "customers": customers, "summary": summary,
                "centroids": centroids, "inertia": inertia, "iterations": iterations,
                "scaler_params": scaler_params, "normalization": method, "k": k, "seed": 42,
                "log_transform": log_transform,
                "snapshot_date": cutoff,
            }
            st.session_state["segmentation_signature"] = signature
        except ValueError as error:
            st.error(str(error))
            return
        except Exception:
            st.error("Không phân cụm được dữ liệu hiện tại. Hãy kiểm tra RFM hoặc chọn số cụm nhỏ hơn.")
            return

    result = st.session_state.get("segmentation_result")
    if result is None:
        st.info("Chọn số cụm và bấm Phân cụm để xem kết quả.")
        return
    st.subheader("Đặt tên nhóm")
    st.caption("Tên gợi ý dựa trên mức R/F/M so với trung vị toàn bộ khách, không dựa vào mã cụm. Bạn có thể sửa tên; đây là mô tả tham khảo, không phải kết luận kinh doanh.")
    suggested_names = unique_cluster_names(result["summary"])
    entered_names = {}
    for cluster in result["summary"].index:
        suggested_name = suggested_names[cluster]
        label = st.text_input(
            f"Tên nhóm cho cụm {cluster}", value=suggested_name,
            key=f"cluster_name_{cluster}",
        ).strip()
        entered_names[cluster] = label or suggested_name
    names = unique_cluster_names(result["summary"], entered_names)
    if names != entered_names:
        st.caption("Có tên nhập trùng nhau; bảng, biểu đồ và CSV dùng thêm hậu tố theo mức chi tiêu để phân biệt từng nhóm.")
    result["names"] = names
    summary = result["summary"].copy()
    smallest = int(summary["customer_count"].min())
    if smallest < 10 or smallest < 0.01 * n_customers or len(summary) < k:
        st.warning("Có cụm rất nhỏ, có thể là nhóm ngoại lệ; silhouette cao chưa chắc là phân khúc tốt.")
    summary["group_name"] = summary.index.map(names)
    summary["display_group"] = [f"{names[cluster]} (cụm {cluster})" for cluster in summary.index]
    cluster_color_map = {
        f"{names[cluster]} (cụm {cluster})": CLUSTER_COLORS[int(cluster)]
        for cluster in summary.index
    }
    cluster_order = summary["display_group"].tolist()
    if len(summary) < k:
        st.warning(f"Yêu cầu {k} cụm nhưng chỉ có {len(summary)} cụm có khách, có thể do RFM trùng nhau. Hãy cân nhắc giảm k.")
    st.subheader("Đặc điểm từng cụm")
    summary_labels = {
        "customer_count": "Số khách", "percentage": "Tỉ lệ (%)",
        "R_mean": "R trung bình", "F_mean": "F trung bình", "M_mean": "M trung bình",
        "R_level": "Mức R", "F_level": "Mức F", "M_level": "Mức M",
        "group_name": "Tên nhóm",
    }
    display_table(
        summary.drop(columns="display_group").rename_axis("Cụm").reset_index()
        .rename(columns=summary_labels).style.format({
            "R trung bình": "{:.1f}", "F trung bình": "{:.1f}",
            "M trung bình": "{:,.2f}", "Tỉ lệ (%)": "{:.1f}",
        }),
        hide_index=True,
    )
    st.caption("Trung bình RFM dùng thang gốc: 'thấp' là dưới trung vị; 'cao' là từ trung vị đến dưới 3 lần trung vị; 'rất cao' là từ 3 lần trung vị trở lên. Khi trung vị bằng 0: bằng 0 là cao, dương là rất cao. R rất cao biểu thị lâu chưa quay lại; không tự kết luận khách tốt hay xấu.")
    st.caption(f"Inertia trên RFM chuẩn hóa: {result['inertia']:.4f}; số vòng của lần chạy tốt nhất: {result['iterations']}.")
    st.plotly_chart(px.bar(
        summary, x="display_group", y="customer_count", color="display_group",
        color_discrete_map=cluster_color_map,
        category_orders={"display_group": cluster_order},
        labels={"display_group": "Nhóm", "customer_count": "Số khách"},
        title="Số khách mỗi cụm",
    ), width="stretch")

    customers = result["customers"].copy()
    customers["group_name"] = customers["cluster"].map(names)
    customer_table = customers.rename_axis("Mã khách").reset_index().rename(
        columns={"cluster": "Cụm", "group_name": "Tên nhóm"}
    )
    scatter_data = customer_table.assign(
        display_group=[f"{names[cluster]} (cụm {cluster})" for cluster in customer_table["Cụm"]]
    )
    st.plotly_chart(px.scatter(
        scatter_data, x="Monetary", y="Recency", color="display_group",
        color_discrete_map=cluster_color_map,
        category_orders={"display_group": cluster_order},
        hover_data={"Mã khách": True, "Frequency": ":,", "Tên nhóm": True, "Monetary": ":,.2f"},
        labels={"Monetary": "M - Tổng chi tiêu", "Recency": "R - Số ngày chưa mua", "display_group": "Nhóm"},
        title="Recency theo Monetary (thang dữ liệu gốc)",
    ), width="stretch")
    st.subheader("Khách hàng và nhãn cụm")
    display_table(customer_table.style.format({"Monetary": "{:,.2f}"}), hide_index=True)
    st.download_button(
        "Tải bảng khách hàng CSV", data=customer_table.to_csv(index=False).encode("utf-8-sig"),
        file_name="customer_segments.csv", mime="text/csv",
    )


def render_association():
    """Hiển thị luật và gợi ý mua kèm, chỉ gọi src cho phần khai thác dữ liệu."""
    st.divider()
    st.header("Luật kết hợp")
    if "clean_data" not in st.session_state or st.session_state["clean_data"].empty:
        clear_association_results()
        st.info("Hãy quay lại phần chuẩn bị dữ liệu, chọn cột và bấm Làm sạch dữ liệu trước khi tìm luật kết hợp.")
        return
    clean = st.session_state["clean_data"]
    mapping = st.session_state["column_mapping"]
    available = list(clean.columns)
    default_column = mapping["product_col"]
    for column in available:
        normalized = normalize_name(column)
        if "name" in normalized or "ten" in normalized:
            default_column = column
            break
    product_col = st.selectbox(
        "Cột dùng làm tên sản phẩm trong luật", available,
        index=available.index(default_column), key="rules_product_column",
    )
    min_support = st.slider("Ngưỡng support", 0.01, 0.5, 0.1, 0.01)
    min_confidence = st.slider("Ngưỡng confidence", 0.1, 1.0, 0.5, 0.05)
    max_len = st.slider("Độ dài tập sản phẩm tối đa", 2, 4, 3)
    max_items = 300
    signature = (
        st.session_state["cleaning_signature"], product_col,
        min_support, min_confidence, max_len, max_items,
    )
    if st.session_state.get("association_signature") != signature:
        clear_association_results()
    same_column = product_col == mapping["order_col"]
    if same_column:
        st.warning("Cột sản phẩm phải khác cột mã đơn. Hãy chọn lại cột tên hoặc mã sản phẩm.")
    if st.button("Tìm luật", disabled=same_column, type="primary"):
        clear_association_results()
        try:
            with st.spinner("Đang dựng giỏ hàng và tìm luật kết hợp..."):
                baskets, products = cached_baskets(clean, mapping["order_col"], product_col)
                if len(baskets) < 2:
                    st.error("Dữ liệu chỉ có một đơn hàng. Cần ít nhất 2 đơn để tìm gợi ý mua kèm; hãy bổ sung dữ liệu và làm sạch lại.")
                    return
                frequent = cached_apriori(baskets, min_support, max_len, max_items)
                rules = association_rules(frequent, min_confidence=min_confidence)
            st.session_state["association_result"] = {
                "rules": rules, "frequent_itemsets": frequent,
                "n_orders": len(baskets), "products": products,
                "product_col": product_col,
            }
            st.session_state["association_signature"] = signature
        except ValueError as error:
            st.error(str(error))
            return
        except Exception:
            st.error("Không tìm được luật từ dữ liệu hiện tại. Hãy kiểm tra cột mã đơn, tên sản phẩm và thử tăng ngưỡng support để giảm số tổ hợp.")
            return

    result = st.session_state.get("association_result")
    if result is None:
        st.info("Chọn cột sản phẩm, điều chỉnh các ngưỡng rồi bấm Tìm luật.")
        return
    orders_metric, products_metric = st.columns(2)
    orders_metric.metric("Số đơn", format_integer(result["n_orders"]))
    products_metric.metric("Số sản phẩm khác nhau", format_integer(len(result["products"])))
    if len(result["products"]) > max_items:
        st.info(f"Có hơn {max_items} sản phẩm. Apriori loại sản phẩm hiếm theo support, rồi chỉ giữ tối đa {max_items} sản phẩm bán chạy nhất theo số đơn để tìm combo.")
    st.caption("Support: tỉ lệ đơn có cả hai vế. Confidence: tỉ lệ mua thêm vế phải khi đã có đủ vế trái. Lift > 1 thể hiện liên hệ mua chung cao hơn mức thông thường, không chứng minh quan hệ nhân quả.")
    rules = result["rules"]
    if rules.empty:
        st.info("Chưa tìm được luật với các ngưỡng hiện tại. Hãy hạ support hoặc confidence rồi bấm Tìm luật lại; kiểm tra các đơn có chứa nhiều sản phẩm hay không.")
        return

    display = rules.copy()
    if (rules["rule_count"] < 5).any():
        st.warning("Có luật dựa trên rất ít đơn (dưới 5 đơn chứa cả hai vế), nên có thể chỉ là ngẫu nhiên.")
    display["antecedents"] = display["antecedents"].map(format_itemset)
    display["consequents"] = display["consequents"].map(format_itemset)
    display = display.rename(columns={
        "antecedents": "Vế trái", "consequents": "Vế phải",
        "rule_count": "Số đơn chứa cả hai vế", "antecedent_count": "Số đơn chứa vế trái",
    })
    st.subheader("Các luật mua chung")
    display_table(display.style.format({
        "support": "{:.3f}", "confidence": "{:.3f}", "lift": "{:.2f}",
    }), hide_index=True)
    st.download_button(
        "Tải luật kết hợp CSV", data=display.to_csv(index=False).encode("utf-8-sig"),
        file_name="association_rules.csv", mime="text/csv",
    )

    top = display.head(10).copy()
    top["Luật"] = top["Vế trái"] + " → " + top["Vế phải"]
    bars = px.bar(
        top, x="lift", y="Luật", orientation="h", title="10 luật có lift cao nhất",
        hover_data=["support", "confidence"],
    )
    bars.update_yaxes(categoryorder="array", categoryarray=top["Luật"].tolist(), autorange="reversed")
    st.plotly_chart(bars, width="stretch")
    rule_scatter = px.scatter(
        display, x="confidence", y="support", color="lift",
        hover_data=["Vế trái", "Vế phải"], title="Support theo confidence, màu thể hiện lift",
        labels={"confidence": "Confidence", "support": "Support", "lift": "Lift"},
    )
    rule_scatter.update_xaxes(range=[0, 1.05])
    st.plotly_chart(rule_scatter, width="stretch")

    st.subheader("Khách mua sản phẩm này thường mua kèm")
    product = st.selectbox(
        "Chọn một sản phẩm", result["products"], format_func=str, key="association_product",
    )
    suggestions = rules_for_product(rules, product)
    if suggestions.empty:
        st.info("Chưa có luật nào chứa sản phẩm này ở vế trái. Hãy thử sản phẩm khác hoặc hạ ngưỡng tìm luật.")
        return
    recommendation_table = suggestions[["antecedents", "consequents", "confidence", "lift"]].copy()
    recommendation_table["antecedents"] = recommendation_table["antecedents"].map(format_itemset)
    recommendation_table["consequents"] = recommendation_table["consequents"].map(format_itemset)
    recommendation_table = recommendation_table.rename(columns={
        "antecedents": "Đã mua đủ", "consequents": "Sản phẩm gợi ý",
    })
    display_table(recommendation_table.style.format({
        "confidence": "{:.3f}", "lift": "{:.2f}",
    }), hide_index=True)
    first = suggestions.iloc[0]
    st.write(
        f"Trong {first['confidence'] * 100:.1f}% đơn có đủ {format_itemset(first['antecedents'])} "
        f"thì có thêm {format_itemset(first['consequents'])}; tỉ lệ này bằng "
        f"{first['lift']:.2f} lần mức trung bình của toàn bộ đơn hàng."
    )
    st.caption("Luật có nhiều sản phẩm ở vế trái chỉ áp dụng khi đơn đã có đủ các sản phẩm đó, không chỉ riêng sản phẩm đang chọn.")


CHURN_MODEL_LABELS = {
    "baseline": "Baseline", "DecisionTree": "Cây quyết định",
    "RandomForest": "Rừng ngẫu nhiên", "KNN": "K láng giềng gần nhất",
}


def churn_comparison_table(by_fold, summary):
    """Chỉ định dạng bảng; kết luận và số fold thắng được tính trong module churn."""
    compared = compare_with_baseline({
        name: by_fold.loc[by_fold.model == name].sort_values("fold").accuracy.tolist()
        for name in CHURN_MODEL_LABELS
    }, baseline_name="baseline").set_index("model")
    display = summary.set_index("model").reindex(CHURN_MODEL_LABELS).copy()
    display["Số fold hơn baseline"] = [
        "—" if name == "baseline" else f"{compared.loc[name, 'wins']}/{compared.loc[name, 'folds']}"
        for name in display.index
    ]
    display["Kết luận"] = [
        "Mốc so sánh" if name == "baseline" else compared.loc[name, "verdict"]
        for name in display.index
    ]
    display.index = display.index.map(CHURN_MODEL_LABELS)
    return display[["accuracy_mean", "accuracy_std", "precision_mean", "recall_mean", "f1_mean",
                    "Số fold hơn baseline", "Kết luận"]].rename(columns={
        "accuracy_mean": "Accuracy trung bình theo fold", "accuracy_std": "Độ lệch chuẩn",
        "precision_mean": "Độ chính xác (Precision)", "recall_mean": "Độ bao phủ (Recall)",
        "f1_mean": "Điểm F1",
    }).rename_axis("Mô hình").reset_index()


def render_churn():
    """Điều phối dự đoán qua các hàm đã kiểm thử và giữ kết quả theo tham số."""
    st.divider()
    st.header("Dự đoán khách rời bỏ")
    if "raw_data" not in st.session_state or st.session_state["raw_data"].empty:
        clear_churn_results()
        st.info("Hãy chọn cột và bấm Làm sạch dữ liệu trước khi dự đoán khách rời bỏ.")
        return
    mapping = st.session_state["column_mapping"]
    source = (st.session_state["cleaning_signature"], "khong_doi_tru_huy")
    if st.session_state.get("churn_source") != source:
        clear_churn_results()
        st.session_state["churn_source"] = source
    st.caption("Dự đoán rời bỏ dùng dữ liệu chưa đối trừ đơn hủy, vì đối trừ dùng thông tin hủy đơn xảy ra sau ngày chốt. Dòng hủy chỉ bị bỏ, đơn mua vẫn tính.")
    if not st.checkbox("Mở phần dự đoán khách rời bỏ", key="churn_enabled"):
        return
    try:
        with st.spinner("Đang chuẩn bị dữ liệu riêng cho dự đoán..."):
            options = dict(st.session_state["cleaning_options"], net_cancellations=False)
            clean = cached_churn_data(st.session_state["raw_data"], mapping, options)
        if clean.empty:
            st.error("Không còn dòng hợp lệ trong bản dữ liệu riêng cho dự đoán. Hãy kiểm tra dữ liệu gốc và lựa chọn làm sạch.")
            return
    except Exception:
        st.error("Không tạo được bản dữ liệu riêng cho dự đoán rời bỏ. Hãy kiểm tra dữ liệu gốc và lựa chọn làm sạch, rồi thử lại.")
        return
    defaults = default_model_factories()
    try:
        initial_cutoff = default_cutoff(clean, date_col=mapping["date_col"])
    except ValueError as error:
        st.error(str(error))
        return
    with st.form("churn_parameters"):
        cutoff = st.date_input("Ngày chốt", value=initial_cutoff.date(), key="churn_cutoff")
        horizon = st.number_input("Số ngày quan sát sau ngày chốt", 7, 365, 90, key="churn_horizon")
        n_splits = st.number_input("Số fold", 3, 10, 5, key="churn_folds")
        seed = st.number_input("Seed (hạt giống ngẫu nhiên)", 0, 2147483647, 42, key="churn_seed")
        criterion = st.selectbox("Tiêu chí chia của cây", ["gini", "entropy"],
                                 format_func=lambda value: "Gini" if value == "gini" else "Entropy",
                                 key="churn_criterion")
        depth = st.number_input("Độ sâu tối đa của cây và rừng", 1, 20,
                                defaults["DecisionTree"]().max_depth, key="churn_depth")
        trees = st.number_input("Số cây của rừng (tối đa 100)", 1, 100,
                                defaults["RandomForest"]().n_estimators, key="churn_trees")
        k = st.number_input("Số láng giềng k của KNN", 1, 25, defaults["KNN"]().k, key="churn_k")
        run = st.form_submit_button("Chạy kiểm tra chéo", type="primary")
    cutoff = pd.Timestamp(cutoff)
    end = cutoff + pd.Timedelta(days=horizon)
    st.caption(
        f"Đặc trưng chỉ lấy từ đơn trước {cutoff:%d/%m/%Y}. Rời bỏ (lớp dương = 1) là "
        f"không mua trong {horizon} ngày từ {cutoff:%d/%m/%Y} đến {(end - pd.Timedelta(days=1)):%d/%m/%Y}; "
        "có mua trong khoảng này là ở lại (0)."
    )
    if end > clean[mapping["date_col"]].max().normalize() + pd.Timedelta(days=1):
        st.warning("Cửa sổ quan sát vượt quá ngày đơn cuối trong dữ liệu; nhãn rời bỏ có thể chỉ do dữ liệu hết. Hãy chọn ngày chốt sớm hơn hoặc bổ sung dữ liệu.")
    try:
        dataset = build_churn_dataset(
            clean, cutoff, **{role: mapping[role] for role in
                              ("customer_col", "order_col", "date_col", "product_col")},
            total_col=st.session_state["cleaning_options"]["total_col"], horizon_days=horizon,
        )
        y = dataset["churn"]
        X = dataset.drop(columns=[mapping["customer_col"], "churn"])
        count, departed = len(y), int(y.sum())
        for panel, label, value in zip(st.columns(4),
                ["Số khách", "Số khách rời bỏ", "Số khách ở lại", "Tỉ lệ rời bỏ"],
                [count, departed, count - departed, f"{departed / count:.1%}"]):
            panel.metric(label, value if isinstance(value, str) else format_integer(value))
        if count < 100:
            st.warning(f"Dữ liệu chỉ có {count:,} khách, kết quả dao động mạnh")
        if count > 3000:
            st.warning("Có trên 3,000 khách, kiểm tra chéo và kiểm tra nhiều seed có thể chạy chậm.")
        folds = stratified_kfold_indices(y, n_splits=n_splits, seed=seed)
        if min(len(test) for _, test in folds) < 20:
            st.warning("Có fold kiểm tra dưới 20 khách; độ đo có thể dao động mạnh.")
        if k > min(len(train) for train, _ in folds):
            st.error("k của KNN lớn hơn số khách train nhỏ nhất. Hãy giảm k.")
            return
    except ValueError as error:
        st.error(str(error))
        return
    signature = (source, str(cutoff), horizon, n_splits, seed, depth, trees, k, criterion)
    cache = st.session_state.setdefault("churn_results", {})
    if run and signature not in cache:
        try:
            with st.spinner("Đang kiểm tra chéo; Random Forest có thể mất vài chục giây..."):
                cache[signature] = cross_validate_models(
                    X, y, default_model_factories(seed, max_depth=depth, n_estimators=trees, k=k, criterion=criterion),
                    n_splits=n_splits, seed=seed,
                )
        except ValueError as error:
            st.error(str(error))
            return
        except Exception:
            st.error("Không thể kiểm tra chéo. Hãy kiểm tra dữ liệu và giảm độ sâu hoặc số cây.")
            return
    with st.expander("Cách đọc kết quả"):
        st.write(
            "Baseline luôn đoán lớp đa số trong tập train. Cần xem số fold hơn baseline và độ lệch chuẩn "
            "để biết kết quả có đều giữa các lần kiểm tra hay chỉ cao ở một fold. "
            "Khi lớp rời bỏ là đa số, baseline có recall bằng 1 nên F1 có thể cao; cần xem cả ma trận "
            "nhầm lẫn để biết có đoán được khách ở lại không. Dữ liệu càng ít thì kết quả càng dao động."
        )
    if signature not in cache:
        st.info("Xem tóm tắt dữ liệu rồi bấm Chạy kiểm tra chéo để so sánh mô hình.")
        return
    by_fold, summary = cache[signature]
    display = churn_comparison_table(by_fold, summary)
    display_table(display, hide_index=True)
    baseline_record = summary.set_index("model").loc["baseline"]
    if baseline_record.TP == 0 and baseline_record.FP == 0:
        st.caption("Baseline luôn đoán 'ở lại' nên không có dự đoán 'rời bỏ' nào; Precision, Recall, F1 của lớp rời bỏ lấy bằng 0 theo quy ước.")
    else:
        st.caption("Baseline đoán lớp số đông của từng tập train; khi lớp số đông là 'rời bỏ', Precision, Recall và F1 có thể khác 0.")
    if not display["Kết luận"].eq("Hơn baseline").any():
        st.warning("Chưa có mô hình nào hơn baseline một cách đáng tin; không nên dùng kết quả này để ra quyết định.")
    st.download_button("Tải bảng so sánh CSV", display.to_csv(index=False).encode("utf-8-sig"),
                       file_name="so_sanh_roi_bo.csv", mime="text/csv", key="churn_download")
    selected = st.selectbox("Mô hình xem ma trận nhầm lẫn", list(CHURN_MODEL_LABELS),
                            format_func=CHURN_MODEL_LABELS.get, key="churn_matrix_model")
    record = summary.set_index("model").loc[selected]
    matrix = pd.DataFrame([[record.TN, record.FP], [record.FN, record.TP]],
                          index=["Ở lại", "Rời bỏ"], columns=["Ở lại", "Rời bỏ"], dtype=int)
    display_table(matrix.rename_axis(index="Thực tế", columns="Dự đoán"))
    st.caption("Ma trận cộng dồn qua các fold, hàng là thực tế, cột là dự đoán; Rời bỏ là lớp dương. Accuracy cộng dồn có thể lệch nhẹ accuracy trung bình theo fold vì các fold có kích thước khác nhau.")
    chart = fold_accuracy_figure(by_fold)
    st.plotly_chart(chart, width="stretch")
    with st.expander("Kiểm tra độ ổn định theo seed"):
        with st.form("churn_stability_form"):
            n_seeds = st.number_input("Số seed liên tiếp cần kiểm tra", 3, 5, 3, key="churn_n_seeds")
            stability_run = st.form_submit_button("Chạy kiểm tra độ ổn định")
        stability_cache = st.session_state.setdefault("churn_stability_results", {})
        stability_key = (signature, n_seeds)
        if stability_run:
            try:
                with st.spinner("Đang kiểm tra nhiều seed; Random Forest có thể mất vài chục giây cho mỗi seed..."):
                    means = {}
                    for current_seed in range(seed, seed + n_seeds):
                        current_key = signature[:4] + (current_seed,) + signature[5:]
                        if current_key not in cache:
                            cache[current_key] = cross_validate_models(
                                X, y, default_model_factories(current_seed, max_depth=depth, n_estimators=trees, k=k, criterion=criterion),
                                n_splits=n_splits, seed=current_seed,
                            )
                        means[current_seed] = cache[current_key][1].set_index("model").accuracy_mean.to_dict()
                    stability_cache[stability_key] = ranking_stability(means, baseline_name="baseline")
            except ValueError as error:
                st.error(str(error))
            except Exception:
                st.error("Không thể kiểm tra độ ổn định. Hãy thử giảm số cây hoặc độ sâu.")
        if stability_key in stability_cache:
            table, best, consistent, spread = stability_cache[stability_key]
            shown = table.rename(columns=CHURN_MODEL_LABELS).rename_axis("Seed")
            shown["Mô hình tốt nhất"] = best.map(CHURN_MODEL_LABELS)
            display_table(shown)
            display_table(spread.rename_axis("Mô hình").reset_index().assign(
                model=lambda frame: frame["Mô hình"].map(CHURN_MODEL_LABELS)
            )[["model", "spread"]].rename(columns={"model": "Mô hình", "spread": "Khoảng dao động (spread)"}), hide_index=True)
            if not consistent:
                st.warning("Mô hình tốt nhất thay đổi khi đổi cách chia fold, nên không kết luận mô hình nào tốt nhất.")
            else:
                st.info("Mô hình đứng đầu giống nhau ở các seed đã kiểm tra; vẫn cần xem kết luận so với baseline.")


def main():
    """Điều phối giao diện, dùng module data cho toàn bộ xử lý dữ liệu."""
    st.set_page_config(page_title="Dữ liệu đơn hàng", layout="wide")
    st.title("Chuẩn bị dữ liệu đơn hàng")
    st.write("Tải dữ liệu, chọn cột tương ứng và kiểm tra kết quả làm sạch.")

    st.sidebar.header("Nguồn dữ liệu")
    uploaded = st.sidebar.file_uploader("Tải file CSV hoặc Excel (.xlsx)", type=["csv", "xlsx"])
    use_sample = st.sidebar.checkbox("Dùng dữ liệu mẫu")
    if use_sample:
        data_directory = Path(__file__).resolve().parent / "data"
        samples = {"sample_orders.csv": "Mẫu nhỏ (40 khách) — sample_orders.csv"}
        if (data_directory / "online_retail_sample.csv").is_file():
            samples["online_retail_sample.csv"] = "Mẫu dữ liệu thật rút gọn — online_retail_sample.csv"
        sample_name = st.sidebar.selectbox(
            "Chọn file mẫu", list(samples), format_func=samples.get, key="sample_file",
        )
        st.sidebar.caption("Đang dùng file mẫu đã chọn. Bỏ chọn Dùng dữ liệu mẫu để dùng file tải lên.")
        path = data_directory / sample_name
        try:
            content = path.read_bytes()
        except OSError:
            clear_clean_data()
            st.error("Không đọc được file mẫu đã chọn. Hãy kiểm tra file có tồn tại và được phép đọc.")
            return
        source_name, file_type = sample_name, "csv"
    elif uploaded is not None:
        content = uploaded.getvalue()
        source_name = uploaded.name
        file_type = Path(source_name).suffix.lower().lstrip(".")
    else:
        clear_clean_data()
        st.info("Hãy tải file CSV/Excel hoặc chọn dùng file mẫu ở thanh bên.")
        return

    source_signature = (source_name, sha256(content).hexdigest())
    if st.session_state.get("input_signature") != source_signature:
        clear_clean_data()
        for role in ROLES:
            st.session_state.pop(f"select_{role}", None)
        st.session_state["input_signature"] = source_signature
    try:
        with st.spinner("Đang đọc dữ liệu..."):
            data = load_data(content, file_type)
    except Exception:
        clear_clean_data()
        st.error("Không đọc được file. Hãy dùng CSV mã hóa UTF-8 hoặc Excel .xlsx hợp lệ, không có mật khẩu; kiểm tra file không rỗng, không hỏng và đúng phần mở rộng.")
        return

    st.caption(f"Nguồn: {source_name}")
    st.subheader("20 dòng đầu của dữ liệu gốc")
    display_table(data.head(20), hide_index=True)
    if data.empty:
        clear_clean_data()
        st.warning("File không có dòng dữ liệu. Hãy chọn file có đơn hàng.")
        return

    st.subheader("Chọn cột dữ liệu")
    st.caption("Tên cột được gợi ý nếu nhận diện được. Bạn có thể đổi từng lựa chọn; mỗi vai trò cần một cột riêng.")
    available = list(data.columns)
    mapping = {}
    panels = st.columns(2)
    for index, (role, (label, aliases)) in enumerate(ROLES.items()):
        with panels[index % 2]:
            mapping[role] = st.selectbox(
                label, available, index=guess_column(available, aliases),
                placeholder="Chọn cột tương ứng", key=f"select_{role}",
            )
    cancel_prefix = st.text_input(
        "Tiền tố mã đơn hủy", value="C",
        help="Phân biệt chữ hoa/thường. Để trống nếu không muốn lọc theo tiền tố.",
    )
    total_col = st.text_input("Tên cột thành tiền mới", value="line_total")
    drop_duplicates = st.checkbox("Bỏ dòng trùng hoàn toàn", value=True)
    net_cancellations = st.checkbox("Trừ các đơn hủy khỏi đơn mua trước đó", value=True)
    st.caption("Đối trừ từ lần mua gần nhất đi ngược lại, cùng khách và sản phẩm, không ghép theo đơn giá; giữ giá dòng mua. Đối trừ trước bỏ trùng. Dòng hủy không ghép được vẫn bị loại.")
    product_col = mapping.get("product_col")
    detected_codes = default_service_exclusions(data[product_col]) if product_col in data.columns else []
    service_options = sorted(set(detected_codes) | (
        set(data[product_col].dropna().astype(str).str.strip()) if product_col in data.columns else set()
    ))
    service_source = (source_signature, product_col)
    if st.session_state.get("service_selection_source") != service_source:
        st.session_state.pop("excluded_products_widget", None)
        st.session_state["service_selection_source"] = service_source
    excluded_codes = tuple(st.multiselect(
        "Loại mã dịch vụ hoặc điều chỉnh", service_options, default=detected_codes,
        key="excluded_products_widget",
    ))
    st.caption("Mặc định gợi ý mã không có chữ số như POST, M, D, nhưng giữ DCGSSBOY và DCGSSGIRL vì là sản phẩm thật; 85123A và C2 không tự bị loại. Có thể thêm hoặc bỏ mã. Dòng bị loại không đi vào tổng quan, RFM, luật hay dữ liệu rời bỏ.")
    if all(mapping.get(role) in data.columns for role in ("product_col", "quantity_col", "price_col")):
        service_table = service_code_summary(
            data, product_col=product_col, quantity_col=mapping["quantity_col"],
            price_col=mapping["price_col"], codes=excluded_codes,
        )
        if not service_table.empty:
            display_table(service_table.rename(columns={
                "product_code": "Mã được liệt kê", "row_count": "Số dòng gốc", "total_amount": "Tổng tiền gốc",
            }).style.format({"Tổng tiền gốc": "{:,.2f}"}), hide_index=True)
    signature = (source_signature, tuple(mapping.items()), cancel_prefix, total_col, drop_duplicates, excluded_codes, net_cancellations)
    if st.session_state.get("cleaning_signature") != signature:
        clear_clean_data()

    valid = True
    missing_roles = [ROLES[role][0] for role, column in mapping.items() if column is None]
    if missing_roles:
        st.warning("Chưa chọn đủ cột: " + ", ".join(missing_roles) + ". Nếu file thiếu cột, hãy bổ sung rồi tải lại.")
        valid = False
    else:
        try:
            validate_columns(data, **mapping)
        except ValueError as error:
            st.error(str(error))
            valid = False
    if not total_col.strip():
        st.error("Hãy nhập tên cột thành tiền.")
        valid = False
    elif total_col in data.columns:
        st.error("Tên cột thành tiền đã tồn tại. Hãy nhập tên khác để giữ nguyên dữ liệu gốc.")
        valid = False

    if st.button("Làm sạch dữ liệu", disabled=not valid, type="primary"):
        try:
            with st.spinner("Đang làm sạch dữ liệu..."):
                clean, stats = clean_orders(
                    data, **mapping, cancel_prefix=cancel_prefix, total_col=total_col,
                    drop_duplicates=drop_duplicates,
                    exclude_products=excluded_codes, net_cancellations=net_cancellations,
                )
        except Exception:
            clear_clean_data()
            st.error("Không thể làm sạch với lựa chọn hiện tại. Hãy kiểm tra lại cột ngày, số lượng, đơn giá và nội dung file.")
            return
        st.session_state.update({
            "clean_data": clean, "cleaning_stats": stats,
            "column_mapping": mapping.copy(),
            "cleaning_options": {"cancel_prefix": cancel_prefix, "total_col": total_col,
                                 "drop_duplicates": drop_duplicates, "exclude_products": excluded_codes,
                                 "net_cancellations": net_cancellations},
            "raw_data": data,
            "source_name": source_name, "rows_before": len(data),
            "cleaning_signature": signature,
        })
        clear_segmentation()
        clear_association_results()
        clear_churn_results()
        st.session_state.pop("rules_product_column", None)

    if "clean_data" in st.session_state:
        clean = st.session_state["clean_data"]
        stats = st.session_state["cleaning_stats"]
        st.subheader("Kết quả làm sạch")
        before, after = st.columns(2)
        before.metric("Số dòng trước", format_integer(st.session_state["rows_before"]))
        after.metric("Số dòng sau", format_integer(len(clean)))
        st.write("Số dòng đã bỏ theo từng lý do")
        st.caption("Mỗi dòng chỉ được đếm ở lý do đầu tiên gặp, theo thứ tự trong bảng.")
        display_table(stats.rename(columns={"ly_do": "Lý do", "so_dong_bo": "Số dòng đã bỏ"}), hide_index=True)
        net_info = stats.attrs.get("net_cancellations", {})
        if net_info.get("enabled"):
            st.caption(
                f"Có {net_info['matched_cancellation_rows']:,} dòng hủy khớp được mua; "
                f"{net_info['partially_reduced_purchase_rows']:,} dòng mua chỉ giảm một phần; "
                f"{net_info['unmatched_quantity']:g} đơn vị hủy không ghép được. "
                "Dòng giảm một phần không tính là dòng bị loại."
            )
        invalid_dates = int(stats.loc[stats["ly_do"] == "Ngày không hợp lệ", "so_dong_bo"].sum())
        if invalid_dates:
            st.warning(f"Đã bỏ {invalid_dates:,} dòng có ngày sai hoặc thiếu. Hãy kiểm tra cột ngày đã chọn và định dạng ngày trong file.")
        if clean.empty:
            st.warning("Không còn dòng hợp lệ sau làm sạch. Hãy kiểm tra dữ liệu gốc và các cột đã chọn.")
        else:
            st.success("Đã lưu dữ liệu sạch để dùng cho các bước tiếp theo.")
        st.write("20 dòng đầu của dữ liệu sạch")
        display_table(clean.head(20), hide_index=True)


if __name__ == "__main__":
    try:
        main()
        render_overview()
        render_segmentation()
        render_association()
        render_churn()
    except Exception:
        clear_clean_data()
        st.error("Không thể hiển thị dữ liệu hiện tại. Hãy kiểm tra file và các cột đã chọn, sau đó tải lại.")
