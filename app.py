"""Giao diện chuẩn bị dữ liệu và phân khúc khách hàng theo RFM."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import unicodedata

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from src.data import clean_orders, read_orders, validate_columns
from src.ml import fit_zscore, transform_zscore
from src.rfm import calculate_rfm, choose_k, kmeans, summarize_clusters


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
    "source_name", "rows_before", "cleaning_signature",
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


@st.cache_data(show_spinner=False, max_entries=5)
def cached_choose_k(normalized, k_max, seed=42):
    """Giữ kết quả thử k để đổi tên nhóm không phải chạy lại nhiều mô hình."""
    return choose_k(normalized, k_min=2, k_max=k_max, seed=seed)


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
    st.dataframe(rfm.head(20))
    n_customers = len(rfm)
    if n_customers < 3:
        clear_segmentation()
        st.warning(f"Chỉ có {n_customers} khách. Cần ít nhất 3 khách để đánh giá và phân khúc; hãy bổ sung dữ liệu rồi làm sạch lại.")
        return
    try:
        values = rfm[["Recency", "Frequency", "Monetary"]].to_numpy()
        mean, std = fit_zscore(values)
        normalized = transform_zscore(values, mean, std)
    except ValueError as error:
        clear_segmentation()
        st.error(str(error))
        return

    st.subheader("So sánh số cụm")
    k_max = min(6, n_customers - 1)
    if k_max < 6:
        st.info(f"Có {n_customers} khách nên chỉ thử k từ 2 đến {k_max}; silhouette cần số cụm nhỏ hơn số khách.")
    try:
        with st.spinner("Đang so sánh silhouette và inertia..."):
            comparison, suggested = cached_choose_k(normalized, k_max, seed=42)
        st.dataframe(comparison, hide_index=True)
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
        st.plotly_chart(figure, use_container_width=True)
        st.info(f"Silhouette cao nhất ở k = {suggested}")
        st.caption("Silhouette càng cao, các nhóm càng rõ. Inertia càng thấp, nhóm càng gọn; hai đường dùng hai trục tung khác nhau. Khi quá 3.000 khách, silhouette được ước lượng trên mẫu có seed cố định.")
    except ValueError as error:
        st.warning(str(error))
    except Exception:
        st.warning("Chưa so sánh được số cụm. Bạn vẫn có thể chọn k và thử phân cụm bên dưới.")

    k = st.number_input("Số cụm k", min_value=2, max_value=8, value=3, step=1)
    signature = (st.session_state["cleaning_signature"], cutoff.isoformat(), k)
    if st.session_state.get("segmentation_signature") != signature:
        clear_segmentation()
    enough_customers = n_customers >= k
    if not enough_customers:
        st.warning(f"Có {n_customers} khách, ít hơn k = {k}. Hãy giảm số cụm hoặc bổ sung khách hàng.")
    if st.button("Phân cụm", disabled=not enough_customers, type="primary"):
        clear_segmentation()
        try:
            with st.spinner("Đang phân cụm khách hàng..."):
                labels, centroids, inertia, iterations = kmeans(normalized, k, seed=42)
                customers = rfm.assign(cluster=labels)
                summary = summarize_clusters(customers)
            st.session_state["segmentation_result"] = {
                "customers": customers, "summary": summary,
                "centroids": centroids, "inertia": inertia, "iterations": iterations,
                "mean": mean, "std": std, "k": k, "seed": 42,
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
    st.caption("Bạn tự đặt tên dựa trên đặc điểm RFM. Mã cụm vẫn được giữ để phân biệt khi tên trùng nhau.")
    names = {}
    for cluster in result["summary"].index:
        label = st.text_input(
            f"Tên nhóm cho cụm {cluster}", value=f"Nhóm {cluster}",
            key=f"cluster_name_{cluster}",
        ).strip()
        names[cluster] = label or f"Nhóm {cluster}"
    result["names"] = names
    summary = result["summary"].copy()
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
    st.caption("Trung bình RFM dùng thang gốc. 'cao' nghĩa là lớn hơn hoặc bằng trung bình toàn bộ khách, còn lại là 'thấp'. R cao nghĩa là khách lâu chưa quay lại; các mô tả này không tự kết luận khách tốt hay xấu.")
    summary_labels = {
        "customer_count": "Số khách", "percentage": "Tỉ lệ (%)",
        "R_mean": "R trung bình", "F_mean": "F trung bình", "M_mean": "M trung bình",
        "R_level": "Mức R", "F_level": "Mức F", "M_level": "Mức M",
        "group_name": "Tên nhóm",
    }
    st.dataframe(
        summary.drop(columns="display_group").rename_axis("Cụm").reset_index()
        .rename(columns=summary_labels).style.format({
            "R trung bình": "{:.1f}", "F trung bình": "{:.1f}",
            "M trung bình": "{:,.0f}", "Tỉ lệ (%)": "{:.1f}",
        }),
        hide_index=True,
    )
    st.caption(f"Inertia trên RFM chuẩn hóa: {result['inertia']:.4f}; số vòng của lần chạy tốt nhất: {result['iterations']}.")
    st.plotly_chart(px.bar(
        summary, x="display_group", y="customer_count", color="display_group",
        color_discrete_map=cluster_color_map,
        category_orders={"display_group": cluster_order},
        labels={"display_group": "Nhóm", "customer_count": "Số khách"},
        title="Số khách mỗi cụm",
    ), use_container_width=True)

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
        hover_data=["Mã khách", "Frequency", "Tên nhóm"],
        labels={"Monetary": "M - Tổng chi tiêu", "Recency": "R - Số ngày chưa mua", "display_group": "Nhóm"},
        title="Recency theo Monetary (thang dữ liệu gốc)",
    ), use_container_width=True)
    st.subheader("Khách hàng và nhãn cụm")
    st.dataframe(customer_table.style.format({"Monetary": "{:,.0f}"}), hide_index=True)
    st.download_button(
        "Tải bảng khách hàng CSV", data=customer_table.to_csv(index=False).encode("utf-8-sig"),
        file_name="customer_segments.csv", mime="text/csv",
    )


def main():
    """Điều phối giao diện, dùng module data cho toàn bộ xử lý dữ liệu."""
    st.set_page_config(page_title="Dữ liệu đơn hàng", layout="wide")
    st.title("Chuẩn bị dữ liệu đơn hàng")
    st.write("Tải dữ liệu, chọn cột tương ứng và kiểm tra kết quả làm sạch.")

    st.sidebar.header("Nguồn dữ liệu")
    uploaded = st.sidebar.file_uploader("Tải file CSV hoặc Excel (.xlsx)", type=["csv", "xlsx"])
    use_sample = st.sidebar.checkbox("Dùng file mẫu data/sample_orders.csv")
    if use_sample:
        st.sidebar.caption("Đang dùng file mẫu. Bỏ chọn để dùng file tải lên.")
        path = Path(__file__).resolve().parent / "data" / "sample_orders.csv"
        try:
            content = path.read_bytes()
        except OSError:
            clear_clean_data()
            st.error("Không đọc được file mẫu. Hãy kiểm tra data/sample_orders.csv có tồn tại và được phép đọc.")
            return
        source_name, file_type = "sample_orders.csv", "csv"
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
    st.dataframe(data.head(20), hide_index=True)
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
    signature = (source_signature, tuple(mapping.items()), cancel_prefix, total_col)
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
                )
        except Exception:
            clear_clean_data()
            st.error("Không thể làm sạch với lựa chọn hiện tại. Hãy kiểm tra lại cột ngày, số lượng, đơn giá và nội dung file.")
            return
        st.session_state.update({
            "clean_data": clean, "cleaning_stats": stats,
            "column_mapping": mapping.copy(),
            "cleaning_options": {"cancel_prefix": cancel_prefix, "total_col": total_col},
            "source_name": source_name, "rows_before": len(data),
            "cleaning_signature": signature,
        })
        clear_segmentation()

    if "clean_data" in st.session_state:
        clean = st.session_state["clean_data"]
        stats = st.session_state["cleaning_stats"]
        st.subheader("Kết quả làm sạch")
        before, after = st.columns(2)
        before.metric("Số dòng trước", st.session_state["rows_before"])
        after.metric("Số dòng sau", len(clean))
        st.write("Số dòng đã bỏ theo từng lý do")
        st.caption("Mỗi dòng chỉ được đếm ở lý do đầu tiên gặp, theo thứ tự trong bảng.")
        st.dataframe(stats.rename(columns={"ly_do": "Lý do", "so_dong_bo": "Số dòng đã bỏ"}), hide_index=True)
        invalid_dates = int(stats.loc[stats["ly_do"] == "Ngày không hợp lệ", "so_dong_bo"].sum())
        if invalid_dates:
            st.warning(f"Đã bỏ {invalid_dates} dòng có ngày sai hoặc thiếu. Hãy kiểm tra cột ngày đã chọn và định dạng ngày trong file.")
        if clean.empty:
            st.warning("Không còn dòng hợp lệ sau làm sạch. Hãy kiểm tra dữ liệu gốc và các cột đã chọn.")
        else:
            st.success("Đã lưu dữ liệu sạch để dùng cho các bước tiếp theo.")
        st.write("20 dòng đầu của dữ liệu sạch")
        st.dataframe(clean.head(20), hide_index=True)


if __name__ == "__main__":
    try:
        main()
        render_segmentation()
    except Exception:
        clear_clean_data()
        st.error("Không thể hiển thị dữ liệu hiện tại. Hãy kiểm tra file và các cột đã chọn, sau đó tải lại.")
