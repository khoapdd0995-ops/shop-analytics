"""Giao diện tải đơn hàng, chọn cột và xem kết quả làm sạch."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import unicodedata

import streamlit as st

from src.data import clean_orders, read_orders, validate_columns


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


@st.cache_data(show_spinner=False, max_entries=3)
def load_data(content, file_type):
    """Cache theo nội dung file để không dùng nhầm dữ liệu khi file thay đổi."""
    return read_orders(BytesIO(content), file_type=file_type)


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
    except Exception:
        clear_clean_data()
        st.error("Không thể hiển thị dữ liệu hiện tại. Hãy kiểm tra file và các cột đã chọn, sau đó tải lại.")
