"""Tạo đặc trưng quá khứ và nhãn rời bỏ tương lai, chưa huấn luyện mô hình."""

import numpy as np
import pandas as pd


def _validate_horizon(horizon_days):
    """Cửa sổ phải có ít nhất một ngày để nhãn rời bỏ có ý nghĩa."""
    if (isinstance(horizon_days, (bool, np.bool_))
            or not isinstance(horizon_days, (int, np.integer)) or horizon_days < 1):
        raise ValueError("horizon_days phải là số nguyên lớn hơn hoặc bằng 1.")


def _purchase_dates(data, date_col):
    """Kiểm tra ngày để không tạo nhãn từ cửa sổ thời gian sai hoặc thiếu."""
    if data.empty:
        raise ValueError("Dữ liệu rỗng; cần đơn hàng để tạo dữ liệu rời bỏ.")
    if date_col not in data.columns:
        raise ValueError(f"Thiếu cột ngày mua: {date_col}.")
    if not data.columns.is_unique:
        raise ValueError("Dữ liệu có tên cột trùng nhau; hãy đổi tên cột trước khi xử lý.")
    try:
        dates = pd.to_datetime(data[date_col], format="mixed", errors="raise").dt.normalize()
    except (ValueError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError("Ngày mua không hợp lệ; hãy kiểm tra dữ liệu đã làm sạch.") from error
    if dates.isna().any():
        raise ValueError("Ngày mua không được thiếu.")
    return dates


def default_cutoff(data, *, date_col, horizon_days=90):
    """Chừa đủ cửa sổ tương lai để gán nhãn, tránh coi khách chưa quan sát đủ là rời bỏ."""
    _validate_horizon(horizon_days)
    dates = _purchase_dates(data, date_col)
    return dates.max() + pd.Timedelta(days=1) - pd.Timedelta(days=int(horizon_days))


def build_churn_dataset(
    data, cutoff, *, customer_col, order_col, date_col, product_col, total_col,
    horizon_days=90,
):
    """Đặc trưng chỉ nhìn trước cutoff, nhãn chỉ nhìn [cutoff, cutoff+horizon).

    Nếu dùng đơn tương lai làm đặc trưng, mô hình biết trước kết quả: đó là
    rò rỉ dữ liệu. Vì vậy chỉ lấy khách từng mua trước ngày chốt; churn=1 nếu
    khách không mua trong cửa sổ sau chốt, churn=0 nếu có mua.
    Tính theo ngày lịch; yêu cầu quan sát đủ đến cuối cửa sổ theo ngày mua
    lớn nhất + 1 ngày. Trả bảng có cột mã khách gốc, sáu đặc trưng và churn.
    """
    _validate_horizon(horizon_days)
    if data.empty:
        raise ValueError("Dữ liệu rỗng; cần đơn hàng để tạo dữ liệu rời bỏ.")
    columns = [customer_col, order_col, date_col, product_col, total_col]
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError("Thiếu cột tạo dữ liệu rời bỏ: " + ", ".join(map(str, missing)))
    if len(set(columns)) != 5:
        raise ValueError("Mỗi vai trò cần một cột riêng, không chọn trùng cột.")
    feature_names = ["recency", "frequency", "monetary", "avg_order_value", "n_products", "tenure_days"]
    if customer_col in feature_names + ["churn"]:
        raise ValueError("Tên cột mã khách trùng tên đặc trưng; hãy đổi tên cột mã khách.")
    dates = _purchase_dates(data, date_col)
    try:
        cutoff = pd.Timestamp(cutoff)
        if pd.isna(cutoff):
            raise ValueError("Ngày chốt bị thiếu.")
        cutoff = cutoff.normalize()
        window_end = cutoff + pd.Timedelta(days=int(horizon_days))
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Ngày chốt cutoff không hợp lệ; hãy dùng YYYY-MM-DD.") from error
    try:
        if window_end > dates.max() + pd.Timedelta(days=1):
            raise ValueError("Cửa sổ quan sát chưa đủ dữ liệu: cutoff cộng horizon_days vượt quá ngày mua lớn nhất cộng 1 ngày.")
        before = dates < cutoff
        in_window = (dates >= cutoff) & (dates < window_end)
    except TypeError as error:
        raise ValueError("Ngày chốt và ngày mua phải cùng múi giờ.") from error
    if not before.any():
        raise ValueError("Không có khách nào có đơn trước cutoff; hãy chọn ngày chốt muộn hơn.")

    working = data.loc[:, columns].copy()
    for column in (customer_col, order_col, product_col):
        identifiers = working[column].astype("string").str.strip()
        if (identifiers.isna() | identifiers.eq("").fillna(False)).any():
            raise ValueError("Mã khách, mã đơn và mã sản phẩm không được thiếu.")
    try:
        amounts = pd.to_numeric(working[total_col], errors="raise")
    except (ValueError, TypeError) as error:
        raise ValueError("Thành tiền phải là số; hãy làm sạch dữ liệu trước.") from error
    if amounts.isna().any() or not np.isfinite(amounts).all():
        raise ValueError("Thành tiền không được thiếu hoặc vô hạn.")
    working[date_col] = dates
    working[total_col] = amounts
    past = working.loc[before]
    grouped = past.groupby(customer_col, sort=True, observed=True)
    frequency = grouped[order_col].nunique()
    monetary = grouped[total_col].sum()
    result = pd.DataFrame({
        "recency": (cutoff - grouped[date_col].max()).dt.days,
        "frequency": frequency,
        "monetary": monetary,
        "avg_order_value": monetary / frequency,
        "n_products": grouped[product_col].nunique(),
        "tenure_days": (cutoff - grouped[date_col].min()).dt.days,
    })
    returning_customers = working.loc[in_window, customer_col].unique()
    result["churn"] = (~result.index.isin(returning_customers)).astype(int)
    result = result.reset_index()
    result.attrs.update(cutoff=cutoff, window_end=window_end, horizon_days=int(horizon_days))
    return result
