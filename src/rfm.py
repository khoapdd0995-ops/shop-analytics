"""Tính hành vi mua hàng RFM theo từng khách, chưa thực hiện phân cụm."""

import numpy as np
import pandas as pd


def calculate_rfm(
    data, *, customer_col, order_col, date_col, total_col, snapshot_date=None
):
    """Tóm tắt khách cho chủ shop: R là số ngày chưa mua, F là số đơn, M là tiền mua.

    Ngày chốt mặc định là ngày mua cuối toàn bộ dữ liệu cộng 1 ngày.
    Tính theo ngày lịch, không phụ thuộc giờ mua; không nhận đơn sau ngày chốt.
    Trả bảng có chỉ mục là mã khách, các cột Recency, Frequency, Monetary;
    ngày chốt thực tế lưu tại result.attrs['snapshot_date'] để dễ đối chiếu.
    """
    if data.empty:
        raise ValueError("Dữ liệu rỗng; cần ít nhất một dòng đơn hàng để tính RFM.")
    columns = [customer_col, order_col, date_col, total_col]
    missing = [column for column in columns if column not in data.columns]
    if missing:
        raise ValueError("Thiếu cột để tính RFM: " + ", ".join(map(str, missing)))
    if not data.columns.is_unique or len(set(columns)) != 4:
        raise ValueError("Các cột tính RFM phải có tên riêng và không được chọn trùng.")
    working = data.loc[:, columns].copy()
    for column in (customer_col, order_col):
        identifiers = working[column].astype("string").str.strip()
        if (identifiers.isna() | identifiers.eq("").fillna(False)).any():
            raise ValueError("Mã khách và mã đơn không được thiếu; hãy làm sạch dữ liệu trước khi tính RFM.")
    try:
        dates = pd.to_datetime(working[date_col], format="mixed", errors="raise").dt.normalize()
        amounts = pd.to_numeric(working[total_col], errors="raise")
    except (ValueError, TypeError, AttributeError, OverflowError) as error:
        raise ValueError("Ngày mua hoặc thành tiền không hợp lệ; hãy kiểm tra dữ liệu đã làm sạch.") from error
    if dates.isna().any() or not np.isfinite(amounts).all():
        raise ValueError("Ngày mua và thành tiền không được thiếu hoặc vô hạn.")
    working[date_col] = dates
    working[total_col] = amounts
    try:
        cutoff = (dates.max() + pd.Timedelta(days=1) if snapshot_date is None
                  else pd.Timestamp(snapshot_date))
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("Ngày chốt không hợp lệ; hãy dùng định dạng YYYY-MM-DD.") from error
    if pd.isna(cutoff):
        raise ValueError("Ngày chốt không được thiếu.")
    cutoff = cutoff.normalize()
    try:
        if cutoff < dates.max():
            raise ValueError("Ngày chốt không được sớm hơn ngày mua lớn nhất trong dữ liệu.")
    except TypeError as error:
        raise ValueError("Ngày chốt không hợp lệ hoặc không cùng múi giờ với ngày mua.") from error

    grouped = working.groupby(customer_col, sort=True)
    result = pd.DataFrame({
        "Recency": (cutoff - grouped[date_col].max()).dt.days,
        "Frequency": grouped[order_col].nunique(),
        "Monetary": grouped[total_col].sum(),
    })
    result.attrs["snapshot_date"] = cutoff
    return result
