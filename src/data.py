"""Đọc và làm sạch đơn hàng theo tên cột do người dùng chọn."""

from os import PathLike
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd


def read_orders(source, *, file_type=None):
    """Đọc CSV/XLSX, giữ mã dạng gốc để tránh mất số 0 ở đầu."""
    is_path = isinstance(source, (str, PathLike))
    name = str(source) if is_path else getattr(source, "name", "")
    extension = (file_type or Path(name).suffix).lower().lstrip(".")
    if extension not in {"csv", "xlsx"}:
        raise ValueError("Chỉ hỗ trợ CSV hoặc Excel .xlsx; hãy cung cấp file_type nếu file không có tên.")
    position = None
    if not is_path:
        try:
            position = source.tell()
            source.seek(0)
        except (AttributeError, OSError, ValueError):
            raise ValueError("Đối tượng file phải hỗ trợ đọc và di chuyển con trỏ.") from None
    try:
        if extension == "csv":
            return pd.read_csv(source, dtype=object, encoding="utf-8-sig")
        return pd.read_excel(source, dtype=object, engine="openpyxl")
    except (OSError, ValueError, UnicodeError, BadZipFile) as error:
        raise ValueError(f"Không đọc được file đơn hàng: {error}") from error
    finally:
        if position is not None:
            source.seek(position)


def validate_columns(
    data, *, order_col, customer_col, date_col, product_col, quantity_col, price_col
):
    """Kiểm tra ánh xạ cột để báo lỗi dễ hiểu trước khi xử lý."""
    columns = {
        "mã đơn": order_col,
        "mã khách": customer_col,
        "ngày": date_col,
        "mã sản phẩm": product_col,
        "số lượng": quantity_col,
        "đơn giá": price_col,
    }
    missing = [f"{role}: {column!r}" for role, column in columns.items() if column not in data.columns]
    if missing:
        raise ValueError("Thiếu cột được chọn trong dữ liệu: " + "; ".join(missing))
    if not data.columns.is_unique:
        raise ValueError("Dữ liệu có tên cột trùng nhau; hãy đổi tên cột trước khi xử lý.")
    if len(set(columns.values())) != len(columns):
        raise ValueError("Mỗi vai trò phải chọn một cột riêng, không chọn trùng cột.")


def _identifier_text(value):
    """Mã 17850.0 do ô trống phải thành '17850', còn mã chữ giữ nguyên."""
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and value == int(value):
        return str(int(value))
    return str(value)


def clean_orders(
    data, *, order_col, customer_col, date_col, product_col, quantity_col,
    price_col, total_col="line_total", cancel_prefix="C", date_format=None,
    drop_duplicates=False
):
    """Loại dòng lỗi theo thứ tự, chỉ đếm mỗi dòng một lần để tổng dễ đối chiếu.

    Thứ tự: thiếu mã khách, ngày sai, số sai/thiếu/vô hạn, số lượng <= 0,
    đơn giá <= 0, đơn hủy. Truyền None hoặc chuỗi rỗng để tắt lọc đơn hủy.
    total_col cho phép đặt tên cột thành tiền; không ghi đè cột đã tồn tại.
    date_format cho phép chỉ rõ định dạng ngày khi dữ liệu có thể gây nhầm lẫn.
    drop_duplicates chỉ bỏ dòng giống hoàn toàn trên dữ liệu gốc sau lọc lỗi.
    Mã số thực nguyên chuyển thành chuỗi bỏ đuôi .0; mã chữ giữ nguyên.
    """
    validate_columns(
        data, order_col=order_col, customer_col=customer_col, date_col=date_col,
        product_col=product_col, quantity_col=quantity_col, price_col=price_col,
    )
    if not isinstance(total_col, str) or not total_col.strip():
        raise ValueError("Tên cột thành tiền phải là chuỗi không rỗng.")
    if total_col in data.columns:
        raise ValueError(f"Cột thành tiền {total_col!r} đã tồn tại; hãy chọn tên khác.")
    if cancel_prefix is not None and not isinstance(cancel_prefix, str):
        raise ValueError("Tiền tố đơn hủy phải là chuỗi hoặc None.")

    result = data.copy(deep=True)
    for column in (order_col, customer_col, product_col):
        result[column] = result[column].map(_identifier_text).astype("string")
    result[date_col] = pd.to_datetime(
        result[date_col], errors="coerce", format=date_format or "mixed"
    )
    result[quantity_col] = pd.to_numeric(result[quantity_col], errors="coerce")
    result[price_col] = pd.to_numeric(result[price_col], errors="coerce")
    customer = result[customer_col].astype("string").str.strip()
    cancelled = pd.Series(False, index=result.index)
    if cancel_prefix:
        cancelled = result[order_col].astype("string").str.strip().str.startswith(cancel_prefix, na=False)
    reasons = [
        ("Thiếu mã khách", customer.isna() | customer.eq("").fillna(False)),
        ("Ngày không hợp lệ", result[date_col].isna()),
        ("Số không hợp lệ", ~(np.isfinite(result[quantity_col]) & np.isfinite(result[price_col])).fillna(False)),
        ("Số lượng không dương", result[quantity_col].le(0)),
        ("Đơn giá không dương", result[price_col].le(0)),
        ("Đơn hủy", cancelled),
    ]
    keep = pd.Series(True, index=result.index)
    statistics = []
    for reason, invalid in reasons:
        removed = keep & invalid.fillna(False)
        statistics.append({"ly_do": reason, "so_dong_bo": int(removed.sum())})
        keep &= ~removed
    duplicate = data.loc[keep].duplicated(keep="first").to_numpy()
    result = result.loc[keep].copy()
    removed_duplicates = int(duplicate.sum()) if drop_duplicates else 0
    if drop_duplicates:
        result = result.iloc[~duplicate].copy()
    statistics.append({"ly_do": "Dòng trùng hoàn toàn", "so_dong_bo": removed_duplicates})
    result[total_col] = result[quantity_col] * result[price_col]
    return result.reset_index(drop=True), pd.DataFrame(statistics)


def data_quality_report(df):
    """Đếm thiếu và dòng lặp trên bản gốc để người dùng thấy chất lượng đầu vào."""
    missing = df.isna().sum()
    table = pd.DataFrame({
        "column": df.columns, "missing": missing.to_numpy(),
        "missing_ratio": missing.to_numpy() / len(df) if len(df) else 0.0,
    })
    return table, int(df.duplicated(keep="first").sum())
