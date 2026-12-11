"""Đọc và làm sạch đơn hàng theo tên cột do người dùng chọn."""

from os import PathLike
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import pandas as pd


DEFAULT_SERVICE_CODES = ("POST", "D", "M", "BANK CHARGES", "C2", "DOT", "CRUK")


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


def detect_service_codes(values):
    """Gợi ý mã không chứa chữ số để người dùng xem lại, không đoán mã có hậu tố chữ."""
    codes = pd.Series(values).dropna().map(_identifier_text).str.strip()
    return sorted(codes.loc[codes.ne("") & ~codes.str.contains(r"\d", regex=True)].unique().tolist())


def service_code_summary(data, *, product_col, quantity_col, price_col, codes=None):
    """Đếm dòng và tiền gốc từng mã để chủ shop quyết định danh sách cần loại."""
    missing = [name for name in (product_col, quantity_col, price_col) if name not in data.columns]
    if missing:
        raise ValueError("Thiếu cột thống kê mã dịch vụ: " + ", ".join(map(str, missing)))
    if codes is None:
        codes = detect_service_codes(data[product_col])
    code = data[product_col].map(_identifier_text).astype("string").str.strip()
    amount = pd.to_numeric(data[quantity_col], errors="coerce") * pd.to_numeric(data[price_col], errors="coerce")
    table = pd.DataFrame({"product_code": code, "amount": amount})
    return table.loc[code.isin(codes)].groupby("product_code", sort=True).agg(
        row_count=("amount", "size"), total_amount=("amount", "sum")
    ).reset_index()


def _apply_cancellation_netting(result, active, cancelled, *, customer_col, product_col, date_col, quantity_col):
    """Đối trừ LIFO cùng khách/sản phẩm, chỉ vào lần mua có thời điểm <= lần hủy."""
    quantities = result[quantity_col].to_numpy(dtype=float, copy=True)
    original = quantities.copy()
    eligible_returns = active & cancelled & result[quantity_col].lt(0)
    info = dict(
        enabled=True, cancellation_rows=int(eligible_returns.sum()), matched_cancellation_rows=0,
        unmatched_cancellation_rows=0, partially_unmatched_cancellation_rows=0,
        cancelled_quantity=float(-result.loc[eligible_returns, quantity_col].sum()),
        matched_quantity=0.0, unmatched_quantity=0.0,
        allocations=[],
    )
    working = result.loc[active & result[product_col].notna()]
    # Chỉ duyệt những cặp có hủy; các nhóm mua thuần túy giữ nguyên.
    key_columns = [customer_col, product_col]
    return_keys = pd.MultiIndex.from_frame(result.loc[eligible_returns, key_columns])
    working = working.loc[pd.MultiIndex.from_frame(working[key_columns]).isin(return_keys)]
    for _, group in working.groupby([customer_col, product_col], sort=False):
        if not eligible_returns.loc[group.index].any():
            continue
        indices = group.index.to_numpy()
        # Cùng thời điểm: đưa tất cả dòng mua vào trước rồi mới xử lý dòng hủy.
        ordered = np.lexsort((indices, cancelled.loc[indices].to_numpy(dtype=int),
                              group[date_col].astype("int64").to_numpy()))
        purchases = []
        for index in indices[ordered]:
            if not cancelled.iloc[index] and quantities[index] > 0:
                purchases.append(index)
                continue
            if not eligible_returns.iloc[index]:
                continue
            remaining = -quantities[index]
            matched = 0.0
            while remaining > 0 and purchases:
                purchase = purchases[-1]
                taken = min(remaining, quantities[purchase])
                quantities[purchase] -= taken
                remaining -= taken
                matched += taken
                info["allocations"].append({
                    "purchase_row": int(purchase), "cancellation_row": int(index),
                    "quantity": float(taken),
                    "purchase_date": result.at[purchase, date_col].isoformat(),
                    "cancellation_date": result.at[index, date_col].isoformat(),
                })
                if quantities[purchase] == 0:
                    purchases.pop()
            info["matched_quantity"] += matched
            info["unmatched_quantity"] += remaining
            if matched > 0:
                info["matched_cancellation_rows"] += 1
                info["partially_unmatched_cancellation_rows"] += int(remaining > 0)
            else:
                info["unmatched_cancellation_rows"] += 1
    fully = active & ~cancelled & pd.Series((original > 0) & (quantities == 0), index=result.index)
    partial = active.to_numpy() & ~cancelled.to_numpy() & (quantities > 0) & (quantities < original)
    info["fully_cancelled_purchase_rows"] = int(fully.sum())
    info["partially_reduced_purchase_rows"] = int(partial.sum())
    info["unmatched_cancellation_rows"] = info["cancellation_rows"] - info["matched_cancellation_rows"]
    info["unmatched_quantity"] = info["cancelled_quantity"] - info["matched_quantity"]
    result[quantity_col] = quantities
    return fully, info


def clean_orders(
    data, *, order_col, customer_col, date_col, product_col, quantity_col,
    price_col, total_col="line_total", cancel_prefix="C", date_format=None,
    drop_duplicates=False, excluded_product_codes=(), exclude_products=(), net_cancellations=False
):
    """Loại dòng lỗi theo thứ tự, chỉ đếm mỗi dòng một lần để tổng dễ đối chiếu.

    Thứ tự: thiếu mã khách, ngày/số sai, mã dịch vụ, đơn hủy, dòng mua bị hủy
    hết, số lượng <=0, đơn giá <=0, trùng. Đối trừ nếu bật chạy trước lọc
    số lượng/đơn giá và bỏ trùng; không ghép theo đơn giá.
    total_col cho phép đặt tên cột thành tiền; không ghi đè cột đã tồn tại.
    date_format cho phép chỉ rõ định dạng ngày khi dữ liệu có thể gây nhầm lẫn.
    drop_duplicates chỉ bỏ dòng giống hoàn toàn trên dữ liệu gốc sau lọc lỗi.
    Mã số thực nguyên chuyển thành chuỗi bỏ đuôi .0; mã chữ giữ nguyên.
    exclude_products mặc định rỗng; excluded_product_codes là tên cũ tương thích.
    Vẫn trả hai bảng; thông tin số dòng giảm một phần và số lượng đối trừ
    nằm tại bảng_lý_do.attrs['net_cancellations'], không cộng vào số dòng bỏ.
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
    service_codes = set()
    for supplied in (excluded_product_codes, exclude_products):
        if not isinstance(supplied, (list, tuple, set, frozenset)):
            raise ValueError("Danh sách mã dịch vụ phải là list, tuple hoặc set các mã.")
        service_codes.update(_identifier_text(code).strip() for code in supplied if pd.notna(code))
    if not isinstance(net_cancellations, (bool, np.bool_)):
        raise ValueError("net_cancellations phải là True hoặc False.")

    original_data = data.reset_index(drop=True)
    result = original_data.copy(deep=True)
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
    initial_reasons = [
        ("Thiếu mã khách", customer.isna() | customer.eq("").fillna(False)),
        ("Ngày không hợp lệ", result[date_col].isna()),
        ("Số không hợp lệ", ~(np.isfinite(result[quantity_col]) & np.isfinite(result[price_col])).fillna(False)),
        ("Mã dịch vụ hoặc điều chỉnh", result[product_col].str.strip().isin(service_codes)),
    ]
    keep = pd.Series(True, index=result.index)
    statistics = []
    for reason, invalid in initial_reasons:
        removed = keep & invalid.fillna(False)
        statistics.append({"ly_do": reason, "so_dong_bo": int(removed.sum())})
        keep &= ~removed
    fully = pd.Series(False, index=result.index)
    net_info = {"enabled": False, "partially_reduced_purchase_rows": 0,
                "fully_cancelled_purchase_rows": 0, "matched_cancellation_rows": 0}
    if net_cancellations:
        fully, net_info = _apply_cancellation_netting(
            result, keep, cancelled, customer_col=customer_col, product_col=product_col,
            date_col=date_col, quantity_col=quantity_col,
        )
    for reason, invalid in [
        ("Đơn hủy", cancelled), ("Dòng mua bị hủy hết", fully),
        ("Số lượng không dương", result[quantity_col].le(0)),
        ("Đơn giá không dương", result[price_col].le(0)),
    ]:
        removed = keep & invalid.fillna(False)
        statistics.append({"ly_do": reason, "so_dong_bo": int(removed.sum())})
        keep &= ~removed
    duplicate = original_data.loc[keep].duplicated(keep="first").to_numpy()
    result = result.loc[keep].copy()
    removed_duplicates = int(duplicate.sum()) if drop_duplicates else 0
    if drop_duplicates:
        result = result.iloc[~duplicate].copy()
    statistics.append({"ly_do": "Dòng trùng hoàn toàn", "so_dong_bo": removed_duplicates})
    result[total_col] = result[quantity_col] * result[price_col]
    report = pd.DataFrame(statistics)
    report.attrs["net_cancellations"] = net_info
    return result.reset_index(drop=True), report


def data_quality_report(df):
    """Đếm thiếu và dòng lặp trên bản gốc để người dùng thấy chất lượng đầu vào."""
    missing = df.isna().sum()
    table = pd.DataFrame({
        "column": df.columns, "missing": missing.to_numpy(),
        "missing_ratio": missing.to_numpy() / len(df) if len(df) else 0.0,
    })
    return table, int(df.duplicated(keep="first").sum())
