"""Thống kê mô tả bằng NumPy và pandas, không phụ thuộc tên cột."""

import numpy as np
import pandas as pd


def _numeric(values):
    """Đổi số nhưng giữ riêng giá trị thiếu để không âm thầm bỏ dữ liệu sai."""
    try:
        series = pd.Series(values)
        missing = int(series.isna().sum())
        numeric = pd.to_numeric(series.dropna(), errors="raise").to_numpy(dtype=float)
        if not np.isfinite(numeric).all():
            raise ValueError
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Giá trị phải chuyển được sang số thực hữu hạn.") from error
    return numeric, missing


def describe_numeric(values):
    """Chi tiêu 60, 70, 10000 kéo trung bình lên; trung vị 70 ít bị ngoại lệ chi phối.

    Trả một Series; bỏ hai đầu khi tính trung bình cắt ngọn để dễ so sánh.
    """
    numeric, missing = _numeric(values)
    n = len(numeric)
    result = dict(n=n, missing=missing)
    names = ("mean", "trimmed_mean", "median", "std", "min", "p25", "p75", "max", "range")
    result.update(dict.fromkeys(names, np.nan))
    if n:
        ordered = np.sort(numeric)
        result.update(
            mean=float(numeric.mean()),
            trimmed_mean=float(ordered[1:-1].mean()) if n >= 3 else np.nan,
            median=float(np.median(numeric)),
            std=float(numeric.std(ddof=1)) if n > 1 else 0.0,
            min=float(ordered[0]), p25=float(np.percentile(numeric, 25)),
            p75=float(np.percentile(numeric, 75)), max=float(ordered[-1]),
            range=float(ordered[-1] - ordered[0]),
        )
    return pd.Series(result)


def detect_outliers_iqr(values, factor=1.5):
    """Dùng khoảng giữa 50% dữ liệu để nhận diện chi tiêu khác thường."""
    if (isinstance(factor, (bool, np.bool_))
            or not isinstance(factor, (int, float, np.integer, np.floating))
            or not np.isfinite(factor) or factor < 0):
        raise ValueError("factor phải là số hữu hạn không âm.")
    numeric, _ = _numeric(values)
    lower, upper = np.nan, np.nan
    below, above = 0, 0
    if len(numeric):
        q1, q3 = np.percentile(numeric, [25, 75])
        lower, upper = q1 - factor * (q3 - q1), q3 + factor * (q3 - q1)
        below, above = int((numeric < lower).sum()), int((numeric > upper).sum())
    return pd.Series(dict(
        below=below, above=above, total=below + above,
        ratio=(below + above) / len(numeric) if len(numeric) else np.nan,
        lower_fence=lower, upper_fence=upper,
    ))


def frequency_table(values, top=10, include_missing=False):
    """Đếm trước khi lấy top để phần trăm vẫn tính trên toàn bộ dữ liệu phù hợp."""
    if (isinstance(top, (bool, np.bool_))
            or not isinstance(top, (int, np.integer)) or top < 1):
        raise ValueError("top phải là số nguyên lớn hơn hoặc bằng 1.")
    series = pd.Series(values)
    present = series.dropna()
    counts = present.value_counts(sort=False)
    rows = [dict(value=value, count=int(count)) for value, count in counts.items()]
    if include_missing and series.isna().any():
        rows.append(dict(value=None, count=int(series.isna().sum())))
    rows.sort(key=lambda row: (-row["count"], str(row["value"])))
    denominator = len(series) if include_missing else len(present)
    for row in rows:
        row["percentage"] = 100 * row["count"] / denominator
    return pd.DataFrame(rows[:top], columns=["value", "count", "percentage"])


def mode_of(values):
    """Chọn giá trị phổ biến nhất, hòa thì theo chữ cái để kết quả ổn định."""
    table = frequency_table(values, top=1)
    return table.iloc[0]["value"] if not table.empty else None


def histogram_values(values, log=False):
    """Lấy log10 sau khi bỏ số không dương để histogram không có log vô nghĩa."""
    numeric, _ = _numeric(values)
    removed = int((numeric <= 0).sum()) if log else 0
    return (np.log10(numeric[numeric > 0]) if log else numeric), removed
