"""Chuẩn hóa bằng NumPy, chỉ học tham số từ dữ liệu huấn luyện."""

import numpy as np


def _numeric_array(values, name):
    """Kiểm tra số hữu hạn để phép chuẩn hóa không sinh kết quả vô nghĩa."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} phải là mảng số có các hàng cùng độ dài.") from error
    if array.size == 0:
        raise ValueError(f"{name} không được là mảng rỗng.")
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} phải chỉ chứa số thực, không chứa chữ hoặc giá trị không phải số.")
    array = array.astype(float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} phải chứa số hữu hạn, không có NaN hoặc vô hạn.")
    return array


def _feature_array(values):
    """Thống nhất dạng hàng/cột để chuẩn hóa đúng theo từng đặc trưng."""
    array = _numeric_array(values, "Dữ liệu")
    if array.ndim not in (1, 2):
        raise ValueError("Dữ liệu phải là mảng một chiều hoặc hai chiều.")
    # Mảng một chiều được hiểu là nhiều mẫu của một đặc trưng.
    return array.reshape(-1, 1) if array.ndim == 1 else array, array.shape


def fit_zscore(data):
    """Tính trung bình và độ lệch chuẩn tổng thể để đưa các cột về cùng thang đo.

    Mỗi hàng là một mẫu, mỗi cột là một đặc trưng; mảng 1D là một cột.
    Chỉ truyền tập train để tránh lấy thông tin của tập test.
    Trả về hai vector trung bình và độ lệch chuẩn (ddof=0), giữ std=0.
    """
    array, _ = _feature_array(data)
    with np.errstate(over="ignore", invalid="ignore"):
        mean = np.mean(array, axis=0)
        std = np.std(array, axis=0, ddof=0)
    if not (np.isfinite(mean).all() and np.isfinite(std).all()):
        raise ValueError("Dữ liệu có độ lớn vượt khả năng tính tham số chuẩn hóa.")
    return mean, std


def transform_zscore(data, mean, std):
    """Áp tham số train để chuẩn hóa cùng thang đo, không tính lại trên test.

    Giữ nguyên hình dạng đầu vào. Cột có std train bằng 0 luôn trả toàn 0,
    kể cả khi giá trị test ở cột đó khác train, để tránh chia cho 0.
    """
    array, original_shape = _feature_array(data)
    mean = _numeric_array(mean, "Trung bình")
    std = _numeric_array(std, "Độ lệch chuẩn")
    if mean.ndim != 1 or std.ndim != 1:
        raise ValueError("Trung bình và độ lệch chuẩn phải là vector một chiều.")
    if len(mean) != array.shape[1] or len(std) != array.shape[1]:
        raise ValueError("Số cột dữ liệu phải khớp số tham số trung bình và độ lệch chuẩn.")
    if (std < 0).any():
        raise ValueError("Độ lệch chuẩn không được âm.")
    result = np.zeros_like(array, dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        np.divide(array - mean, std, out=result, where=std != 0)
    if not np.isfinite(result).all():
        raise ValueError("Dữ liệu có độ lớn vượt khả năng chuẩn hóa.")
    return result.reshape(original_shape)
