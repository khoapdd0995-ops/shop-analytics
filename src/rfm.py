"""Tính RFM và gom nhóm khách hàng bằng K-Means tự viết."""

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


def _kmeans_array(data, name):
    """Kiểm tra đặc trưng số để khoảng cách giữa khách hàng có ý nghĩa."""
    try:
        array = np.asarray(data)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} phải là mảng số có các hàng cùng độ dài.") from error
    if array.size == 0:
        raise ValueError(f"{name} không được rỗng.")
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} phải chỉ chứa số thực.")
    if array.ndim not in (1, 2):
        raise ValueError(f"{name} phải là mảng một chiều hoặc hai chiều.")
    array = array.astype(float)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} không được chứa NaN hoặc vô hạn.")
    return array.reshape(-1, 1) if array.ndim == 1 else array


def _squared_distances(data, centroids):
    """Bình phương khoảng cách giữ nguyên tâm gần nhất và dùng tính inertia."""
    with np.errstate(over="ignore", invalid="ignore"):
        distances = np.sum((data[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
    if not np.isfinite(distances).all():
        raise ValueError("Giá trị dữ liệu quá lớn để tính khoảng cách; hãy chuẩn hóa trước.")
    return distances


def kmeans(
    data, k, *, seed=42, max_iter=100, tol=1e-4, n_init=10,
    initial_centroids=None,
):
    """Gom khách gần nhau: chọn tâm, gán nhóm rồi cập nhật tâm bằng trung bình.

    Mỗi hàng là một khách; mảng 1D được hiểu là nhiều khách với một đặc trưng.
    Khởi tạo bằng k chỉ số khác nhau, lặp đến khi tâm dịch chuyển tối đa <= tol
    hoặc hết max_iter. Cụm rỗng lấy điểm xa tâm đang gán nhất; các cụm rỗng
    trong cùng vòng lấy các điểm khác nhau. Nếu dữ liệu trùng nhau, số nhóm
    có khách thực tế có thể ít hơn k.
    Chạy n_init lần, chọn inertia nhỏ nhất. Nếu truyền initial_centroids,
    chỉ chạy một lần với các tâm đó để đối chiếu bằng tay.
    Trả (labels, centroids, inertia, n_iter) của lần tốt nhất; nhãn và inertia
    luôn tính theo tâm cuối, kể cả khi chạm giới hạn vòng lặp.
    """
    values = _kmeans_array(data, "Dữ liệu")
    for name, value in (("k", k), ("max_iter", max_iter), ("n_init", n_init)):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer)) or value < 1):
            raise ValueError(f"{name} phải là số nguyên lớn hơn hoặc bằng 1.")
    if k > len(values):
        raise ValueError("k không được lớn hơn số điểm dữ liệu.")
    if (isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("Seed phải là số nguyên không âm.")
    if (isinstance(tol, (bool, np.bool_))
            or not isinstance(tol, (int, float, np.integer, np.floating))
            or not np.isfinite(tol) or tol < 0):
        raise ValueError("Ngưỡng dừng tol phải là số hữu hạn không âm.")
    starting = None
    if initial_centroids is not None:
        starting = _kmeans_array(initial_centroids, "Tâm khởi tạo")
        if starting.shape != (k, values.shape[1]):
            raise ValueError("Tâm khởi tạo phải có k hàng và cùng số cột với dữ liệu.")

    rng = np.random.default_rng(seed)
    best = None
    for _ in range(1 if starting is not None else n_init):
        centroids = (starting.copy() if starting is not None
                     else values[rng.choice(len(values), size=k, replace=False)].copy())
        for iteration in range(1, max_iter + 1):
            distances = _squared_distances(values, centroids)
            labels = np.argmin(distances, axis=1)
            updated = np.empty_like(centroids)
            empty = []
            for cluster in range(k):
                members = values[labels == cluster]
                if len(members):
                    updated[cluster] = members.mean(axis=0)
                else:
                    empty.append(cluster)
            if empty:
                assigned_distances = distances[np.arange(len(values)), labels]
                farthest = np.argsort(-assigned_distances, kind="stable")
                for cluster, point in zip(empty, farthest):
                    updated[cluster] = values[point]
            shift = np.linalg.norm(updated - centroids, axis=1).max()
            centroids = updated
            if shift <= tol:
                break
        distances = _squared_distances(values, centroids)
        labels = np.argmin(distances, axis=1)
        inertia = float(np.sum(distances[np.arange(len(values)), labels]))
        if not np.isfinite(inertia):
            raise ValueError("Tổng khoảng cách quá lớn; hãy chuẩn hóa dữ liệu trước.")
        if best is None or inertia < best[2]:
            best = (labels.copy(), centroids.copy(), inertia, iteration)
    return best
