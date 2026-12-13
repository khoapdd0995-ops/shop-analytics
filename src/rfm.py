"""Tính RFM và gom nhóm khách hàng bằng K-Means tự viết."""

import numpy as np
import pandas as pd

from src.ml import _numeric_array, fit_scaler, transform_scaler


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


def normalize_rfm(rfm, method="minmax", *, transform="none", log_transform=None):
    """Chuẩn hóa ba cột RFM cho khoảng cách gom khách, trả (mảng, tham số).

    Mặc định min-max đưa cột tiền và số đơn về [0,1], nhưng nhạy với ngoại lệ.
    Z-score đưa cột về trung bình 0. Có thể lấy log1p(R,F,M) trước chuẩn hóa
    để nén đuôi dài, giữ cả giá trị 0 và không bỏ khách hay cắt ngoại lệ.
    Không thay đổi bảng RFM theo thang gốc.
    """
    columns = ["Recency", "Frequency", "Monetary"]
    missing = [column for column in columns if column not in rfm.columns]
    if missing:
        raise ValueError("Thiếu cột RFM cần chuẩn hóa: " + ", ".join(missing))
    if not isinstance(transform, str) or transform not in ("none", "log1p"):
        raise ValueError("Biến đổi phải là 'none' hoặc 'log1p'.")
    if log_transform is not None:
        if not isinstance(log_transform, (bool, np.bool_)):
            raise ValueError("Tùy chọn lấy log phải là True hoặc False.")
        if transform == "log1p" and not log_transform:
            raise ValueError("transform và log_transform mâu thuẫn nhau.")
        transform = "log1p" if log_transform else "none"
    values = _numeric_array(rfm.loc[:, columns].to_numpy(), "Dữ liệu RFM")
    if transform == "log1p":
        if (values < 0).any():
            raise ValueError("Lấy log1p cho RFM yêu cầu giá trị không âm; không tự bỏ khách.")
        values = np.log1p(values)
    params = fit_scaler(values, method)
    return transform_scaler(values, params, method), params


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


def _silhouette_labels(labels, n_points):
    """Kiểm tra nhóm khách trước khi so sánh khoảng cách trong và ngoài nhóm."""
    try:
        array = np.asarray(labels)
    except (TypeError, ValueError) as error:
        raise ValueError("Nhãn cụm phải là mảng một chiều hợp lệ.") from error
    if array.ndim != 1 or len(array) != n_points:
        raise ValueError("Nhãn cụm phải là mảng một chiều có cùng độ dài với dữ liệu.")
    if array.dtype.kind not in "biufUS":
        raise ValueError("Nhãn cụm phải là số hoặc chuỗi, không chứa giá trị thiếu.")
    if array.dtype.kind in "iuf" and not np.isfinite(array).all():
        raise ValueError("Nhãn cụm không được chứa NaN hoặc vô hạn.")
    if array.dtype.kind in "US" and (np.char.strip(array.astype(str)) == "").any():
        raise ValueError("Nhãn cụm không được rỗng.")
    _, inverse, counts = np.unique(array, return_inverse=True, return_counts=True)
    if len(counts) < 2:
        raise ValueError("Silhouette cần ít nhất hai cụm; dữ liệu hiện chỉ có một cụm.")
    if len(counts) >= n_points:
        raise ValueError("Số cụm phải nhỏ hơn số điểm để tính silhouette.")
    return array, inverse, counts


def _silhouette_options(max_samples, seed):
    """Giới hạn số khách đánh giá để tránh cấp phát ma trận khoảng cách quá lớn."""
    if (isinstance(max_samples, (bool, np.bool_))
            or not isinstance(max_samples, (int, np.integer)) or max_samples < 3):
        raise ValueError("max_samples phải là số nguyên lớn hơn hoặc bằng 3.")
    if (isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("Seed phải là số nguyên không âm.")


def _pairwise_distances(values):
    """Tính Euclid bằng tích ma trận, tránh mảng trung gian số điểm x số điểm x số cột."""
    with np.errstate(over="ignore", invalid="ignore"):
        centered = values - values[0]
        norms = np.sum(centered * centered, axis=1)
        distances = centered @ centered.T
        distances *= -2
        distances += norms[:, None]
        distances += norms[None, :]
        np.maximum(distances, 0, out=distances)
        np.sqrt(distances, out=distances)
    if not np.isfinite(distances).all():
        raise ValueError("Dữ liệu quá lớn để tính khoảng cách; hãy chuẩn hóa trước.")
    np.fill_diagonal(distances, 0)
    return distances


def silhouette_samples(data, labels):
    """Chấm từng khách: a là khoảng cách trung bình tới khách khác cùng nhóm;
    b là trung bình tới nhóm khác gần nhất; s=(b-a)/max(a,b).

    Gần 1: khách hợp nhóm; gần 0: ở ranh giới; âm: có thể hợp nhóm khác hơn.
    Nhóm chỉ một khách hoặc max(a,b)=0 nhận điểm 0. Hàm này tính đủ mọi điểm;
    dùng silhouette_score với max_samples khi có nhiều khách.
    """
    values = _kmeans_array(data, "Dữ liệu")
    _, inverse, counts = _silhouette_labels(labels, len(values))
    distances = _pairwise_distances(values)
    # Chỉ lặp theo cụm; mọi khoảng cách và tổng theo điểm đều tính bằng NumPy.
    sums = np.column_stack([
        distances[:, inverse == cluster].sum(axis=1) for cluster in range(len(counts))
    ])
    own_counts = counts[inverse]
    a = np.divide(
        sums[np.arange(len(values)), inverse], own_counts - 1,
        out=np.zeros(len(values)), where=own_counts > 1,
    )
    means = sums / counts
    means[np.arange(len(values)), inverse] = np.inf
    b = means.min(axis=1)
    denominator = np.maximum(a, b)
    scores = np.divide(b - a, denominator, out=np.zeros(len(values)), where=denominator > 0)
    scores[own_counts == 1] = 0
    return np.clip(scores, -1, 1)


def silhouette_score(data, labels, *, max_samples=3000, seed=42):
    """Lấy trung bình điểm khách; điểm cao hơn cho thấy các nhóm tách biệt hơn.

    Nếu quá max_samples khách, lấy ngẫu nhiên không hoàn lại trước khi tạo
    ma trận khoảng cách và tính điểm trong mẫu đó: đây là ước lượng.
    Cùng seed dùng cùng mẫu. Nếu mẫu không còn đủ 2 đến n-1 cụm, báo lỗi
    để người dùng tăng max_samples, không tự cho điểm 0 gây hiểu nhầm.
    """
    values = _kmeans_array(data, "Dữ liệu")
    labels, _, _ = _silhouette_labels(labels, len(values))
    _silhouette_options(max_samples, seed)
    if len(values) > max_samples:
        indices = np.random.default_rng(seed).choice(len(values), size=max_samples, replace=False)
        values, labels = values[indices], labels[indices]
        try:
            _silhouette_labels(labels, len(values))
        except ValueError as error:
            raise ValueError("Mẫu ngẫu nhiên không đủ số cụm hợp lệ; hãy tăng max_samples.") from error
    return float(silhouette_samples(values, labels).mean())


def cluster_dispersion(data, labels):
    """Đo độ phân tán trên đúng thang dữ liệu đang phân cụm, không dùng RFM gốc.

    WSS là tổng bình phương khoảng cách trong cụm, BSS đo độ xa của tâm cụm
    so với tâm chung, TSS đo tổng độ phân tán; WSS+BSS=TSS. Tâm được tính bằng
    trung bình các điểm mang cùng nhãn. Khi mọi điểm trùng nhau (TSS=0),
    quy ước BSS/TSS=0 vì không có độ phân tán để giải thích.
    """
    from .ml import _label_vector

    values = _kmeans_array(data, "Dữ liệu phân cụm")
    groups = _label_vector(labels, "Nhãn cụm")
    if len(groups) != len(values):
        raise ValueError("Nhãn cụm và dữ liệu phải có cùng số điểm.")
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    centroids = np.zeros((len(counts), values.shape[1]), dtype=float)
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(centroids, inverse, values)
        centroids /= counts[:, None]
        center = values.mean(axis=0)
        wss = float(np.sum((values - centroids[inverse]) ** 2))
        bss = float(np.sum(counts[:, None] * (centroids - center) ** 2))
        tss = float(np.sum((values - center) ** 2))
    if not np.isfinite([wss, bss, tss]).all():
        raise ValueError("Dữ liệu quá lớn để tính WSS/BSS; hãy chuẩn hóa trước.")
    return {"WSS": wss, "BSS": bss, "TSS": tss, "BSS/TSS": bss / tss if tss > 0 else 0.0}


def choose_k(data, k_min=2, k_max=6, *, seed=42, max_samples=3000, include_cluster_sizes=False):
    """Thử số nhóm khách trên RFM đã chuẩn hóa, chọn silhouette trung bình cao nhất.

    Khoảng k gồm cả hai đầu. Trả (bảng k/silhouette/inertia, k tốt nhất).
    Mỗi k dùng kmeans mặc định 10 lần khởi tạo. Hòa điểm chọn k nhỏ hơn.
    Nếu dữ liệu trùng khiến chỉ còn một cụm, silhouette của dòng đó là NaN;
    nếu tất cả k đều không đánh giá được thì báo lỗi.
    """
    values = _kmeans_array(data, "Dữ liệu")
    for name, value in (("k_min", k_min), ("k_max", k_max)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} phải là số nguyên.")
    if not 2 <= k_min <= k_max <= len(values) - 1:
        raise ValueError("Khoảng k phải từ 2 đến số điểm trừ một, và k_min không lớn hơn k_max.")
    _silhouette_options(max_samples, seed)
    rows = []
    for k in range(k_min, k_max + 1):
        labels, _, inertia, _ = kmeans(values, k, seed=seed)
        n_clusters = len(np.unique(labels))
        score = (silhouette_score(values, labels, max_samples=max_samples, seed=seed)
                 if 2 <= n_clusters < len(values) else np.nan)
        sizes = np.bincount(labels, minlength=k)
        row = {"k": k, "silhouette": score, "inertia": inertia, "smallest_cluster": int(sizes.min())}
        dispersion = cluster_dispersion(values, labels)
        row.update({"WSS": inertia, "BSS": dispersion["BSS"], "BSS/TSS": dispersion["BSS/TSS"]})
        if include_cluster_sizes:
            row.update(min_cluster_size=int(sizes.min()), max_cluster_size=int(sizes.max()))
        rows.append(row)
    table = pd.DataFrame(rows)
    if table["silhouette"].isna().all():
        raise ValueError("Không có k nào tạo được đủ cụm hợp lệ để tính silhouette.")
    best_k = int(table.loc[table["silhouette"].idxmax(), "k"])
    return table, best_k


def compare_rfm_normalizations(rfm, k_min=2, k_max=6, *, seed=42):
    """So bốn tổ hợp log/không log với min-max/z-score, không chọn hộ phương pháp.

    Kích thước cụm nhỏ nhất tính cả cụm rỗng (0). Silhouette trên dữ liệu lớn
    vẫn dùng cơ chế lấy mẫu của choose_k. Mọi khách được giữ nguyên.
    """
    tables = []
    for method in ("minmax", "zscore"):
        for log_transform in (False, True):
            normalized, _ = normalize_rfm(rfm, method, log_transform=log_transform)
            table, _ = choose_k(normalized, k_min, k_max, seed=seed, include_cluster_sizes=True)
            table.insert(0, "log_transform", log_transform)
            table.insert(0, "normalization", method)
            table["n_customers"] = len(rfm)
            tables.append(table)
    return pd.concat(tables, ignore_index=True)


def classify_rfm_levels(values, median):
    """So giá trị RFM gốc với trung vị: thấp, cao, rất cao (>= 3 lần).

    Đầu vào số đã được kiểm tra bởi hàm tóm tắt. Với trung vị 0, số âm là
    thấp, 0 là cao, số dương là rất cao; không chia cho 0 hay gắn rất cao cho 0.
    """
    values = np.asarray(values, dtype=float)
    very_high = values > 0 if median == 0 else values >= 3 * median
    return np.where(very_high, "rất cao", np.where(values >= median, "cao", "thấp"))


def summarize_clusters(
    rfm, *, cluster_col="cluster", r_col="Recency", f_col="Frequency", m_col="Monetary", reference="mean"
):
    """Tóm tắt số khách, phần trăm và trung bình RFM gốc để chủ shop so sánh nhóm.

    Với reference='median': thấp khi < trung vị, cao khi từ trung vị đến dưới
    3 lần trung vị, rất cao khi >= 3 lần trung vị, trên thang RFM gốc.
    Nếu trung vị bằng 0: giá trị âm là thấp, bằng 0 là cao, dương là rất cao
    (không coi nhóm toàn số 0 là rất cao và không chia cho 0).
    reference='mean' giữ hai mức cao/thấp để tương thích cách tóm tắt cũ.
    Không tự đặt tên nhóm. Chỉ trả các cụm thực sự có khách,
    kể cả nhãn không liên tiếp hoặc categorical có cụm không được dùng.
    """
    if not isinstance(reference, str) or reference not in ("mean", "median"):
        raise ValueError("Mốc tham chiếu reference phải là 'mean' hoặc 'median'.")
    if rfm.empty:
        raise ValueError("Bảng RFM rỗng; chưa có khách để tóm tắt cụm.")
    columns = [cluster_col, r_col, f_col, m_col]
    missing = [column for column in columns if column not in rfm.columns]
    if missing:
        raise ValueError("Thiếu cột tóm tắt cụm: " + ", ".join(map(str, missing)))
    if not rfm.columns.is_unique or len(set(columns)) != 4:
        raise ValueError("Các cột cụm và RFM phải có tên riêng, không chọn trùng.")
    if rfm[cluster_col].isna().any():
        raise ValueError("Mỗi khách phải có nhãn cụm; không được thiếu nhãn.")
    working = rfm.loc[:, columns].copy()
    for column in (r_col, f_col, m_col):
        try:
            working[column] = pd.to_numeric(working[column], errors="raise")
        except (TypeError, ValueError) as error:
            raise ValueError("R, F, M phải là số hợp lệ theo thang dữ liệu gốc.") from error
        if not np.isfinite(working[column]).all():
            raise ValueError("R, F, M không được thiếu hoặc vô hạn.")
    grouped = working.groupby(cluster_col, observed=True, sort=True)
    result = grouped.agg(
        customer_count=(r_col, "size"),
        R_mean=(r_col, "mean"), F_mean=(f_col, "mean"), M_mean=(m_col, "mean"),
    )
    result.insert(1, "percentage", result["customer_count"] / len(working) * 100)
    for label, column in (("R", r_col), ("F", f_col), ("M", m_col)):
        benchmark = getattr(working[column], reference)()
        averages = result[f"{label}_mean"]
        levels = np.where(averages >= benchmark, "cao", "thấp")
        if reference == "median":
            levels = classify_rfm_levels(averages, benchmark)
        result[f"{label}_level"] = levels
    return result
