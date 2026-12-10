"""Chuẩn hóa, chia dữ liệu và đánh giá phân loại bằng NumPy."""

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


def fit_minmax(X):
    """Học min/max train để cân bằng cột tiền hàng triệu và số đơn hàng chục.

    Trả dict gồm vector min và max theo từng cột. Min-max nhạy với ngoại lệ:
    một khách chi tiêu cực lớn có thể ép phần lớn khách vào khoảng rất hẹp.
    """
    values, _ = _feature_array(X)
    return {"min": values.min(axis=0), "max": values.max(axis=0)}


def transform_minmax(X, params):
    """Áp (x-min)/(max-min) của train; cột hằng trả 0, không cắt ngoại khoảng.

    Khách mới vượt min/max train có thể nhận giá trị ngoài [0,1]; không học
    lại tham số từ dữ liệu mới để tránh rò rỉ và thay đổi thước đo.
    """
    values, original_shape = _feature_array(X)
    try:
        minimum = _numeric_array(params["min"], "Giá trị nhỏ nhất")
        maximum = _numeric_array(params["max"], "Giá trị lớn nhất")
    except (KeyError, TypeError) as error:
        raise ValueError("Tham số min-max phải có các vector min và max.") from error
    if minimum.ndim != 1 or maximum.ndim != 1:
        raise ValueError("Tham số min và max phải là vector một chiều.")
    if len(minimum) != values.shape[1] or len(maximum) != values.shape[1]:
        raise ValueError("Số cột dữ liệu phải khớp số tham số min và max.")
    if (maximum < minimum).any():
        raise ValueError("Giá trị max không được nhỏ hơn min.")
    with np.errstate(over="ignore", invalid="ignore"):
        span = maximum - minimum
        result = np.divide(values - minimum, span, out=np.zeros_like(values), where=span != 0)
    if not np.isfinite(span).all() or not np.isfinite(result).all():
        raise ValueError("Dữ liệu có độ lớn vượt khả năng chuẩn hóa min-max.")
    return result.reshape(original_shape)


def _validate_scaler_method(method):
    """Chỉ nhận các phương pháp được triển khai để tránh chuẩn hóa sai thang đo."""
    if not isinstance(method, str) or method not in ("minmax", "zscore", "none"):
        raise ValueError("Phương pháp chuẩn hóa phải là 'minmax', 'zscore' hoặc 'none'.")


def fit_scaler(X, method):
    """Học tham số chuẩn hóa chỉ từ train; none chỉ ghi số cột để kiểm tra về sau."""
    _validate_scaler_method(method)
    if method == "minmax":
        return fit_minmax(X)
    if method == "zscore":
        mean, std = fit_zscore(X)
        return {"mean": mean, "std": std}
    values, _ = _feature_array(X)
    return {"n_features": values.shape[1]}


def transform_scaler(X, params, method):
    """Dùng cùng thước đo train cho khách mới, không tự tính lại hay cắt giá trị."""
    _validate_scaler_method(method)
    if method == "minmax":
        return transform_minmax(X, params)
    if method == "zscore":
        try:
            mean, std = params["mean"], params["std"]
        except (KeyError, TypeError) as error:
            raise ValueError("Tham số z-score phải có mean và std.") from error
        return transform_zscore(X, mean, std)
    values, original_shape = _feature_array(X)
    if not isinstance(params, dict) or params.get("n_features") != values.shape[1]:
        raise ValueError("Số cột dữ liệu phải khớp số cột khi tính tham số.")
    return values.reshape(original_shape)


def train_test_split(data, labels=None, *, test_size=0.2, seed=42, stratify=False):
    """Chia mẫu để đánh giá trên dữ liệu chưa dùng huấn luyện, có thể phân tầng.

    Số mẫu test làm tròn lên bằng ceil(n * test_size); hai tập đều phải có mẫu.
    Khi stratify=True, cần labels 1D, mỗi lớp có ít nhất 2 mẫu và xuất hiện
    trong cả hai tập. Phân bổ test gần tỉ lệ lớp nhất trong các giới hạn này.
    Trả (train, test) khi không có nhãn; nếu có nhãn, trả thêm
    (labels_train, labels_test). Dữ liệu và nhãn giữ đúng cặp, không sửa đầu vào.
    Seed nguyên không âm giúp tái lập; các seed khác có thể trùng cách chia
    khi số cách chia hữu hạn, đặc biệt với dữ liệu rất nhỏ.
    """
    if (isinstance(test_size, (bool, np.bool_))
            or not isinstance(test_size, (int, float, np.integer, np.floating))
            or not np.isfinite(test_size) or not 0 < test_size < 1):
        raise ValueError("Tỉ lệ test phải là số nằm trong khoảng 0 đến 1, không gồm hai đầu mút.")
    if (isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("Seed phải là số nguyên không âm.")
    if not isinstance(stratify, (bool, np.bool_)):
        raise ValueError("Tùy chọn phân tầng stratify phải là True hoặc False.")
    try:
        values = np.asarray(data)
    except (TypeError, ValueError) as error:
        raise ValueError("Dữ liệu phải là mảng có các hàng cùng độ dài.") from error
    if values.ndim not in (1, 2):
        raise ValueError("Dữ liệu phải là mảng một chiều hoặc hai chiều.")
    if values.size == 0 or len(values) < 2:
        raise ValueError("Dữ liệu quá ít mẫu; cần ít nhất 2 mẫu để chia train/test.")
    n_samples = len(values)
    n_test = int(np.ceil(n_samples * test_size))
    n_train = n_samples - n_test
    if n_train < 1:
        raise ValueError("Dữ liệu quá ít mẫu với tỉ lệ test này; tập train phải có ít nhất 1 mẫu.")

    targets = None
    if labels is not None:
        try:
            targets = np.asarray(labels)
        except (TypeError, ValueError) as error:
            raise ValueError("Nhãn phải là mảng một chiều hợp lệ.") from error
        if targets.ndim != 1 or len(targets) != n_samples:
            raise ValueError("Nhãn phải là mảng một chiều có số mẫu bằng dữ liệu.")
        if targets.dtype.kind not in "biufUS":
            raise ValueError("Nhãn phải là số hoặc chuỗi, không chứa giá trị thiếu.")
        if targets.dtype.kind in "iuf" and not np.isfinite(targets).all():
            raise ValueError("Nhãn không được chứa NaN hoặc vô hạn.")
        if targets.dtype.kind in "US" and (np.char.strip(targets.astype(str)) == "").any():
            raise ValueError("Nhãn không được chứa chuỗi rỗng.")
    if stratify and targets is None:
        raise ValueError("Cần truyền nhãn để chia phân tầng.")

    rng = np.random.default_rng(seed)
    if not stratify:
        shuffled = rng.permutation(n_samples)
        test_indices, train_indices = shuffled[:n_test], shuffled[n_test:]
    else:
        classes, inverse, counts = np.unique(targets, return_inverse=True, return_counts=True)
        if (counts < 2).any():
            rare = classes[counts < 2].tolist()
            raise ValueError(f"Lớp có quá ít mẫu để chia phân tầng (cần ít nhất 2): {rare}.")
        if min(n_train, n_test) < len(classes):
            raise ValueError("Dữ liệu quá ít mẫu với tỉ lệ test này để mỗi lớp xuất hiện ở cả train và test.")

        quotas = counts * (n_test / n_samples)
        allocation = np.clip(np.floor(quotas).astype(int), 1, counts - 1)
        # Điều chỉnh làm tròn để giữ chính xác tổng số mẫu test và mỗi lớp ở cả hai tập.
        while allocation.sum() < n_test:
            candidates = np.flatnonzero(allocation < counts - 1)
            gaps = quotas[candidates] - allocation[candidates]
            chosen = rng.choice(candidates[gaps == gaps.max()])
            allocation[chosen] += 1
        while allocation.sum() > n_test:
            candidates = np.flatnonzero(allocation > 1)
            excess = allocation[candidates] - quotas[candidates]
            chosen = rng.choice(candidates[excess == excess.max()])
            allocation[chosen] -= 1

        train_parts, test_parts = [], []
        for class_index, test_count in enumerate(allocation):
            indices = rng.permutation(np.flatnonzero(inverse == class_index))
            test_parts.append(indices[:test_count])
            train_parts.append(indices[test_count:])
        train_indices = rng.permutation(np.concatenate(train_parts))
        test_indices = rng.permutation(np.concatenate(test_parts))

    result = (values[train_indices], values[test_indices])
    if targets is not None:
        result += (targets[train_indices], targets[test_indices])
    return result


def _label_vector(values, name):
    """Kiểm tra nhãn để không tính nhầm kết quả đánh giá khách rời bỏ."""
    try:
        array = np.asarray(values)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} phải là mảng nhãn một chiều hợp lệ.") from error
    if array.size == 0:
        raise ValueError(f"{name} không được là mảng rỗng.")
    if array.ndim != 1:
        raise ValueError(f"{name} phải là mảng một chiều.")
    if array.dtype.kind not in "biufUS":
        raise ValueError(f"{name} chỉ được chứa nhãn số hoặc chuỗi, không chứa giá trị thiếu.")
    if array.dtype.kind in "iuf" and not np.isfinite(array).all():
        raise ValueError(f"{name} không được chứa NaN hoặc vô hạn.")
    if array.dtype.kind in "US" and (np.char.strip(array.astype(str)) == "").any():
        raise ValueError(f"{name} không được chứa nhãn rỗng.")
    return array


def stratified_kfold_indices(y, n_splits=5, seed=42):
    """Chia khách thành các fold giữ tỉ lệ ở lại/rời bỏ để lớp ít vẫn được đánh giá.

    Duyệt lớp tăng dần, xáo bằng một RNG rồi array_split; các phần đầu nhận
    phần dư. Mỗi khách làm test đúng một lần. Trả chỉ số train/test tăng dần;
    chỉ học chuẩn hóa trong train của từng fold, không dùng toàn bộ dữ liệu.
    """
    labels = _label_vector(y, "Nhãn y")
    if (isinstance(n_splits, (bool, np.bool_))
            or not isinstance(n_splits, (int, np.integer)) or n_splits < 2):
        raise ValueError("n_splits phải là số nguyên lớn hơn hoặc bằng 2.")
    if n_splits > len(labels):
        raise ValueError("n_splits không được lớn hơn số mẫu.")
    if (isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("Seed phải là số nguyên không âm.")
    classes, counts = np.unique(labels, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Cần ít nhất hai lớp; y hiện chỉ có một lớp.")
    for label, count in zip(classes, counts):
        if count < n_splits:
            raise ValueError(f"Lớp {label} có {count} mẫu, ít hơn n_splits={n_splits}.")
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(n_splits)]
    for label in classes:
        shuffled = rng.permutation(np.flatnonzero(labels == label))
        for fold, indices in enumerate(np.array_split(shuffled, n_splits)):
            parts[fold].append(indices)
    result = []
    for fold_parts in parts:
        test = np.sort(np.concatenate(fold_parts))
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[test] = False
        result.append((np.flatnonzero(train_mask), test))
    return result


def confusion_matrix(y_true, y_pred, *, positive_label=1):
    """Đếm TP/FP/TN/FN, coi nhãn dương là khách rời bỏ.

    TP: báo rời bỏ đúng; FP: báo rời bỏ nhầm; TN: báo ở lại đúng;
    FN: bỏ sót khách rời bỏ. Trả dict có bốn khóa TP, FP, TN, FN.
    Cho phép chỉ xuất hiện một lớp, nhưng không gộp nhiều lớp âm thành một.
    """
    actual = _label_vector(y_true, "Nhãn thật")
    predicted = _label_vector(y_pred, "Nhãn dự đoán")
    if len(actual) != len(predicted):
        raise ValueError("Nhãn thật và nhãn dự đoán phải có cùng độ dài.")
    positive = np.asarray(positive_label)
    if positive.ndim != 0:
        raise ValueError("Nhãn dương phải là một giá trị đơn.")
    _label_vector(positive.reshape(1), "Nhãn dương")
    text_labels = actual.dtype.kind in "US"
    if (predicted.dtype.kind in "US") != text_labels or (positive.dtype.kind in "US") != text_labels:
        raise ValueError("Nhãn thật, nhãn dự đoán và nhãn dương phải cùng kiểu số hoặc cùng kiểu chuỗi.")
    all_labels = np.unique(np.concatenate([actual, predicted]))
    if np.count_nonzero(all_labels != positive_label) > 1:
        raise ValueError("Phân loại nhị phân chỉ cho phép nhãn dương và một nhãn âm.")
    actual_positive = actual == positive_label
    predicted_positive = predicted == positive_label
    return {
        "TP": int(np.count_nonzero(actual_positive & predicted_positive)),
        "FP": int(np.count_nonzero(~actual_positive & predicted_positive)),
        "TN": int(np.count_nonzero(~actual_positive & ~predicted_positive)),
        "FN": int(np.count_nonzero(actual_positive & ~predicted_positive)),
    }


def classification_metrics(confusion):
    """Tính độ đo từ dict TP/FP/TN/FN; mẫu số bằng 0 thì trả 0.

    Accuracy: tỉ lệ khách được đoán đúng. Precision: trong số khách báo rời
    bỏ, bao nhiêu thực sự rời bỏ. Recall: phát hiện được bao nhiêu khách
    thực sự rời bỏ. F1: trung bình điều hòa, cân bằng precision và recall.
    """
    try:
        counts = [confusion[key] for key in ("TP", "FP", "TN", "FN")]
    except (KeyError, TypeError, IndexError) as error:
        raise ValueError("Ma trận nhầm lẫn phải có đủ các khóa TP, FP, TN, FN.") from error
    if any(isinstance(value, (bool, np.bool_))
           or not isinstance(value, (int, np.integer)) or value < 0 for value in counts):
        raise ValueError("TP, FP, TN, FN phải là số nguyên không âm.")
    tp, fp, tn, fn = map(int, counts)
    total = tp + fp + tn + fn
    return {
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }
