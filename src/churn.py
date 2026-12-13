"""Tạo dữ liệu rời bỏ và cây quyết định phân loại tự viết bằng NumPy."""

import numpy as np
import pandas as pd

from src.ml import (
    _label_vector, _numeric_array, _validate_scaler_method,
    classification_metrics, confusion_matrix, fit_scaler,
    stratified_kfold_indices, transform_scaler,
)


# Phân biệt standardize không được truyền và standardize=True được truyền rõ ràng.
_STANDARDIZE_UNSET = object()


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


def _gini_from_counts(counts):
    """Gini thấp khi một nhóm khách chủ yếu cùng nhãn ở lại hoặc rời bỏ."""
    proportions = counts / counts.sum(axis=-1, keepdims=True)
    return 1.0 - np.sum(proportions ** 2, axis=-1)


def gini_impurity(y):
    """Gini = 1 - tổng bình phương tỉ lệ lớp; nhóm khách thuần một lớp có Gini=0."""
    labels = _label_vector(y, "Nhãn")
    _, counts = np.unique(labels, return_counts=True)
    return float(_gini_from_counts(counts))


def _entropy_from_counts(counts):
    """Entropy cơ số 2 đo độ lẫn nhãn; lớp có 0 mẫu đóng góp 0, không log(0)."""
    proportions = counts / counts.sum(axis=-1, keepdims=True)
    logarithms = np.zeros_like(proportions, dtype=float)
    np.log2(proportions, out=logarithms, where=proportions > 0)
    return -np.sum(proportions * logarithms, axis=-1)


def entropy_impurity(y):
    """Nhóm khách thuần có entropy 0; chia cây tìm mức giảm entropy (information gain)."""
    labels = _label_vector(y, "Nhãn")
    _, counts = np.unique(labels, return_counts=True)
    return float(_entropy_from_counts(counts))


def _tree_features(X):
    """Chuyển đặc trưng khách sang float và chặn dữ liệu thiếu trước khi hỏi điều kiện."""
    try:
        values = np.asarray(X, dtype=float)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("X phải chứa số hợp lệ, không có giá trị thiếu hoặc chữ.") from error
    if values.size == 0:
        raise ValueError("X rỗng; cần ít nhất một mẫu và một đặc trưng.")
    if values.ndim != 2:
        raise ValueError("X phải là mảng hai chiều: mỗi hàng là một khách.")
    if not np.isfinite(values).all():
        raise ValueError("X không được chứa giá trị thiếu, NaN hoặc vô hạn.")
    return values


class DecisionTree:
    """Hỏi các câu như 'khách chưa mua quá bao nhiêu ngày?' để giảm độ tạp.

    Tại mỗi nút, tính các ngưỡng bằng số đếm lớp cộng dồn, chọn mức giảm
    Gini hoặc entropy lớn nhất. Hòa trong sai số 1e-12 thì ưu tiên đặc trưng rồi ngưỡng
    nhỏ hơn. Lá dự đoán lớp đông nhất, hòa thì chọn nhãn nhỏ hơn.
    """

    def __init__(self, max_depth=5, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, seed=42, criterion="gini"):
        """Giới hạn độ sâu và số mẫu để cây không học thuộc nhóm khách quá nhỏ."""
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.criterion = criterion
        self.root_ = None
        self._validate_parameters()

    def _validate_parameters(self, n_features=None):
        """Kiểm tra giới hạn câu hỏi để báo lỗi tiếng Việt trước khi học cây."""
        if not isinstance(self.criterion, str) or self.criterion not in ("gini", "entropy"):
            raise ValueError("criterion phải là 'gini' hoặc 'entropy'.")
        for name, value, minimum in (
            ("max_depth", self.max_depth, 0),
            ("min_samples_split", self.min_samples_split, 2),
            ("min_samples_leaf", self.min_samples_leaf, 1),
            ("seed", self.seed, 0),
        ):
            if name == "max_depth" and value is None:
                continue
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, np.integer)) or value < minimum):
                raise ValueError(f"{name} phải là số nguyên lớn hơn hoặc bằng {minimum}.")
        choice = self.max_features
        if choice is None or (isinstance(choice, str) and choice == "sqrt"):
            return
        if (isinstance(choice, (bool, np.bool_))
                or not isinstance(choice, (int, np.integer)) or choice < 1
                or (n_features is not None and choice > n_features)):
            raise ValueError("max_features phải là None, 'sqrt', hoặc số nguyên từ 1 đến số đặc trưng.")

    def fit(self, X, y):
        """Học câu hỏi từ tập train; không nhìn tập test khi chọn phép chia."""
        self.root_ = None
        values = _tree_features(X)
        if isinstance(y, (pd.Series, pd.Index)):
            y = y.tolist()
        labels = _label_vector(y, "Nhãn huấn luyện")
        if len(values) != len(labels):
            raise ValueError("X và y phải có cùng số mẫu.")
        self.n_features_in_ = values.shape[1]
        self._validate_parameters(self.n_features_in_)
        self.classes_, encoded = np.unique(labels, return_inverse=True)
        self.max_depth_ = 50 if self.max_depth is None else int(self.max_depth)
        self.max_features_ = (self.n_features_in_ if self.max_features is None else
                              max(1, int(np.sqrt(self.n_features_in_)))
                              if self.max_features == "sqrt" else int(self.max_features))
        self.n_samples_ = len(values)
        self.feature_importances_ = np.zeros(self.n_features_in_, dtype=float)
        self._rng = np.random.default_rng(self.seed)
        self.root_ = self._grow(values, encoded, depth=0)
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        return self

    def _impurity_from_counts(self, counts):
        """Chọn Gini mặc định hoặc entropy, dùng chung cách tìm điểm chia liên tục."""
        return _gini_from_counts(counts) if self.criterion == "gini" else _entropy_from_counts(counts)

    def _best_split(self, X, y, counts, parent_impurity):
        """Đếm lớp cộng dồn cho mọi ngưỡng, tránh lặp Python qua từng khách."""
        n_samples = len(y)
        features = np.sort(self._rng.choice(
            self.n_features_in_, size=self.max_features_, replace=False
        ))
        best = None
        for feature in features:
            order = np.argsort(X[:, feature], kind="stable")
            sorted_values = X[order, feature]
            sizes = np.arange(1, n_samples)
            valid = ((sorted_values[:-1] < sorted_values[1:])
                     & (sizes >= self.min_samples_leaf)
                     & (n_samples - sizes >= self.min_samples_leaf))
            positions = np.flatnonzero(valid)
            if not len(positions):
                continue
            one_hot = np.eye(len(self.classes_), dtype=np.int64)[y[order]]
            left_counts = np.cumsum(one_hot, axis=0)[positions]
            right_counts = counts - left_counts
            left_sizes = sizes[positions]
            right_sizes = n_samples - left_sizes
            weighted = (left_sizes * self._impurity_from_counts(left_counts)
                        + right_sizes * self._impurity_from_counts(right_counts)) / n_samples
            gains = parent_impurity - weighted
            maximum = gains.max()
            # Các ngưỡng theo thứ tự tăng dần: lấy ngưỡng đầu khi hòa mức giảm.
            tied = np.flatnonzero((np.abs(gains - maximum) <= 1e-12) & (gains > 1e-12))
            if not len(tied):
                continue
            candidate = int(tied[0])
            gain = float(gains[candidate])
            if gain <= 1e-12 or (best is not None and gain <= best[2] + 1e-12):
                continue
            position = positions[candidate]
            low, high = sorted_values[position], sorted_values[position + 1]
            threshold = low / 2.0 + high / 2.0
            # Hai float liền kề có thể không biểu diễn được trung điểm khác high.
            if threshold >= high:
                threshold = low
            best = (int(feature), float(threshold), gain)
        return best

    def _grow(self, X, y, depth):
        """Tách nhóm khách cho đến khi thuần, đủ sâu hoặc không còn câu hỏi hữu ích."""
        counts = np.bincount(y, minlength=len(self.classes_))
        impurity = float(self._impurity_from_counts(counts))
        node = {
            "n_samples": len(y), "counts": counts,
            "prediction": self.classes_[np.argmax(counts)],
            "probabilities": counts / len(y), "gini": float(_gini_from_counts(counts)),
            "impurity": impurity, "criterion": self.criterion,
            "feature": None, "threshold": None, "left": None, "right": None,
        }
        if (np.count_nonzero(counts) == 1 or depth >= self.max_depth_
                or len(y) < self.min_samples_split
                or len(y) < 2 * self.min_samples_leaf):
            return node
        split = self._best_split(X, y, counts, impurity)
        if split is None:
            return node
        feature, threshold, gain = split
        left = X[:, feature] <= threshold
        node["feature"], node["threshold"] = feature, threshold
        self.feature_importances_[feature] += gain * len(y) / self.n_samples_
        node["left"] = self._grow(X[left], y[left], depth + 1)
        node["right"] = self._grow(X[~left], y[~left], depth + 1)
        return node

    def _check_fitted(self):
        """Không dự đoán khi cây chưa học dữ liệu khách hàng."""
        if self.root_ is None:
            raise ValueError("Cần gọi fit trước khi dùng cây để dự đoán hoặc mô tả.")

    def predict_proba(self, X):
        """Trả tỉ lệ từng lớp trong lá, các cột theo classes_, không phải xác suất chắc chắn."""
        self._check_fitted()
        values = _tree_features(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Số cột của X khi dự đoán phải bằng số đặc trưng lúc huấn luyện.")
        probabilities = np.empty((len(values), len(self.classes_)), dtype=float)
        for index, row in enumerate(values):
            node = self.root_
            while node["feature"] is not None:
                node = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            probabilities[index] = node["probabilities"]
        return probabilities

    def predict(self, X):
        """Chọn lớp đông nhất trong lá; classes_ tăng dần giúp xử lý hòa xác định."""
        self._check_fitted()
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]

    def get_depth(self):
        """Đếm số câu hỏi dài nhất từ gốc đến lá; cây một lá có độ sâu 0."""
        self._check_fitted()
        return self._depth(self.root_)

    def _depth(self, node):
        """Đo số tầng để kiểm tra giới hạn độ phức tạp của cây."""
        return 0 if node["feature"] is None else 1 + max(self._depth(node["left"]), self._depth(node["right"]))

    def get_n_leaves(self):
        """Đếm nhóm quyết định cuối cùng mà cây dùng để phân loại khách."""
        self._check_fitted()
        return self._n_leaves(self.root_)

    def _n_leaves(self, node):
        """Cộng số lá ở hai nhánh để mô tả độ phức tạp của cây."""
        return 1 if node["feature"] is None else self._n_leaves(node["left"]) + self._n_leaves(node["right"])

    def describe_tree(self, feature_names):
        """Diễn giải câu hỏi và dự đoán bằng tên đặc trưng để chủ shop đọc được."""
        self._check_fitted()
        if isinstance(feature_names, str):
            raise ValueError("Cần danh sách tên đặc trưng, không phải một chuỗi.")
        try:
            names = list(feature_names)
        except TypeError as error:
            raise ValueError("Cần danh sách tên đặc trưng.") from error
        if len(names) != self.n_features_in_:
            raise ValueError("Số tên đặc trưng phải bằng số cột đã huấn luyện.")
        lines = []
        self._describe(self.root_, names, 0, lines)
        return "\n".join(lines)

    def _describe(self, node, names, indent, lines):
        """Thụt dòng theo nhánh để câu hỏi gom khách dễ thuyết trình."""
        prefix = "  " * indent
        if node["feature"] is None:
            lines.append(f"{prefix}Lá: dự đoán lớp {node['prediction']}, số mẫu {node['n_samples']}.")
            return
        name, threshold = names[node["feature"]], node["threshold"]
        lines.append(f"{prefix}Nếu {name} <= {threshold:g} thì:")
        self._describe(node["left"], names, indent + 1, lines)
        lines.append(f"{prefix}Ngược lại ({name} > {threshold:g}):")
        self._describe(node["right"], names, indent + 1, lines)


def bootstrap_indices(n, rng):
    """Lấy n khách có hoàn lại: một khách có thể được chọn nhiều lần cho một cây."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("Số mẫu bootstrap n phải là số nguyên lớn hơn hoặc bằng 1.")
    if not isinstance(rng, np.random.Generator):
        raise ValueError("rng phải là bộ sinh numpy.random.default_rng.")
    return rng.integers(0, n, size=n)


def majority_vote(pred_matrix, classes):
    """Nhiều cây bỏ phiếu theo nhãn giúp giảm phụ thuộc một cây riêng lẻ.

    Trả (nhãn thắng, tỉ lệ phiếu), cột tỉ lệ theo đúng thứ tự classes.
    Hòa phiếu chọn nhãn nhỏ hơn, kể cả khi classes không được sắp xếp.
    """
    try:
        predictions = np.asarray(pred_matrix)
    except (TypeError, ValueError) as error:
        raise ValueError("Ma trận phiếu phải có dạng số cây x số mẫu.") from error
    if predictions.ndim != 2 or predictions.size == 0:
        raise ValueError("Ma trận phiếu phải có dạng số cây x số mẫu và không rỗng.")
    labels = _label_vector(classes, "Danh sách lớp")
    flattened = _label_vector(predictions.reshape(-1), "Phiếu dự đoán")
    if len(np.unique(labels)) != len(labels):
        raise ValueError("Danh sách lớp không được trùng nhãn.")
    if ((flattened.dtype.kind in "US") != (labels.dtype.kind in "US")
            or not np.isin(predictions, labels).all()):
        raise ValueError("Phiếu dự đoán có nhãn không nằm trong danh sách lớp.")
    counts = np.column_stack([(predictions == label).sum(axis=0) for label in labels])
    proportions = counts / len(predictions)
    sorted_columns = np.argsort(labels, kind="stable")
    winners = sorted_columns[np.argmax(counts[:, sorted_columns], axis=1)]
    return labels[winners], proportions


class RandomForest:
    """Gom các DecisionTree bỏ phiếu để dự đoán ổn định hơn một cây riêng lẻ.

    Bootstrap cho mỗi cây một mẫu khách khác nhau. Chỉ xét một phần đặc trưng
    ở mỗi lần chia giúp các cây bớt giống nhau, nhờ đó phiếu ít phụ thuộc vào
    cùng một câu hỏi. Số cây và độ sâu luôn bị giới hạn để kiểm soát thời gian.
    """

    def __init__(self, n_estimators=25, max_depth=5, min_samples_split=2,
                 min_samples_leaf=1, max_features="sqrt", bootstrap=True, seed=42, criterion="gini"):
        """Đặt số cây, giới hạn độ sâu và cách lấy mẫu để rừng không học không giới hạn."""
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.criterion = criterion
        self.seed = seed
        self.estimators_ = []
        self._is_fitted = False
        self._validate_parameters()

    def _new_tree(self, seed):
        """Dùng lại DecisionTree, truyền cùng tiêu chí Gini/entropy cho mọi cây."""
        return DecisionTree(
            max_depth=self.max_depth, min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf, max_features=self.max_features,
            seed=seed, criterion=self.criterion,
        )

    def _validate_parameters(self, n_features=None):
        """Chặn cấu hình quá lớn và dùng kiểm tra tham số của DecisionTree."""
        for name, value, maximum in (
            ("n_estimators", self.n_estimators, 200), ("max_depth", self.max_depth, 20),
        ):
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, np.integer)) or not 1 <= value <= maximum):
                raise ValueError(f"{name} phải là số nguyên từ 1 đến {maximum}; không chấp nhận None.")
        if not isinstance(self.bootstrap, (bool, np.bool_)):
            raise ValueError("bootstrap phải là True hoặc False.")
        self._new_tree(self.seed)._validate_parameters(n_features)

    def fit(self, X, y):
        """Học rừng trên train và chấm OOB bằng cây chưa từng thấy từng khách đó."""
        self._is_fitted = False
        self.estimators_ = []
        self.oob_score_ = None
        values = _tree_features(X)
        if isinstance(y, (pd.Series, pd.Index)):
            y = y.tolist()
        labels = _label_vector(y, "Nhãn huấn luyện")
        if len(values) != len(labels):
            raise ValueError("X và y phải có cùng số mẫu.")
        self.n_features_in_ = values.shape[1]
        self._validate_parameters(self.n_features_in_)
        self.classes_ = np.unique(labels)
        rng = np.random.default_rng(self.seed)
        # Sinh toàn bộ kế hoạch ngẫu nhiên trước khi huấn luyện bất kỳ cây nào.
        self.tree_seeds_ = rng.integers(0, np.iinfo(np.int32).max, size=self.n_estimators)
        self.estimators_samples_ = [
            bootstrap_indices(len(values), rng) if self.bootstrap else np.arange(len(values))
            for _ in range(self.n_estimators)
        ]
        for tree_seed, indices in zip(self.tree_seeds_, self.estimators_samples_):
            tree = self._new_tree(int(tree_seed)).fit(values[indices], labels[indices])
            self.estimators_.append(tree)
        self.feature_importances_ = np.mean(
            [tree.feature_importances_ for tree in self.estimators_], axis=0
        )
        total = self.feature_importances_.sum()
        if total > 0:
            self.feature_importances_ /= total
        self.oob_counts_ = np.zeros(len(values), dtype=int)
        self.oob_decision_function_ = np.full((len(values), len(self.classes_)), np.nan)
        if self.bootstrap:
            self._compute_oob(values, labels)
        self._is_fitted = True
        return self

    def _compute_oob(self, X, y):
        """Chỉ cây không lấy khách vào bootstrap mới được bỏ phiếu đánh giá khách đó."""
        votes = np.zeros((len(X), len(self.classes_)), dtype=int)
        for tree, sampled in zip(self.estimators_, self.estimators_samples_):
            absent = np.ones(len(X), dtype=bool)
            absent[sampled] = False
            indices = np.flatnonzero(absent)
            if not len(indices):
                continue
            predictions = tree.predict(X[indices])
            for column, label in enumerate(self.classes_):
                votes[indices, column] += predictions == label
        self.oob_counts_ = votes.sum(axis=1)
        covered = self.oob_counts_ > 0
        if covered.any():
            self.oob_decision_function_[covered] = votes[covered] / self.oob_counts_[covered, None]
            predictions = self.classes_[np.argmax(votes[covered], axis=1)]
            self.oob_score_ = float(np.mean(predictions == y[covered]))

    def _check_fitted(self):
        """Không cho dự đoán trước khi các cây đã được huấn luyện đầy đủ."""
        if not self._is_fitted:
            raise ValueError("Cần gọi fit trước khi dùng RandomForest để dự đoán.")

    def predict_proba(self, X):
        """Trả tỉ lệ phiếu của từng lớp theo classes_, không lấy trung bình xác suất lá."""
        self._check_fitted()
        values = _tree_features(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Số cột của X khi dự đoán phải bằng số đặc trưng lúc huấn luyện.")
        predictions = np.stack([tree.predict(values) for tree in self.estimators_])
        return majority_vote(predictions, self.classes_)[1]

    def predict(self, X):
        """Lớp nhiều phiếu nhất thắng; classes_ tăng dần nên hòa chọn nhãn nhỏ hơn."""
        self._check_fitted()
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class KNNClassifier:
    """Dự đoán khách mới dựa trên những khách cũ giống họ nhất.

    KNN đo khoảng cách nên phải chuẩn hóa để chi tiêu lớn không lấn số đơn.
    Chỉ học tham số chuẩn hóa từ train; không tính lại trên khách cần dự đoán.
    Khoảng cách được xử lý theo khối, không lặp Python trên từng cặp khách.
    """

    def __init__(self, k=5, weights="uniform", standardize=_STANDARDIZE_UNSET,
                 chunk_size=500, *, normalization=None):
        """Chọn chuẩn hóa mới hoặc giữ cách cũ: standardize mặc định tương đương True.

        Khi truyền normalization mà bỏ standardize, dùng normalization.
        Nếu truyền rõ cả hai thì True chỉ khớp zscore, False chỉ khớp none.
        """
        self.k = k
        self.weights = weights
        self._standardize_explicit = standardize is not _STANDARDIZE_UNSET
        self.standardize = True if not self._standardize_explicit else standardize
        self.normalization = normalization
        self.chunk_size = chunk_size
        self._is_fitted = False
        self._validate_parameters()

    def _validate_parameters(self):
        """Chặn cấu hình sai trước khi chọn khách láng giềng để bỏ phiếu."""
        self._validate_neighbor_count(self.k, name="k")
        if not isinstance(self.weights, str) or self.weights not in ("uniform", "distance"):
            raise ValueError("weights phải là 'uniform' hoặc 'distance'.")
        if not isinstance(self.standardize, (bool, np.bool_)):
            raise ValueError("standardize phải là True hoặc False.")
        if self.normalization is not None:
            _validate_scaler_method(self.normalization)
            legacy_method = "zscore" if self.standardize else "none"
            if self._standardize_explicit and self.normalization != legacy_method:
                raise ValueError("Mâu thuẫn giữa standardize và normalization: True chỉ khớp 'zscore', False chỉ khớp 'none'.")
        if (isinstance(self.chunk_size, (bool, np.bool_))
                or not isinstance(self.chunk_size, (int, np.integer)) or self.chunk_size < 1):
            raise ValueError("chunk_size phải là số nguyên lớn hơn hoặc bằng 1.")

    def _validate_neighbor_count(self, count, n_train=None, name="n_neighbors"):
        """Số láng giềng phải dương và không nhiều hơn số khách train."""
        if (isinstance(count, (bool, np.bool_))
                or not isinstance(count, (int, np.integer)) or count < 1):
            raise ValueError(f"{name} phải là số nguyên lớn hơn hoặc bằng 1.")
        if n_train is not None and count > n_train:
            raise ValueError(f"{name} không được lớn hơn số mẫu train ({n_train}).")

    def fit(self, X, y):
        """Lưu khách train và tham số scaler của train, không học từ tập test."""
        self._is_fitted = False
        self._validate_parameters()
        values = _tree_features(X)
        if isinstance(y, (pd.Series, pd.Index)):
            y = y.tolist()
        labels = _label_vector(y, "Nhãn huấn luyện")
        if len(values) != len(labels):
            raise ValueError("X và y phải có cùng số mẫu.")
        self._validate_neighbor_count(self.k, len(values), name="k")
        self.n_features_in_ = values.shape[1]
        self.classes_, self._encoded_labels = np.unique(labels, return_inverse=True)
        self.y_train_ = labels.copy()
        self.normalization_ = (self.normalization if self.normalization is not None
                               else "zscore" if self.standardize else "none")
        self.standardize_ = self.normalization_ != "none"
        self.scaler_params_ = fit_scaler(values, self.normalization_)
        self.X_train_ = transform_scaler(values, self.scaler_params_, self.normalization_)
        # Giữ các thuộc tính z-score cũ cho mã gọi/test đã có.
        self.mean_, self.std_ = None, None
        if self.normalization_ == "zscore":
            self.mean_, self.std_ = self.scaler_params_["mean"], self.scaler_params_["std"]
        self._is_fitted = True
        return self

    def _check_fitted(self):
        """Không tìm láng giềng khi chưa lưu dữ liệu khách train."""
        if not self._is_fitted:
            raise ValueError("Cần gọi fit trước khi dùng KNN để dự đoán hoặc tìm láng giềng.")

    def _squared_distance_block(self, block):
        """Vector hóa theo cặp khách, cộng theo cột để tránh mảng khối x train x cột."""
        squared = np.zeros((len(block), len(self.X_train_)), dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            for feature in range(self.n_features_in_):
                difference = block[:, feature, None] - self.X_train_[None, :, feature]
                squared += difference * difference
        if not np.isfinite(squared).all():
            raise ValueError("Giá trị quá lớn để tính khoảng cách; hãy chuẩn hóa dữ liệu.")
        return squared

    def kneighbors(self, X, n_neighbors=None):
        """Trả khoảng cách và chỉ số train gần đến xa; hòa ưu tiên chỉ số train nhỏ."""
        self._check_fitted()
        count = self.k if n_neighbors is None else n_neighbors
        self._validate_neighbor_count(count, len(self.X_train_))
        values = _tree_features(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Số cột của X khi dự đoán phải bằng số đặc trưng lúc huấn luyện.")
        values = transform_scaler(values, self.scaler_params_, self.normalization_)
        distances = np.empty((len(values), count), dtype=float)
        indices = np.empty((len(values), count), dtype=int)
        for start in range(0, len(values), self.chunk_size):
            stop = min(start + self.chunk_size, len(values))
            squared = self._squared_distance_block(values[start:stop])
            nearest = np.argsort(squared, axis=1, kind="stable")[:, :count]
            indices[start:stop] = nearest
            distances[start:stop] = np.sqrt(np.take_along_axis(squared, nearest, axis=1))
        return distances, indices

    def predict_proba(self, X):
        """Tỉ lệ phiếu từng lớp theo classes_; láng giềng trùng điểm được ưu tiên tuyệt đối."""
        distances, indices = self.kneighbors(X)
        if self.weights == "uniform":
            weights = np.ones_like(distances)
        else:
            zero = distances == 0
            has_zero = zero.any(axis=1, keepdims=True)
            # Phiếu tỉ lệ 1/d; chia chung cho 1/d_min để tránh tràn số khi d rất nhỏ.
            # Nhân cùng hệ số trong một hàng không đổi tỉ lệ phiếu sau chuẩn hóa.
            weights = np.divide(
                distances.min(axis=1, keepdims=True), distances,
                out=np.zeros_like(distances), where=distances > 0,
            )
            weights = np.where(has_zero, zero.astype(float), weights)
        neighbor_labels = self._encoded_labels[indices]
        votes = np.column_stack([
            np.sum(weights * (neighbor_labels == column), axis=1)
            for column in range(len(self.classes_))
        ])
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, X):
        """Chọn lớp nhiều phiếu nhất; hòa thì nhãn nhỏ hơn nhờ classes_ tăng dần."""
        self._check_fitted()
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class MajorityClassifier:
    """Mốc so sánh đơn giản: luôn đoán lớp đông nhất trong khách train."""

    def __init__(self):
        """Chưa có nhãn phổ biến cho đến khi học tập train."""
        self._is_fitted = False

    def fit(self, X, y):
        """Chỉ tính tỉ lệ lớp từ train, không nhìn nhãn của khách test."""
        self._is_fitted = False
        values = _tree_features(X)
        if isinstance(y, (pd.Series, pd.Index)):
            y = y.tolist()
        labels = _label_vector(y, "Nhãn huấn luyện")
        if len(values) != len(labels):
            raise ValueError("X và y phải có cùng số mẫu.")
        self.n_features_in_ = values.shape[1]
        self.classes_, counts = np.unique(labels, return_counts=True)
        self.class_probabilities_ = counts / len(labels)
        self.majority_class_ = self.classes_[np.argmax(counts)]
        self._is_fitted = True
        return self

    def predict_proba(self, X):
        """Mọi khách mới nhận cùng tỉ lệ lớp đã quan sát trong train."""
        if not self._is_fitted:
            raise ValueError("Cần gọi fit trước khi dùng MajorityClassifier để dự đoán.")
        values = _tree_features(X)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Số cột của X khi dự đoán phải bằng số đặc trưng lúc huấn luyện.")
        return np.tile(self.class_probabilities_, (len(values), 1))

    def predict(self, X):
        """Đoán lớp đông nhất; hòa thì chọn nhãn nhỏ hơn nhờ classes_ tăng dần."""
        probabilities = self.predict_proba(X)
        return self.classes_[np.argmax(probabilities, axis=1)]


def summarize_values(values):
    """Trung bình và độ lệch chuẩn mẫu cho thấy kết quả thay đổi giữa các fold."""
    array = _numeric_array(values, "Các giá trị cần tóm tắt")
    if array.ndim != 1:
        raise ValueError("Các giá trị cần tóm tắt phải là mảng một chiều.")
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def cross_validate_models(X, y, model_factories, n_splits=5, seed=42):
    """Cho mỗi khách làm test một lần, mọi mô hình dùng cùng fold phân tầng.

    Tạo mô hình mới cho mỗi fold. X được chia nguyên thang đo; mọi bước học,
    kể cả min-max của KNN, chỉ được chạy trong fit trên train của fold đó.
    Đánh giá nhị phân với nhãn rời bỏ 1 bằng các độ đo sẵn có trong ml.py.
    Trả (bảng theo fold, bảng tóm tắt). Std dùng ddof=1; pooled là độ đo
    từ ma trận cộng dồn, không phải trung bình không trọng số giữa các fold.
    """
    values = _tree_features(X)
    if isinstance(y, (pd.Series, pd.Index)):
        y = y.tolist()
    labels = _label_vector(y, "Nhãn y")
    if len(values) != len(labels):
        raise ValueError("X và y phải có cùng số mẫu.")
    if not isinstance(model_factories, dict) or not model_factories:
        raise ValueError("model_factories phải là từ điển không rỗng.")
    for name, factory in model_factories.items():
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tên mô hình không được rỗng.")
        if not callable(factory):
            raise ValueError(f"Factory của mô hình {name!r} không gọi được.")
    folds = stratified_kfold_indices(labels, n_splits=n_splits, seed=seed)
    metrics = ("accuracy", "precision", "recall", "f1")
    count_names = ("TP", "FP", "TN", "FN")
    rows, created_models = [], []
    for fold, (train, test) in enumerate(folds, 1):
        for name, factory in model_factories.items():
            try:
                model = factory()
            except Exception as error:
                raise ValueError(f"Không gọi được factory của mô hình {name!r}; cần hàm không đối số.") from error
            if not callable(getattr(model, "fit", None)) or not callable(getattr(model, "predict", None)):
                raise ValueError(f"Mô hình {name!r} phải có phương thức fit và predict gọi được.")
            if any(model is previous for previous in created_models):
                raise ValueError(f"Factory của {name!r} phải tạo mô hình mới cho mỗi fold.")
            created_models.append(model)
            try:
                model.fit(values[train], labels[train])
                predictions = model.predict(values[test])
                matrix = confusion_matrix(labels[test], predictions)
            except Exception as error:
                raise ValueError(f"Mô hình {name!r} lỗi tại fold {fold}: {error}") from error
            rows.append({
                "model": name, "fold": fold, "n_test": len(test),
                **classification_metrics(matrix), **matrix,
            })
    by_fold = pd.DataFrame(rows)
    baseline = (by_fold.loc[by_fold.model == "baseline"].set_index("fold")["accuracy"]
                if "baseline" in model_factories else None)
    summary_rows = []
    for name in model_factories:
        records = by_fold.loc[by_fold.model == name]
        summary = {"model": name}
        for metric in metrics:
            mean, std = summarize_values(records[metric].to_numpy())
            summary[f"{metric}_mean"], summary[f"{metric}_std"] = mean, std
        pooled_matrix = {key: int(records[key].sum()) for key in count_names}
        summary.update(pooled_matrix)
        summary.update({f"pooled_{key}": value for key, value in classification_metrics(pooled_matrix).items()})
        summary["folds_beating_baseline"] = (
            _count_baseline_wins(records.accuracy.to_numpy(), baseline.reindex(records.fold).to_numpy())
            if baseline is not None else pd.NA
        )
        summary_rows.append(summary)
    return by_fold, pd.DataFrame(summary_rows)


def default_model_factories(seed=42, *, max_depth=3, n_estimators=25, k=5, criterion="gini"):
    """Bốn mô hình với tham số cố định trước, không chọn theo kết quả kiểm tra chéo.

    KNN dùng min-max bên trong fit của từng fold, tránh rò rỉ thông tin test.
    """
    if (isinstance(seed, (bool, np.bool_))
            or not isinstance(seed, (int, np.integer)) or seed < 0):
        raise ValueError("Seed phải là số nguyên không âm.")
    return {
        "baseline": lambda: MajorityClassifier(),
        "DecisionTree": lambda: DecisionTree(max_depth=max_depth, seed=seed, criterion=criterion),
        "RandomForest": lambda: RandomForest(n_estimators=n_estimators, max_depth=max_depth, seed=seed, criterion=criterion),
        "KNN": lambda: KNNClassifier(k=k, weights="uniform", normalization="minmax"),
    }


def _count_baseline_wins(accuracies, baseline):
    """So đúng từng fold, chỉ tính thắng khi accuracy lớn hơn để không tính hòa."""
    return int(np.count_nonzero(np.asarray(accuracies) > np.asarray(baseline)))


def compare_with_baseline(fold_accuracies, baseline_name="Baseline", win_ratio=0.8):
    """Xét cả trung bình và số fold thắng để tránh kết luận từ một fold may mắn."""
    if not isinstance(fold_accuracies, dict) or baseline_name not in fold_accuracies:
        raise ValueError("Thiếu baseline trong bảng accuracy theo fold.")
    if (isinstance(win_ratio, (bool, np.bool_))
            or not isinstance(win_ratio, (int, float, np.number))
            or not 0 < win_ratio <= 1):
        raise ValueError("win_ratio phải lớn hơn 0 và nhỏ hơn hoặc bằng 1.")
    arrays = {}
    for name, values in fold_accuracies.items():
        array = _numeric_array(values, "Danh sách accuracy theo fold")
        if array.ndim != 1 or ((array < 0) | (array > 1)).any():
            raise ValueError("Accuracy phải là danh sách một chiều có giá trị từ 0 đến 1.")
        arrays[name] = array
    baseline = arrays[baseline_name]
    if any(len(values) != len(baseline) for values in arrays.values()):
        raise ValueError("Số fold của các mô hình phải bằng nhau.")
    baseline_mean = summarize_values(baseline)[0]
    rows = []
    for name, values in arrays.items():
        if name == baseline_name:
            continue
        mean = summarize_values(values)[0]
        wins = _count_baseline_wins(values, baseline)
        verdict = ("Không hơn baseline" if mean <= baseline_mean else
                   "Hơn baseline" if wins / len(baseline) >= win_ratio else
                   "Chưa chắc hơn baseline")
        rows.append(dict(model=name, mean_accuracy=mean, baseline_mean=baseline_mean,
                         diff=mean - baseline_mean, wins=wins, folds=len(baseline), verdict=verdict))
    return pd.DataFrame(rows, columns=[
        "model", "mean_accuracy", "baseline_mean", "diff", "wins", "folds", "verdict",
    ])


def ranking_stability(mean_accuracy_by_seed, baseline_name="Baseline"):
    """So các seed và loại baseline khi chọn mô hình tốt nhất để thấy độ ổn định.

    Trả (bảng accuracy có chỉ mục seed, Series best_model, consistent, Series spread).
    Khi hòa, tên mô hình theo thứ tự chữ cái quyết định kết quả tái lập.
    """
    if not isinstance(mean_accuracy_by_seed, dict) or not mean_accuracy_by_seed:
        raise ValueError("Bảng accuracy theo seed không được rỗng.")
    models = None
    for values in mean_accuracy_by_seed.values():
        if not isinstance(values, dict) or not values:
            raise ValueError("Mỗi seed cần tập mô hình không rỗng.")
        if models is None:
            models = set(values)
        if set(values) != models:
            raise ValueError("Các seed phải có cùng tập mô hình.")
        array = _numeric_array(list(values.values()), "Accuracy theo seed")
        if ((array < 0) | (array > 1)).any():
            raise ValueError("Accuracy phải nằm trong khoảng từ 0 đến 1.")
    candidates = sorted(models - {baseline_name})
    if not candidates:
        raise ValueError("Cần ít nhất một mô hình khác baseline để xếp hạng.")
    table = pd.DataFrame.from_dict(mean_accuracy_by_seed, orient="index").rename_axis("seed")
    best_model = table[candidates].idxmax(axis=1).rename("best_model")
    spread = (table.max() - table.min()).rename("spread")
    return table, best_model, bool(best_model.nunique() == 1), spread
