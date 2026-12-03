"""Kiểm tra đặc trưng, nhãn và biên cửa sổ bằng lịch sử mua nhỏ."""

import numpy as np
import pandas as pd
import pytest

from src.churn import DecisionTree, build_churn_dataset, default_cutoff, gini_impurity
from src.ml import classification_metrics, confusion_matrix


@pytest.fixture
def orders():
    """A,D mua lại trong cửa sổ; B,E rời bỏ; C chỉ xuất hiện sau chốt."""
    return pd.DataFrame([
        ["A", "O1", "2025-01-10", "P1", 100000],
        ["A", "O2", "2025-02-20", "P2", 50000],
        ["A", "O3", "2025-03-10", "P3", 30000],
        ["B", "O4", "2025-01-05", "P1", 80000],
        ["C", "O5", "2025-03-15", "P1", 20000],
        ["D", "O6", "2025-02-01", "P1", 40000],
        ["D", "O7", "2025-03-01", "P2", 25000],
        ["E", "O8", "2025-02-10", "P1", 60000],
        ["E", "O9", "2025-03-31", "P2", 10000],
    ], columns=["khach", "don", "ngay", "hang", "tien"])


@pytest.fixture
def columns():
    """Truyền mọi tên cột để kiểm tra không phụ thuộc dữ liệu mẫu."""
    return dict(customer_col="khach", order_col="don", date_col="ngay", product_col="hang", total_col="tien")


def test_churn_hand_calculated(orders, columns):
    """Ngày chốt 1/3, kết thúc 31/3: đúng RFM và nhãn của A,B,D,E, bỏ C."""
    original = orders.copy(deep=True)
    result = build_churn_dataset(orders, "2025-03-01", horizon_days=30, **columns).set_index("khach")
    expected = pd.DataFrame({
        "recency": [9, 55, 28, 19], "frequency": [2, 1, 1, 1],
        "monetary": [150000, 80000, 40000, 60000],
        "avg_order_value": [75000.0, 80000.0, 40000.0, 60000.0],
        "n_products": [2, 1, 1, 1], "tenure_days": [50, 55, 28, 19],
        "churn": [0, 1, 0, 1],
    }, index=pd.Index(["A", "B", "D", "E"], name="khach"))
    pd.testing.assert_frame_equal(result, expected)
    assert "C" not in result.index
    assert result.attrs["window_end"] == pd.Timestamp("2025-03-31")
    pd.testing.assert_frame_equal(orders, original)


def test_no_feature_leakage_when_future_rows_deleted(orders, columns):
    """Xóa lần mua lại A,D chỉ đổi nhãn; giữ mốc 31/3 để cửa sổ vẫn đủ dữ liệu."""
    baseline = build_churn_dataset(orders, "2025-03-01", horizon_days=30, **columns)
    # O9 nằm ở biên ngoài cửa sổ, giữ để xác nhận đủ thời gian quan sát.
    reduced = orders[~orders["don"].isin(["O3", "O5", "O7"])]
    result = build_churn_dataset(reduced, "2025-03-01", horizon_days=30, **columns)
    pd.testing.assert_frame_equal(baseline.drop(columns="churn"), result.drop(columns="churn"))
    assert baseline.churn.tolist() == [0, 1, 0, 1]
    assert result.churn.tolist() == [1, 1, 1, 1]


def test_no_feature_leakage_when_future_rows_added(orders, columns):
    """Mua thêm món mới/tốn nhiều tiền sau chốt không thay đổi đặc trưng quá khứ."""
    baseline = build_churn_dataset(orders, "2025-03-01", horizon_days=30, **columns)
    added = pd.DataFrame([
        ["A", "O10", "2025-03-05", "NEW", 999999],
        ["B", "O11", "2025-03-09", "NEW", 500000],
        ["F", "O12", "2025-03-20", "NEW", 100000],
    ], columns=orders.columns)
    result = build_churn_dataset(pd.concat([orders, added], ignore_index=True), "2025-03-01", horizon_days=30, **columns)
    pd.testing.assert_frame_equal(baseline.drop(columns="churn"), result.drop(columns="churn"))
    assert result.churn.tolist() == [0, 0, 0, 1]
    assert "F" not in result.khach.tolist()


def test_multiple_lines_one_order(orders, columns):
    """Tách O2 thành hai dòng vẫn F=2, M=150000, giá trị đơn trung bình 75000."""
    data = orders[orders["don"] != "O2"]
    lines = pd.DataFrame([
        ["A", "O2", "2025-02-20", "P2", 30000],
        ["A", "O2", "2025-02-20", "P3", 20000],
    ], columns=orders.columns)
    result = build_churn_dataset(pd.concat([data, lines], ignore_index=True), "2025-03-01", horizon_days=30, **columns).set_index("khach")
    assert result.loc["A", "frequency"] == 2
    assert result.loc["A", "monetary"] == 150000
    assert result.loc["A", "avg_order_value"] == 75000
    assert result.loc["A", "n_products"] == 3


def test_observation_window_not_complete(orders, columns):
    """Không được gán nhãn nếu chưa quan sát đủ số ngày sau chốt."""
    with pytest.raises(ValueError, match="Cửa sổ quan sát chưa đủ dữ liệu"):
        build_churn_dataset(orders, "2025-03-10", horizon_days=30, **columns)


def test_default_cutoff_uses_full_horizon(orders, columns):
    """31/3 + 1 ngày - 30 ngày = 2/3, cửa sổ kết thúc đúng 1/4."""
    cutoff = default_cutoff(orders, date_col="ngay", horizon_days=30)
    assert cutoff == pd.Timestamp("2025-03-02")
    result = build_churn_dataset(orders, cutoff, horizon_days=30, **columns)
    assert result.attrs["window_end"] == pd.Timestamp("2025-04-01")


def test_default_horizon_is_ninety_days(orders):
    """Mặc định dành 90 ngày cuối để quan sát nhãn khách rời bỏ."""
    cutoff = default_cutoff(orders, date_col="ngay")
    assert cutoff == pd.Timestamp("2025-04-01") - pd.Timedelta(days=90)


def test_no_customers_before_cutoff(orders, columns):
    """Ngày chốt trước mọi đơn không có khách đủ điều kiện tạo đặc trưng."""
    with pytest.raises(ValueError, match="Không có khách nào có đơn trước cutoff"):
        build_churn_dataset(orders, "2025-01-01", horizon_days=30, **columns)


@pytest.mark.parametrize("horizon", [0, -1, 1.5, True])
def test_invalid_horizon(orders, columns, horizon):
    """Số ngày quan sát cần là số nguyên dương cho cả hai hàm."""
    with pytest.raises(ValueError, match="horizon_days"):
        build_churn_dataset(orders, "2025-03-01", horizon_days=horizon, **columns)
    with pytest.raises(ValueError, match="horizon_days"):
        default_cutoff(orders, date_col="ngay", horizon_days=horizon)


@pytest.mark.parametrize("column", ["khach", "don", "ngay", "hang", "tien"])
def test_missing_columns(orders, columns, column):
    """Thông báo tiếng Việt chỉ rõ cột đầu vào bị thiếu."""
    with pytest.raises(ValueError, match=f"Thiếu cột.*{column}"):
        build_churn_dataset(orders.drop(columns=column), "2025-03-01", horizon_days=30, **columns)


def test_empty_data(orders, columns):
    """Hai hàm không được tạo dữ liệu hoặc ngày chốt từ bảng rỗng."""
    with pytest.raises(ValueError, match="Dữ liệu rỗng"):
        build_churn_dataset(orders.iloc[:0], "2025-03-01", **columns)
    with pytest.raises(ValueError, match="Dữ liệu rỗng"):
        default_cutoff(orders.iloc[:0], date_col="ngay")


@pytest.mark.parametrize("cutoff", ["not-a-date", pd.NaT])
def test_invalid_cutoff(orders, columns, cutoff):
    """Ngày chốt sai hoặc thiếu không được tạo nhãn rời bỏ."""
    with pytest.raises(ValueError, match="Ngày chốt cutoff"):
        build_churn_dataset(orders, cutoff, horizon_days=30, **columns)


def test_renamed_columns(orders):
    """Đổi mọi tên cột vẫn ra cùng đặc trưng và nhãn."""
    data = orders.rename(columns={"khach": "buyer", "don": "invoice", "ngay": "date", "hang": "item", "tien": "amount"})
    result = build_churn_dataset(data, "2025-03-01", horizon_days=30,
                                 customer_col="buyer", order_col="invoice", date_col="date",
                                 product_col="item", total_col="amount")
    assert result.buyer.tolist() == ["A", "B", "D", "E"]
    assert result.churn.tolist() == [0, 1, 0, 1]


@pytest.mark.parametrize("labels,expected", [([0, 0, 0, 1], 0.375), ([0, 1], 0.5), ([1, 1, 1], 0)])
def test_gini_hand_calculated(labels, expected):
    """Đối chiếu độ bẩn nhóm khách bằng tỉ lệ lớp tính tay."""
    assert gini_impurity(labels) == pytest.approx(expected)


def test_tree_hand_calculated_threshold_tie():
    """Ngưỡng 2.5/4.5 cùng giảm 0.25, chọn 2.5 và accuracy=5/6 ở độ sâu 1."""
    X = np.arange(1, 7).reshape(-1, 1)
    y = np.array([0, 0, 1, 0, 1, 1])
    tree = DecisionTree(max_depth=1).fit(X, y)
    assert tree.root_["gini"] == pytest.approx(0.5)
    assert tree.root_["threshold"] == 2.5
    weighted = (tree.root_["left"]["gini"] * 2 + tree.root_["right"]["gini"] * 4) / 6
    assert weighted == pytest.approx(0.25)
    np.testing.assert_array_equal(tree.predict(X), [0, 0, 1, 1, 1, 1])
    assert classification_metrics(confusion_matrix(y, tree.predict(X)))["accuracy"] == pytest.approx(5 / 6)
    assert tree.get_depth() == 1 and tree.get_n_leaves() == 2
    np.testing.assert_array_equal(tree.classes_, [0, 1])
    np.testing.assert_allclose(tree.predict_proba([[5]]), [[0.25, 0.75]])
    description = tree.describe_tree(["recency"])
    assert isinstance(description, str) and "recency <= 2.5" in description
    assert "Ngược lại" in description and "số mẫu 4" in description


def test_tree_no_depth_argument_limit_fits_training_example():
    """max_depth=None cho tối đa 50 tầng và học đúng cả sáu mẫu nhỏ."""
    X, y = np.arange(1, 7).reshape(-1, 1), [0, 0, 1, 0, 1, 1]
    tree = DecisionTree(max_depth=None).fit(X, y)
    assert tree.max_depth_ == 50
    np.testing.assert_array_equal(tree.predict(X), y)


def test_tree_feature_selection_and_importance():
    """Đặc trưng 0 chia thuần tại 2.5 nên quan trọng bằng 1, đặc trưng 1 bằng 0."""
    tree = DecisionTree().fit([[1, 10], [2, 20], [3, 10], [4, 20]], [0, 0, 1, 1])
    assert tree.root_["feature"] == 0 and tree.root_["threshold"] == 2.5
    np.testing.assert_allclose(tree.feature_importances_, [1, 0])


def test_tree_feature_index_tie():
    """Hai đặc trưng giống nhau phải chọn chỉ số 0, không phụ thuộc thứ tự bốc."""
    tree = DecisionTree().fit([[1, 1], [2, 2], [3, 3], [4, 4]], [0, 0, 1, 1])
    assert tree.root_["feature"] == 0
    assert tree.root_["threshold"] == 2.5


def test_tree_min_samples_leaf():
    """Không chia tại 1.5 khi nhánh trái chỉ một khách, mọi lá phải có ít nhất hai."""
    tree = DecisionTree(min_samples_leaf=2).fit(np.arange(1, 7).reshape(-1, 1), [0, 1, 1, 1, 1, 1])
    assert tree.root_["threshold"] != 1.5
    assert tree.root_["threshold"] == 2.5
    nodes = [tree.root_]
    while nodes:
        node = nodes.pop()
        if node["feature"] is None:
            assert node["n_samples"] >= 2
        else:
            nodes.extend([node["left"], node["right"]])


def test_tree_constant_features():
    """Cột hằng không có câu hỏi hợp lệ, lớp hòa chọn nhãn nhỏ hơn."""
    tree = DecisionTree().fit([[7, 7]] * 4, [1, 0, 1, 0])
    assert tree.get_depth() == 0 and tree.get_n_leaves() == 1
    np.testing.assert_array_equal(tree.predict([[7, 7]]), [0])
    np.testing.assert_array_equal(tree.feature_importances_, [0, 0])


def test_tree_single_class():
    """Tất cả khách cùng một lớp thì không cần chia và xác suất lớp đó bằng 1."""
    tree = DecisionTree().fit([[1], [2], [3]], [5, 5, 5])
    assert tree.get_n_leaves() == 1 and tree.get_depth() == 0
    np.testing.assert_array_equal(tree.classes_, [5])
    np.testing.assert_allclose(tree.predict_proba([[9]]), [[1]])


def test_tree_depth_zero_and_majority_tie():
    """Độ sâu 0 chỉ một lá, hòa thì chọn nhãn -7 trước nhãn 3."""
    tree = DecisionTree(max_depth=0).fit([[1], [2]], [3, -7])
    np.testing.assert_array_equal(tree.classes_, [-7, 3])
    np.testing.assert_array_equal(tree.predict([[1], [9]]), [-7, -7])
    np.testing.assert_allclose(tree.predict_proba([[1]]), [[0.5, 0.5]])
    assert tree.get_depth() == 0
    np.testing.assert_array_equal(tree.feature_importances_, [0])


def test_tree_min_samples_split_stops():
    """Nút chưa đủ số mẫu tối thiểu không được chia dù có câu hỏi tách thuần."""
    tree = DecisionTree(min_samples_split=5).fit([[1], [2], [3], [4]], [0, 0, 1, 1])
    assert tree.get_n_leaves() == 1


def test_tree_multiclass_probabilities():
    """Ba lớp có thứ tự tăng dần và mỗi hàng xác suất tổng bằng 1."""
    X, y = [[1], [2], [3], [4], [5], [6]], [2, 2, 5, 5, 9, 9]
    tree = DecisionTree().fit(X, y)
    np.testing.assert_array_equal(tree.classes_, [2, 5, 9])
    np.testing.assert_array_equal(tree.predict(X), y)
    proba = tree.predict_proba(X)
    assert proba.shape == (6, 3)
    np.testing.assert_allclose(proba.sum(axis=1), np.ones(6))
    assert tree.feature_importances_.sum() == pytest.approx(1)


def test_tree_dataframe_and_string_labels():
    """Nhận bảng pandas, chuyển đặc trưng sang float và giữ nhãn chữ."""
    X = pd.DataFrame({"recency": ["1", "2", "3", "4"]})
    y = pd.Series(["o_lai", "o_lai", "roi_bo", "roi_bo"])
    original = X.copy(deep=True)
    tree = DecisionTree().fit(X, y)
    assert tree.predict(X).tolist() == y.tolist()
    pd.testing.assert_frame_equal(X, original)


def test_tree_random_features_seed():
    """Một đặc trưng mỗi nút: seed giống cho cùng cây, seed 43 chọn cột khác 42."""
    X = np.tile(np.arange(1, 9).reshape(-1, 1), (1, 5))
    y = [0] * 4 + [1] * 4
    names = [f"f{index}" for index in range(5)]
    first = DecisionTree(max_features=1, seed=42).fit(X, y)
    repeated = DecisionTree(max_features=1, seed=42).fit(X, y)
    different = DecisionTree(max_features=1, seed=43).fit(X, y)
    assert first.describe_tree(names) == repeated.describe_tree(names)
    assert first.root_["feature"] != different.root_["feature"]
    np.testing.assert_array_equal(first.predict_proba(X), repeated.predict_proba(X))


def test_tree_sqrt_features():
    """sqrt của chín đặc trưng cho đúng ba cột ứng viên mỗi nút."""
    X = np.tile(np.arange(1, 5).reshape(-1, 1), (1, 9))
    tree = DecisionTree(max_features="sqrt").fit(X, [0, 0, 1, 1])
    assert tree.max_features_ == 3


@pytest.mark.parametrize("X,message", [
    ([], "X rỗng"), (np.empty((2, 0)), "X rỗng"),
    ([["abc"], ["xyz"]], "số hợp lệ"),
    ([[1], [np.nan]], "giá trị thiếu"), ([[1], [np.inf]], "vô hạn"),
    ([1, 2], "hai chiều"),
])
def test_tree_invalid_features(X, message):
    """Đặc trưng rỗng, sai dạng hoặc thiếu số phải báo tiếng Việt."""
    with pytest.raises(ValueError, match=message):
        DecisionTree().fit(X, [0, 1])


def test_tree_label_length_mismatch():
    """Nhãn cần khớp từng khách để không học sai kết quả."""
    with pytest.raises(ValueError, match="cùng số mẫu"):
        DecisionTree().fit([[1], [2]], [0])


@pytest.mark.parametrize("options,message", [
    ({"max_depth": -1}, "max_depth"), ({"max_depth": 1.5}, "max_depth"),
    ({"min_samples_split": 1}, "min_samples_split"),
    ({"min_samples_leaf": 0}, "min_samples_leaf"),
    ({"max_features": "bad"}, "max_features"),
    ({"max_features": 0}, "max_features"), ({"max_features": 1.5}, "max_features"),
    ({"max_features": True}, "max_features"), ({"seed": -1}, "seed"),
])
def test_tree_invalid_parameters(options, message):
    """Giới hạn không hợp lệ phải bị chặn trước khi cây huấn luyện."""
    with pytest.raises(ValueError, match=message):
        DecisionTree(**options)


def test_tree_too_many_random_features():
    """Không thể chọn hai đặc trưng nếu dữ liệu chỉ có một cột."""
    with pytest.raises(ValueError, match="max_features"):
        DecisionTree(max_features=2).fit([[1], [2]], [0, 1])


def test_tree_predict_before_fit():
    """Các thao tác trên cây chưa học phải báo rõ cần gọi fit."""
    tree = DecisionTree()
    with pytest.raises(ValueError, match="gọi fit"):
        tree.predict([[1]])
    with pytest.raises(ValueError, match="gọi fit"):
        tree.predict_proba([[1]])


def test_tree_predict_wrong_columns_and_invalid_values():
    """Dữ liệu mới cần cùng số đặc trưng và không có giá trị thiếu."""
    tree = DecisionTree().fit([[1], [2]], [0, 1])
    with pytest.raises(ValueError, match="Số cột"):
        tree.predict([[1, 2]])
    with pytest.raises(ValueError, match="giá trị thiếu"):
        tree.predict_proba([[np.nan]])
    with pytest.raises(ValueError, match="X rỗng"):
        tree.predict([])


def test_tree_describe_wrong_names():
    """Mô tả cần đủ tên đặc trưng để không diễn giải nhầm câu hỏi."""
    tree = DecisionTree().fit([[1], [2]], [0, 1])
    with pytest.raises(ValueError, match="Số tên đặc trưng"):
        tree.describe_tree([])
