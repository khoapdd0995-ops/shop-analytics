"""Kiểm tra đặc trưng, nhãn và biên cửa sổ bằng lịch sử mua nhỏ."""

import numpy as np
import pandas as pd
import pytest

from src.churn import (
    DecisionTree, KNNClassifier, MajorityClassifier, RandomForest, bootstrap_indices,
    build_churn_dataset, cross_validate_models, default_cutoff, default_model_factories,
    gini_impurity, entropy_impurity, majority_vote, summarize_values, compare_with_baseline, ranking_stability,
)
from src.ml import (
    classification_metrics, confusion_matrix, fit_minmax, fit_zscore,
    stratified_kfold_indices, transform_minmax, transform_zscore,
)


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


def test_majority_vote_hand_calculated():
    """Ba cây cho lớp thắng 0,0,1 và phiếu lớp 1 lần lượt 1/3,1/3,1."""
    predicted, probabilities = majority_vote([[0, 1, 1], [0, 0, 1], [1, 0, 1]], [0, 1])
    np.testing.assert_array_equal(predicted, [0, 0, 1])
    np.testing.assert_allclose(probabilities[:, 1], [1 / 3, 1 / 3, 1])
    np.testing.assert_allclose(probabilities.sum(axis=1), [1, 1, 1])


@pytest.mark.parametrize("classes", [[0, 1], [1, 0]])
def test_majority_vote_tie_uses_smallest_label(classes):
    """Hòa phiếu chọn 0 kể cả khi cột lớp được truyền theo thứ tự đảo ngược."""
    predicted, probabilities = majority_vote([[0], [1]], classes)
    np.testing.assert_array_equal(predicted, [0])
    np.testing.assert_allclose(probabilities, [[0.5, 0.5]])


def test_majority_vote_nonconsecutive_labels():
    """Đếm theo nhãn 2,7 thay vì nhầm nhãn với chỉ số cột 0,1."""
    predicted, probabilities = majority_vote([[7, 2], [7, 7], [2, 2]], [2, 7])
    np.testing.assert_array_equal(predicted, [7, 2])
    np.testing.assert_allclose(probabilities, [[1 / 3, 2 / 3], [2 / 3, 1 / 3]])


def test_bootstrap_indices_reproducible():
    """Bootstrap lấy đủ n mẫu có hoàn lại, đúng giới hạn và tái lập bằng seed."""
    first = bootstrap_indices(10, np.random.default_rng(42))
    repeated = bootstrap_indices(10, np.random.default_rng(42))
    assert len(first) == 10 and ((first >= 0) & (first < 10)).all()
    assert len(np.unique(first)) < 10
    np.testing.assert_array_equal(first, repeated)
    np.testing.assert_array_equal(bootstrap_indices(1, np.random.default_rng(42)), [0])


def test_forest_without_bootstrap_matches_single_tree():
    """Mọi cây cùng dữ liệu và mọi cột cho cùng phiếu, dù lá có thể không thuần."""
    X, y = np.arange(1, 7).reshape(-1, 1), [0, 0, 1, 0, 1, 1]
    forest = RandomForest(n_estimators=3, max_depth=1, bootstrap=False, max_features=None).fit(X, y)
    single = DecisionTree(max_depth=1).fit(X, y)
    np.testing.assert_array_equal(forest.predict(X), single.predict(X))
    assert set(forest.predict_proba(X).ravel()).issubset({0, 1})
    assert forest.oob_score_ is None
    for indices in forest.estimators_samples_:
        np.testing.assert_array_equal(indices, np.arange(len(X)))


def test_forest_same_seed_and_importances():
    """Cùng seed tái lập cả kế hoạch bootstrap, cây, phiếu và độ quan trọng."""
    X = np.column_stack([np.arange(12), np.arange(12) % 3])
    y = [0] * 6 + [1] * 6
    first = RandomForest(n_estimators=15, seed=42).fit(X, y)
    repeated = RandomForest(n_estimators=15, seed=42).fit(X, y)
    np.testing.assert_array_equal(first.tree_seeds_, repeated.tree_seeds_)
    for left, right in zip(first.estimators_samples_, repeated.estimators_samples_):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(first.predict(X), repeated.predict(X))
    np.testing.assert_array_equal(first.predict_proba(X), repeated.predict_proba(X))
    np.testing.assert_allclose(first.feature_importances_, repeated.feature_importances_)
    assert first.feature_importances_.sum() == pytest.approx(1)
    assert first.oob_score_ == repeated.oob_score_


def test_forest_separated_eight_samples():
    """15 cây nhận đúng tám khách tách biệt và OOB nằm trong 0 đến 1."""
    X, y = np.arange(1, 9).reshape(-1, 1), np.array([0] * 4 + [1] * 4)
    forest = RandomForest(n_estimators=15).fit(X, y)
    np.testing.assert_array_equal(forest.predict(X), y)
    assert forest.oob_score_ is not None and 0 <= forest.oob_score_ <= 1


def test_forest_oob_matches_manual_votes():
    """Đối chiếu từng khách: chỉ cây chưa lấy khách đó vào bootstrap được bỏ phiếu."""
    X, y = np.arange(1, 9).reshape(-1, 1), np.array([0] * 4 + [1] * 4)
    forest = RandomForest(n_estimators=5).fit(X, y)
    correct = []
    for sample in range(len(X)):
        predictions = [tree.predict(X[[sample]])[0]
                       for tree, indices in zip(forest.estimators_, forest.estimators_samples_)
                       if sample not in indices]
        assert forest.oob_counts_[sample] == len(predictions)
        if predictions:
            winner, probability = majority_vote(np.array(predictions).reshape(-1, 1), forest.classes_)
            correct.append(winner[0] == y[sample])
            np.testing.assert_allclose(forest.oob_decision_function_[sample], probability[0])
    assert forest.oob_score_ == pytest.approx(np.mean(correct))


def test_forest_single_class_and_no_oob_votes():
    """Một khách luôn vào bootstrap: cây một lá, importance=0, không có điểm OOB."""
    forest = RandomForest(n_estimators=3).fit([[2, 3]], [7])
    assert all(tree.get_n_leaves() == 1 for tree in forest.estimators_)
    np.testing.assert_array_equal(forest.classes_, [7])
    np.testing.assert_array_equal(forest.predict([[9, 10]]), [7])
    np.testing.assert_allclose(forest.predict_proba([[9, 10]]), [[1]])
    np.testing.assert_array_equal(forest.feature_importances_, [0, 0])
    assert forest.oob_score_ is None and forest.oob_counts_[0] == 0


def test_forest_bootstrap_missing_classes_still_votes():
    """Cây bootstrap thiếu một lớp vẫn bỏ phiếu theo nhãn đúng cột của toàn rừng."""
    forest = RandomForest(n_estimators=25).fit([[0], [10]], [2, 7])
    assert any(len(tree.classes_) == 1 for tree in forest.estimators_)
    probabilities = forest.predict_proba([[0], [10]])
    predictions = np.stack([tree.predict([[0], [10]]) for tree in forest.estimators_])
    manual_labels, manual_probabilities = majority_vote(predictions, [2, 7])
    np.testing.assert_allclose(probabilities, manual_probabilities)
    np.testing.assert_array_equal(forest.predict([[0], [10]]), manual_labels)


def test_forest_dataframe_string_classes():
    """Rừng nhận bảng pandas và nhãn chữ như cây quyết định."""
    X = pd.DataFrame({"r": [1, 2, 10, 11]})
    y = pd.Series(["o_lai", "o_lai", "roi_bo", "roi_bo"])
    forest = RandomForest(n_estimators=3, bootstrap=False).fit(X, y)
    assert forest.predict(X).tolist() == y.tolist()


@pytest.mark.parametrize("options,message", [
    ({"n_estimators": 0}, "n_estimators.*1 đến 200"),
    ({"n_estimators": 201}, "n_estimators.*1 đến 200"),
    ({"max_depth": 0}, "max_depth.*1 đến 20"),
    ({"max_depth": 21}, "max_depth.*1 đến 20"),
    ({"max_depth": None}, "max_depth.*1 đến 20"),
    ({"bootstrap": "yes"}, "bootstrap"),
    ({"min_samples_leaf": 0}, "min_samples_leaf"),
    ({"max_features": "bad"}, "max_features"),
    ({"seed": -1}, "seed"),
])
def test_forest_invalid_parameters(options, message):
    """Giới hạn cứng và cấu hình sai phải báo rõ phạm vi tiếng Việt."""
    with pytest.raises(ValueError, match=message):
        RandomForest(**options)


@pytest.mark.parametrize("X,message", [
    ([], "X rỗng"), ([[None], [1]], "giá trị thiếu"),
    ([["bad"], ["bad"]], "số hợp lệ"), ([[1], [np.inf]], "vô hạn"),
])
def test_forest_invalid_data(X, message):
    """Không huấn luyện rừng khi dữ liệu rỗng, thiếu hoặc không phải số."""
    with pytest.raises(ValueError, match=message):
        RandomForest(n_estimators=2).fit(X, [0, 1])


def test_forest_label_length_and_feature_count_errors():
    """Kiểm tra số nhãn và số đặc trưng trước khi huấn luyện các cây."""
    with pytest.raises(ValueError, match="cùng số mẫu"):
        RandomForest().fit([[1], [2]], [0])
    with pytest.raises(ValueError, match="max_features"):
        RandomForest(max_features=2).fit([[1], [2]], [0, 1])


def test_forest_predict_errors():
    """Dự đoán cần rừng đã học, đủ cột và dữ liệu hợp lệ."""
    forest = RandomForest(n_estimators=2)
    with pytest.raises(ValueError, match="gọi fit"):
        forest.predict([[1]])
    with pytest.raises(ValueError, match="gọi fit"):
        forest.predict_proba([[1]])
    forest.fit([[1], [2]], [0, 1])
    with pytest.raises(ValueError, match="Số cột"):
        forest.predict([[1, 2]])
    with pytest.raises(ValueError, match="giá trị thiếu"):
        forest.predict_proba([[np.nan]])


@pytest.mark.parametrize("n", [0, -1])
def test_bootstrap_invalid_size(n):
    """Không thể lấy mẫu bootstrap từ tập không có khách."""
    with pytest.raises(ValueError, match="Số mẫu bootstrap"):
        bootstrap_indices(n, np.random.default_rng(42))


def test_majority_vote_invalid_inputs():
    """Không đếm phiếu rỗng hoặc nhãn không có trong danh sách lớp."""
    with pytest.raises(ValueError, match="Ma trận phiếu"):
        majority_vote([], [0, 1])
    with pytest.raises(ValueError, match="không nằm"):
        majority_vote([[2]], [0, 1])


def test_knn_uniform_hand_calculated_and_stable_neighbors():
    """Tại 6: chỉ số 2,3,1 cách 4,4,5; hòa khoảng cách giữ thứ tự train."""
    model = KNNClassifier(k=3, standardize=False).fit(
        [[0], [1], [2], [10], [11], [12]], [0, 0, 0, 1, 1, 1]
    )
    np.testing.assert_array_equal(model.predict([[1.5], [9], [6]]), [0, 1, 0])
    np.testing.assert_allclose(model.predict_proba([[1.5], [9], [6]]), [[1, 0], [0, 1], [2 / 3, 1 / 3]])
    distances, indices = model.kneighbors([[6]])
    np.testing.assert_array_equal(indices, [[2, 3, 1]])
    np.testing.assert_allclose(distances, [[4, 4, 5]])


def test_knn_tied_vote():
    """Hai khách bỏ phiếu khác nhau thì chọn nhãn 0 nhỏ hơn."""
    model = KNNClassifier(k=2, standardize=False).fit([[0], [2]], [0, 1])
    np.testing.assert_array_equal(model.predict([[1]]), [0])
    np.testing.assert_allclose(model.predict_proba([[1]]), [[0.5, 0.5]])


def test_knn_distance_weights_hand_calculated():
    """Khoảng cách 1,3,4: phiếu 1,1/3,1/4 cho xác suất 12/19 và 7/19."""
    X, y = [[0], [4], [5]], [0, 1, 1]
    uniform = KNNClassifier(k=3, standardize=False).fit(X, y)
    weighted = KNNClassifier(k=3, weights="distance", standardize=False).fit(X, y)
    np.testing.assert_array_equal(uniform.predict([[1]]), [1])
    np.testing.assert_allclose(uniform.predict_proba([[1]]), [[1 / 3, 2 / 3]])
    np.testing.assert_array_equal(weighted.predict([[1]]), [0])
    np.testing.assert_allclose(weighted.predict_proba([[1]]), [[12 / 19, 7 / 19]])


def test_knn_exact_zero_distance():
    """Khách trùng điểm chỉ nhận phiếu từ điểm cách 0, không chia cho 0."""
    model = KNNClassifier(k=2, weights="distance", standardize=False).fit([[0], [5]], [0, 1])
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_allclose(model.predict_proba([[0]]), [[1, 0]])
        np.testing.assert_array_equal(model.predict([[0]]), [0])


def test_knn_multiple_zero_distance_neighbors():
    """Nhiều điểm trùng khác nhãn mỗi người một phiếu, bỏ qua điểm không trùng."""
    model = KNNClassifier(k=3, weights="distance", standardize=False).fit([[0], [0], [5]], [2, 0, 2])
    np.testing.assert_allclose(model.predict_proba([[0]]), [[0.5, 0.5]])
    np.testing.assert_array_equal(model.predict([[0]]), [0])


def test_knn_standardization_changes_neighbor():
    """Đưa hai cột về cùng thang đo làm khách gần nhất đổi từ lớp 0 sang lớp 1."""
    X, y, query = [[0, 0], [10, 1]], [0, 1], [[4, 1]]
    raw = KNNClassifier(k=1, standardize=False).fit(X, y)
    scaled = KNNClassifier(k=1, standardize=True).fit(X, y)
    np.testing.assert_array_equal(raw.predict(query), [0])
    np.testing.assert_array_equal(scaled.predict(query), [1])


def test_knn_reuses_train_scaler_and_prediction_batch_independence():
    """Chuẩn hóa nội bộ bằng chuẩn hóa train thủ công, không học lại từ lô dự đoán."""
    X = np.array([[0, 5], [1, 5], [3, 5], [10, 5], [12, 5]], dtype=float)
    y = [0, 0, 0, 2, 2]
    query = np.array([[2, 99], [11, -10]], dtype=float)
    original = X.copy()
    mean, std = fit_zscore(X)
    internal = KNNClassifier(k=3, weights="distance").fit(X, y)
    manual = KNNClassifier(k=3, weights="distance", standardize=False).fit(transform_zscore(X, mean, std), y)
    np.testing.assert_allclose(internal.predict_proba(query), manual.predict_proba(transform_zscore(query, mean, std)))
    np.testing.assert_array_equal(internal.mean_, mean)
    np.testing.assert_array_equal(internal.std_, std)
    alone = internal.predict_proba(query[:1])
    batch = internal.predict_proba(np.vstack([query, [[10000, 99999]]]))
    np.testing.assert_array_equal(alone[0], batch[0])
    np.testing.assert_array_equal(X, original)
    np.testing.assert_array_equal(internal.mean_, mean)


@pytest.mark.parametrize("weights", ["uniform", "distance"])
def test_knn_chunks_match_exactly(weights):
    """Khối 1 và khối 500 cho cùng khoảng cách, chỉ số, nhãn và xác suất."""
    rng = np.random.default_rng(42)
    X, query = rng.normal(size=(31, 4)), rng.normal(size=(17, 4))
    y = rng.integers(0, 3, size=31)
    small = KNNClassifier(k=5, weights=weights, chunk_size=1).fit(X, y)
    large = KNNClassifier(k=5, weights=weights, chunk_size=500).fit(X, y)
    for left, right in zip(small.kneighbors(query), large.kneighbors(query)):
        np.testing.assert_array_equal(left, right)
    np.testing.assert_array_equal(small.predict_proba(query), large.predict_proba(query))
    np.testing.assert_array_equal(small.predict(query), large.predict(query))


def test_knn_nonconsecutive_labels():
    """Nhãn 0 và 2 không được biến thành nhãn 1 khi đếm phiếu."""
    model = KNNClassifier(k=1, standardize=False).fit([[0], [10]], [2, 0])
    np.testing.assert_array_equal(model.classes_, [0, 2])
    np.testing.assert_array_equal(model.predict([[0], [10]]), [2, 0])
    np.testing.assert_allclose(model.predict_proba([[0], [10]]), [[0, 1], [1, 0]])


def test_knn_k_one_training_and_all_neighbors():
    """k=1 nhận lại đúng khách train; k=n vẫn hợp lệ, k=n+1 phải báo lỗi."""
    X, y = [[0], [2], [5], [10]], [0, 2, 0, 2]
    np.testing.assert_array_equal(KNNClassifier(k=1).fit(X, y).predict(X), y)
    model = KNNClassifier(k=4).fit(X, y)
    np.testing.assert_allclose(model.predict_proba([[3]]), [[0.5, 0.5]])
    with pytest.raises(ValueError, match="k.*số mẫu train"):
        KNNClassifier(k=5).fit(X, y)


def test_knn_override_neighbor_count():
    """kneighbors có thể trả số láng giềng khác k mà không thay tham số mô hình."""
    model = KNNClassifier(k=1, standardize=False).fit([[0], [2], [5]], [0, 0, 1])
    distances, indices = model.kneighbors([[1]], n_neighbors=3)
    np.testing.assert_allclose(distances, [[1, 1, 4]])
    np.testing.assert_array_equal(indices, [[0, 1, 2]])
    assert model.k == 1
    with pytest.raises(ValueError, match="n_neighbors.*số mẫu train"):
        model.kneighbors([[1]], n_neighbors=4)


@pytest.mark.parametrize("options,message", [
    ({"k": 0}, "k"), ({"k": -1}, "k"), ({"k": 1.5}, "k"), ({"k": True}, "k"),
    ({"weights": "bad"}, "weights"), ({"chunk_size": 0}, "chunk_size"),
    ({"chunk_size": 1.5}, "chunk_size"), ({"standardize": "yes"}, "standardize"),
])
def test_knn_invalid_parameters(options, message):
    """Tham số sai phải có thông báo tiếng Việt trước khi tìm láng giềng."""
    with pytest.raises(ValueError, match=message):
        KNNClassifier(**options)


@pytest.mark.parametrize("X,message", [
    ([], "X rỗng"), (np.empty((2, 0)), "X rỗng"),
    ([[None], [1]], "giá trị thiếu"), ([[np.nan], [1]], "giá trị thiếu"),
    ([[np.inf], [1]], "vô hạn"), ([["bad"], [1]], "số hợp lệ"),
    ([1, 2], "hai chiều"),
])
def test_knn_invalid_features(X, message):
    """X cần có số hữu hạn và đủ hai chiều để mỗi hàng là một khách."""
    with pytest.raises(ValueError, match=message):
        KNNClassifier(k=1).fit(X, [0, 1])


def test_knn_label_length_error():
    """Không được ghép nhầm nhãn khi số khách và số nhãn khác nhau."""
    with pytest.raises(ValueError, match="cùng số mẫu"):
        KNNClassifier(k=1).fit([[1], [2]], [0])


def test_knn_before_fit_and_prediction_errors():
    """Dự đoán cần mô hình đã học, đúng số cột và giá trị hợp lệ."""
    model = KNNClassifier(k=1)
    with pytest.raises(ValueError, match="gọi fit"):
        model.predict([[1]])
    with pytest.raises(ValueError, match="gọi fit"):
        model.kneighbors([[1]])
    model.fit([[0], [1]], [0, 1])
    with pytest.raises(ValueError, match="Số cột"):
        model.predict([[1, 2]])
    with pytest.raises(ValueError, match="X rỗng"):
        model.kneighbors([])
    with pytest.raises(ValueError, match="giá trị thiếu"):
        model.predict_proba([[np.nan]])
    with pytest.raises(ValueError, match="n_neighbors"):
        model.kneighbors([[1]], n_neighbors=0)


def test_knn_dataframe_and_string_labels():
    """Nhận bảng pandas và nhãn chữ, giữ đúng thứ tự các cột xác suất."""
    X = pd.DataFrame({"r": [1, 2, 10, 11]})
    y = pd.Series(["o_lai", "o_lai", "roi_bo", "roi_bo"])
    model = KNNClassifier(k=1).fit(X, y)
    assert model.predict(X).tolist() == y.tolist()


def test_knn_keeps_train_copy():
    """Sửa mảng ngoài sau fit không được làm thay dữ liệu mà KNN đã lưu."""
    X, y = np.array([[0.0], [10.0]]), np.array([0, 1])
    model = KNNClassifier(k=1, standardize=False).fit(X, y)
    X[:] = 1000
    y[:] = 9
    np.testing.assert_array_equal(model.predict([[0], [10]]), [0, 1])


def test_knn_minmax_changes_prediction():
    """Khoảng cách min-max chọn lớp 1: 0.6 nhỏ hơn căn(0.16+1)."""
    X, y, query = [[0, 0], [10, 1]], [0, 1], [[4, 1]]
    raw = KNNClassifier(k=1, normalization="none").fit(X, y)
    scaled = KNNClassifier(k=1, normalization="minmax").fit(X, y)
    np.testing.assert_array_equal(raw.predict(query), [0])
    np.testing.assert_array_equal(scaled.predict(query), [1])
    distances, indices = scaled.kneighbors(query)
    np.testing.assert_allclose(distances, [[0.6]])
    np.testing.assert_array_equal(indices, [[1]])


def test_knn_minmax_matches_manual_and_batch_independence():
    """KNN chỉ học min/max train; thêm điểm vào lô dự đoán không đổi khách cũ."""
    X = np.array([[0, 2], [2, 2], [10, 5], [12, 8]], dtype=float)
    y = [0, 0, 1, 1]
    query = np.array([[4, 5], [20, -1]], dtype=float)
    params = fit_minmax(X)
    internal = KNNClassifier(k=3, weights="distance", normalization="minmax").fit(X, y)
    manual = KNNClassifier(k=3, weights="distance", normalization="none").fit(transform_minmax(X, params), y)
    np.testing.assert_allclose(internal.predict_proba(query), manual.predict_proba(transform_minmax(query, params)))
    alone = internal.predict_proba(query[:1])
    batch = internal.predict_proba(np.vstack([query, [[99999, -99999]]]))
    np.testing.assert_array_equal(alone[0], batch[0])
    np.testing.assert_array_equal(internal.scaler_params_["min"], params["min"])
    np.testing.assert_array_equal(internal.scaler_params_["max"], params["max"])


@pytest.mark.parametrize("options,method", [
    ({}, "zscore"), ({"standardize": True}, "zscore"),
    ({"standardize": False}, "none"), ({"normalization": "minmax"}, "minmax"),
    ({"normalization": "zscore"}, "zscore"), ({"normalization": "none"}, "none"),
    ({"standardize": True, "normalization": "zscore"}, "zscore"),
    ({"standardize": False, "normalization": "none"}, "none"),
])
def test_knn_legacy_and_new_normalization(options, method):
    """Giữ cách gọi cũ và cho phương pháp mới hoạt động khi không truyền standardize."""
    model = KNNClassifier(k=1, **options).fit([[0], [10]], [0, 1])
    assert model.normalization_ == method


@pytest.mark.parametrize("standardize,normalization", [
    (True, "minmax"), (False, "minmax"), (True, "none"), (False, "zscore"),
])
def test_knn_conflicting_normalization(standardize, normalization):
    """Hai tham số được truyền rõ nhưng chỉ phương pháp khác nhau phải báo mâu thuẫn."""
    with pytest.raises(ValueError, match="Mâu thuẫn.*standardize.*normalization"):
        KNNClassifier(k=1, standardize=standardize, normalization=normalization)


def test_knn_invalid_normalization():
    """Phương pháp sai phải nêu các giá trị hợp lệ bằng tiếng Việt."""
    with pytest.raises(ValueError, match="'minmax', 'zscore' hoặc 'none'"):
        KNNClassifier(normalization="invalid")


@pytest.mark.parametrize("labels,expected", [([0, 0, 1], 0), ([0, 1], 0), ([1, 1, 0], 1)])
def test_majority_classifier_hand_calculated(labels, expected):
    """Baseline chọn lớp train đông nhất, hòa chọn nhãn nhỏ hơn."""
    model = MajorityClassifier().fit(np.arange(len(labels)).reshape(-1, 1), labels)
    np.testing.assert_array_equal(model.predict([[20], [30]]), [expected, expected])
    if labels == [0, 0, 1]:
        np.testing.assert_allclose(model.predict_proba([[20], [30]]), [[2 / 3, 1 / 3]] * 2)


def test_majority_classifier_errors():
    """Baseline cần fit, dữ liệu số hợp lệ, đủ nhãn và đúng số cột."""
    model = MajorityClassifier()
    with pytest.raises(ValueError, match="gọi fit"):
        model.predict([[1]])
    with pytest.raises(ValueError, match="gọi fit"):
        model.predict_proba([[1]])
    with pytest.raises(ValueError, match="X rỗng"):
        model.fit([], [])
    with pytest.raises(ValueError, match="cùng số mẫu"):
        model.fit([[1], [2]], [0])
    with pytest.raises(ValueError, match="giá trị thiếu"):
        model.fit([[np.nan]], [0])
    model.fit([[1], [2]], [0, 1])
    with pytest.raises(ValueError, match="Số cột"):
        model.predict([[1, 2]])


def test_summarize_values_sample_std():
    """Năm accuracy có mean=0.8 và std mẫu căn 0.02; một giá trị có std=0."""
    mean, std = summarize_values([0.8, 0.6, 1.0, 0.8, 0.8])
    assert mean == pytest.approx(0.8)
    assert std == pytest.approx(0.1414213562)
    assert summarize_values([0.8]) == (0.8, 0)


def test_cross_validate_baseline_hand_calculated():
    """Mỗi fold TN=2,FN=1; cộng dồn TN=10,FN=5,accuracy=2/3,std=0."""
    X, y = np.arange(15).reshape(-1, 1), np.array([0] * 10 + [1] * 5)
    by_fold, summary = cross_validate_models(X, y, {"baseline": MajorityClassifier})
    assert by_fold.n_test.tolist() == [3] * 5
    np.testing.assert_allclose(by_fold.accuracy, [2 / 3] * 5)
    for column, expected in {"TP": 0, "FP": 0, "TN": 2, "FN": 1,
                              "precision": 0, "recall": 0, "f1": 0}.items():
        assert by_fold[column].eq(expected).all()
    row = summary.iloc[0]
    assert row.TP == 0 and row.FP == 0 and row.TN == 10 and row.FN == 5
    assert row.accuracy_mean == pytest.approx(2 / 3)
    assert row.accuracy_std == pytest.approx(0)
    assert row.pooled_accuracy == pytest.approx(2 / 3)
    assert row.folds_beating_baseline == 0


def test_cross_validate_perfect_feature_and_baseline():
    """Đặc trưng chính là nhãn: cây một tầng đúng mọi fold và thắng baseline 5 lần."""
    y = np.array([0] * 10 + [1] * 5)
    by_fold, summary = cross_validate_models(y.reshape(-1, 1), y, {
        "tree": lambda: DecisionTree(max_depth=1), "baseline": MajorityClassifier,
    })
    assert by_fold.loc[by_fold.model == "tree", "accuracy"].eq(1).all()
    row = summary.set_index("model").loc["tree"]
    assert row.TP == 5 and row.TN == 10 and row.FP == 0 and row.FN == 0
    assert row.pooled_accuracy == 1 and row.folds_beating_baseline == 5


def test_cross_validate_noise_not_training_resubstitution():
    """Cây học thuộc nhiễu trên train không được chấm lại chính train khi kiểm tra chéo."""
    X = np.random.default_rng(0).normal(size=(60, 3))
    y = np.array([0] * 40 + [1] * 20)
    tree = DecisionTree(max_depth=None).fit(X, y)
    assert classification_metrics(confusion_matrix(y, tree.predict(X)))["accuracy"] == 1
    _, summary = cross_validate_models(X, y, {"tree": lambda: DecisionTree(max_depth=None)})
    assert summary.pooled_accuracy.iloc[0] <= 0.85
    assert summary.folds_beating_baseline.isna().all()


def test_cross_validate_same_fold_and_factory_call_count():
    """Hai mô hình ghi lại cùng khách test, mỗi factory được gọi đúng một lần mỗi fold."""
    records, calls = {"a": [], "b": []}, {"a": 0, "b": 0}

    class Recorder(MajorityClassifier):
        """Baseline ghi lại khách được dùng để đánh giá, không thay thuật toán."""

        def __init__(self, name):
            """Giữ tên để ghi kết quả vào đúng mô hình trong test."""
            super().__init__()
            self.name = name

        def predict(self, X):
            """Ghi mã hàng nguyên gốc nhằm phát hiện chuẩn hóa toàn bộ trước chia fold."""
            records[self.name].append(X[:, 0].copy())
            return super().predict(X)

    def make_factory(name):
        """Đóng gói factory không đối số và bộ đếm số lần tạo mô hình."""
        def factory():
            """Mỗi lần gọi phải tạo một đối tượng mô hình khác."""
            calls[name] += 1
            return Recorder(name)
        return factory

    X, y = np.arange(15).reshape(-1, 1), np.array([0] * 10 + [1] * 5)
    cross_validate_models(X, y, {"a": make_factory("a"), "b": make_factory("b")})
    assert calls == {"a": 5, "b": 5}
    for fold, (_, test) in enumerate(stratified_kfold_indices(y)):
        np.testing.assert_array_equal(records["a"][fold], records["b"][fold])
        np.testing.assert_array_equal(records["a"][fold], test)


def test_cross_validate_knn_scaler_fits_only_fold_train():
    """Tham số KNN mỗi fold phải bằng min/max train riêng, không phải toàn bộ khách."""
    fitted = []

    class RecordingKNN(KNNClassifier):
        """Ghi lại dữ liệu và tham số KNN sau fit để kiểm tra chống rò rỉ."""

        def fit(self, X, y):
            """Lưu bản sao train nguyên gốc, vẫn dùng fit thật của KNN."""
            super().fit(X, y)
            fitted.append((X.copy(), self.scaler_params_))
            return self

    X = np.column_stack([np.arange(15), np.arange(15) ** 2])
    y = np.array([0] * 10 + [1] * 5)
    original = X.copy()
    cross_validate_models(X, y, {"knn": lambda: RecordingKNN(k=3, normalization="minmax")})
    for (observed, params), (train, _) in zip(fitted, stratified_kfold_indices(y)):
        np.testing.assert_array_equal(observed, X[train])
        np.testing.assert_array_equal(params["min"], X[train].min(axis=0))
        np.testing.assert_array_equal(params["max"], X[train].max(axis=0))
    np.testing.assert_array_equal(X, original)


def test_default_factories_and_seed_reproducibility():
    """Bốn mô hình có cấu hình cố định và cùng seed cho bảng số liệu giống hệt."""
    factories = default_model_factories(seed=43)
    assert set(factories) == {"baseline", "DecisionTree", "RandomForest", "KNN"}
    assert factories["DecisionTree"]().seed == 43
    assert factories["DecisionTree"]().max_depth == 3
    assert factories["RandomForest"]().seed == 43
    assert factories["RandomForest"]().n_estimators == 25
    assert factories["RandomForest"]().max_depth == 3
    assert factories["KNN"]().normalization == "minmax"
    assert factories["KNN"]().k == 5 and factories["KNN"]().weights == "uniform"
    X = np.random.default_rng(0).normal(size=(20, 3))
    y = np.array([0] * 10 + [1] * 10)
    first = cross_validate_models(X, y, factories, seed=43)
    repeated = cross_validate_models(X, y, default_model_factories(43), seed=43)
    for left, right in zip(first, repeated):
        pd.testing.assert_frame_equal(left, right)


def test_compare_baseline_hand_calculated():
    """Các ví dụ tính tay phân biệt thắng đều, trung bình thấp và thắng thiếu ổn định."""
    result = compare_with_baseline({
        "Baseline": [0.6] * 5, "A": [0.7] * 4 + [0.5],
        "B": [0.7, 0.7, 0.5, 0.5, 0.5], "C": [0.9, 0.9, 0.5, 0.5, 0.5],
    }).set_index("model")
    assert result.mean_accuracy.tolist() == pytest.approx([0.66, 0.58, 0.66])
    assert result.baseline_mean.tolist() == pytest.approx([0.6] * 3)
    assert result["diff"].tolist() == pytest.approx([0.06, -0.02, 0.06])
    assert result.wins.tolist() == [4, 2, 2]
    assert result.folds.tolist() == [5] * 3
    assert result.verdict.tolist() == ["Hơn baseline", "Không hơn baseline", "Chưa chắc hơn baseline"]
    variable = compare_with_baseline({
        "mốc": [0.5, 0.6, 0.7, 0.6, 0.6], "A": [0.6, 0.6, 0.6, 0.7, 0.7],
    }, baseline_name="mốc").iloc[0]
    assert variable.mean_accuracy == pytest.approx(0.64)
    assert variable.baseline_mean == pytest.approx(0.6)
    assert variable.wins == 3 and variable.verdict == "Chưa chắc hơn baseline"
    tied = compare_with_baseline({"Baseline": [0.5, 0.5], "A": [0.6, 0.4]}).iloc[0]
    assert tied.verdict == "Không hơn baseline"
    assert compare_with_baseline({"Baseline": [0.5] * 2, "A": [0.8, 0.4]}, win_ratio=0.5).iloc[0].verdict == "Hơn baseline"


@pytest.mark.parametrize("values,ratio,message", [
    ({}, 0.8, "Thiếu baseline"), ({"A": [0.5]}, 0.8, "Thiếu baseline"),
    ({"Baseline": []}, 0.8, "rỗng"), ({"Baseline": [0.5], "A": []}, 0.8, "rỗng"),
    ({"Baseline": [0.5], "A": [0.5, 0.6]}, 0.8, "Số fold"),
    *[({"Baseline": [0.5]}, ratio, "win_ratio") for ratio in [0, -1, 1.01, float("nan"), True]],
])
def test_compare_baseline_invalid(values, ratio, message):
    """Báo lỗi rõ khi không thể so từng fold hoặc ngưỡng thắng sai."""
    with pytest.raises(ValueError, match=message):
        compare_with_baseline(values, win_ratio=ratio)


def test_compare_uses_same_win_definition_as_cross_validation():
    """Hai bảng cùng đếm thắng nghiêm ngặt trên đúng thứ tự fold."""
    folds, summary = cross_validate_models(np.arange(20).reshape(-1, 1), [0] * 10 + [1] * 10,
                                           default_model_factories())
    compared = compare_with_baseline({name: group.sort_values("fold").accuracy.tolist()
                                     for name, group in folds.groupby("model")}, baseline_name="baseline")
    for row in compared.itertuples():
        assert row.wins == summary.set_index("model").loc[row.model, "folds_beating_baseline"]


def test_ranking_stability_hand_calculated():
    """Tính tay khoảng dao động và xác nhận chọn mô hình ngoài baseline."""
    values = {42: {"A": 0.67, "B": 0.57}, 43: {"A": 0.70, "B": 0.55},
              44: {"A": 0.77, "B": 0.675}}
    table, best, consistent, spread = ranking_stability(values)
    assert table.index.tolist() == [42, 43, 44]
    assert table.loc[43, "A"] == 0.70
    assert best.tolist() == ["A"] * 3 and consistent is True
    assert spread.to_dict() == pytest.approx({"A": 0.10, "B": 0.125})
    assert ranking_stability({1: {"A": 0.6, "B": 0.7}, 2: {"A": 0.7, "B": 0.6}})[2] is False
    table, best, consistent, spread = ranking_stability({
        1: {"B": 0.7, "A": 0.7, "Baseline": 0.9},
        2: {"A": 0.7, "Baseline": 1.0, "B": 0.7},
    })
    assert best.tolist() == ["A", "A"] and consistent
    assert "Baseline" in table and spread["Baseline"] == pytest.approx(0.1)


@pytest.mark.parametrize("values,message", [
    ({}, "rỗng"), ({1: {}}, "rỗng"),
    ({1: {"A": 0.6}, 2: {"B": 0.7}}, "cùng tập mô hình"),
    ({1: {"Baseline": 0.6}}, "khác baseline"),
])
def test_ranking_stability_invalid(values, message):
    """Không xếp hạng khi thiếu dữ liệu hoặc so các tập mô hình khác nhau."""
    with pytest.raises(ValueError, match=message):
        ranking_stability(values)


def test_default_factories_custom_parameters():
    """Tham số giao diện được chuyển vào mô hình mà không đổi cấu hình KNN."""
    factories = default_model_factories(seed=7, max_depth=2, n_estimators=9, k=3)
    assert factories["DecisionTree"]().max_depth == 2
    forest = factories["RandomForest"]()
    assert (forest.max_depth, forest.n_estimators, forest.seed) == (2, 9, 7)
    assert factories["KNN"]().k == 3
    assert factories["KNN"]().normalization == "minmax"


@pytest.mark.parametrize("factories,message", [
    ({}, "không rỗng"), ({"": MajorityClassifier}, "Tên mô hình"),
    ({"   ": MajorityClassifier}, "Tên mô hình"),
    ({"bad": 2}, "không gọi được"),
    ({"bad": lambda required: MajorityClassifier()}, "Không gọi được factory"),
    ({"bad": lambda: object()}, "fit và predict"),
])
def test_cross_validate_invalid_factories(factories, message):
    """Tên, factory và giao diện mô hình sai phải được báo bằng tiếng Việt."""
    with pytest.raises(ValueError, match=message):
        cross_validate_models(np.arange(15).reshape(-1, 1), [0] * 10 + [1] * 5, factories)


def test_cross_validate_reused_model_is_rejected():
    """Không cho factory trả lại một mô hình cũ đã học fold trước."""
    singleton = MajorityClassifier()
    with pytest.raises(ValueError, match="mô hình mới cho mỗi fold"):
        cross_validate_models(np.arange(15).reshape(-1, 1), [0] * 10 + [1] * 5,
                              {"bad": lambda: singleton})


@pytest.mark.parametrize("X,y,message", [
    ([], [], "X rỗng"), ([[1], [2]], [0], "cùng số mẫu"),
    ([[np.nan]], [0], "giá trị thiếu"), ([["bad"]], [0], "số hợp lệ"),
])
def test_cross_validate_invalid_data(X, y, message):
    """Không chia fold từ dữ liệu thiếu, rỗng hoặc không khớp nhãn."""
    with pytest.raises(ValueError, match=message):
        cross_validate_models(X, y, {"baseline": MajorityClassifier})


@pytest.mark.parametrize("counts,gini,entropy", [
    ((0, 6), 0.0, 0.0), ((1, 5), 0.278, 0.650), ((2, 4), 0.444, 0.918),
])
def test_gini_entropy_lecture_examples(counts, gini, entropy):
    """Đối chiếu slide 40, sai số do đáp án làm tròn ba chữ số."""
    labels = [0]*counts[0] + [1]*counts[1]
    assert gini_impurity(labels) == pytest.approx(gini, abs=0.0005)
    assert entropy_impurity(labels) == pytest.approx(entropy, abs=0.0005)


def test_entropy_information_gain_and_continuous_threshold():
    """Ngưỡng 2,5: gain = 1 - 4/6*H(1/4,3/4) = 0,459147917."""
    X = np.arange(1, 7).reshape(-1, 1)
    tree = DecisionTree(max_depth=1, criterion="entropy").fit(X, [0, 0, 1, 0, 1, 1])
    root = tree.root_
    assert root["criterion"] == "entropy" and root["threshold"] == 2.5
    assert root["impurity"] == 1.0
    weighted = (root["left"]["n_samples"]*root["left"]["impurity"]
                + root["right"]["n_samples"]*root["right"]["impurity"])/6
    assert root["impurity"] - weighted == pytest.approx(0.4591479170272448)
    assert root["right"]["impurity"] == pytest.approx(0.8112781244591328)
    np.testing.assert_array_equal(tree.predict(X), [0, 0, 1, 1, 1, 1])


@pytest.mark.parametrize("criterion", ["gini", "entropy"])
@pytest.mark.parametrize("model_class", [DecisionTree, RandomForest])
def test_tree_and_forest_both_criteria_produce_valid_models(criterion, model_class):
    """Hai tiêu chí cùng học được ví dụ tách lớp; xác suất và số cây hợp lệ."""
    X = np.arange(1, 13).reshape(-1, 1)
    y = np.array([0]*6 + [1]*6)
    options = {"n_estimators": 7, "bootstrap": False} if model_class is RandomForest else {}
    model = model_class(max_depth=3, criterion=criterion, **options).fit(X, y)
    np.testing.assert_array_equal(model.predict(X), y)
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1)
    if model_class is RandomForest:
        assert all(tree.criterion == criterion for tree in model.estimators_)


@pytest.mark.parametrize("model_class", [DecisionTree, RandomForest])
def test_default_criterion_is_identical_to_explicit_gini(model_class):
    """Không truyền criterion phải giữ nguyên cây, phiếu và độ quan trọng mặc định."""
    X = np.array([[1, 10], [2, 20], [3, 10], [4, 20], [5, 10], [6, 20]])
    y = np.array([0, 0, 1, 0, 1, 1])
    options = {"n_estimators": 5} if model_class is RandomForest else {}
    default = model_class(max_depth=3, **options).fit(X, y)
    explicit = model_class(max_depth=3, criterion="gini", **options).fit(X, y)
    assert default.criterion == "gini"
    np.testing.assert_array_equal(default.predict(X), explicit.predict(X))
    np.testing.assert_array_equal(default.predict_proba(X), explicit.predict_proba(X))
    np.testing.assert_array_equal(default.feature_importances_, explicit.feature_importances_)
    if model_class is DecisionTree:
        assert default.describe_tree(["a", "b"]) == explicit.describe_tree(["a", "b"])
    else:
        assert default.oob_score_ == explicit.oob_score_


@pytest.mark.parametrize("criterion", ["bad", None, 1])
@pytest.mark.parametrize("model_class", [DecisionTree, RandomForest])
def test_invalid_criterion_reports_valid_choices(model_class, criterion):
    """Cả cây và rừng báo rõ các tiêu chí hợp lệ bằng tiếng Việt."""
    with pytest.raises(ValueError, match="gini.*entropy"):
        model_class(criterion=criterion)


def test_factories_pass_entropy_only_to_tree_models():
    """Đổi tiêu chí không tác động baseline hay chuẩn hóa/k của KNN."""
    factories = default_model_factories(criterion="entropy")
    assert factories["DecisionTree"]().criterion == factories["RandomForest"]().criterion == "entropy"
    assert factories["RandomForest"]().n_estimators == 25
    assert factories["KNN"]().k == 5 and factories["KNN"]().normalization == "minmax"
