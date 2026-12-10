"""Kiểm tra chuẩn hóa bằng các ví dụ nhỏ tính tay được."""

import numpy as np
import pytest

from src.ml import (
    classification_metrics, confusion_matrix, fit_minmax, fit_scaler, fit_zscore,
    stratified_kfold_indices, train_test_split, transform_minmax, transform_scaler, transform_zscore,
)


def test_population_mean_std_and_zscores():
    """Với 1, 2, 3: trung bình 2, phương sai tổng thể 2/3."""
    data = np.array([[1], [2], [3]])
    mean, std = fit_zscore(data)
    np.testing.assert_allclose(mean, [2])
    np.testing.assert_allclose(std, [np.sqrt(2 / 3)])
    assert std[0] == pytest.approx(0.8164965809)
    result = transform_zscore(data, mean, std)
    np.testing.assert_allclose(result[:, 0], [-np.sqrt(1.5), 0, np.sqrt(1.5)])
    np.testing.assert_allclose(result.mean(axis=0), [0], atol=1e-12)
    np.testing.assert_allclose(result.std(axis=0, ddof=0), [1])


def test_minmax_hand_calculated():
    """Min-max ví dụ bài giảng: hai ô được tính đúng trực tiếp theo công thức."""
    X = np.array([[30, 0.8, 90], [32, 0.5, 80], [24, 0.3, 95]])
    original = X.copy()
    params = fit_minmax(X)
    np.testing.assert_allclose(params["min"], [24, 0.3, 80])
    np.testing.assert_allclose(params["max"], [32, 0.8, 95])
    np.testing.assert_allclose(transform_minmax(X, params), [
        [0.75, 1, 2 / 3], [1, 0.4, 0], [0, 0, 1],
    ])
    np.testing.assert_array_equal(X, original)


def test_minmax_constant_columns_and_no_clipping():
    """Cột train hằng luôn 0, còn cột khác được phép vượt khoảng 0 đến 1."""
    params = fit_minmax([[4, 0], [4, 10]])
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_allclose(transform_minmax([[4, 0], [4, 10]], params), [[0, 0], [0, 1]])
        np.testing.assert_allclose(transform_minmax([[99, 5], [-5, 20], [4, -10]], params), [
            [0, 0.5], [0, 2], [0, -1],
        ])


def test_minmax_train_parameters_on_test():
    """Train 0,10: test 5,20,-10 lần lượt thành 0.5,2,-1, không cắt giá trị."""
    params = fit_minmax([[0], [10]])
    np.testing.assert_allclose(transform_minmax([[5], [20], [-10]], params), [[0.5], [2], [-1]])


def test_minmax_one_dimensional_shape():
    """Mảng 1D là một đặc trưng, giữ hình dạng như z-score cũ."""
    params = fit_minmax([1, 2, 3])
    np.testing.assert_allclose(transform_minmax([1, 2, 3], params), [0, 0.5, 1])


@pytest.mark.parametrize("method", ["minmax", "zscore", "none"])
def test_scaler_dispatch_and_float_output(method):
    """Bộ chọn dùng đúng phương pháp; none giữ nguyên số và chỉ chuyển float."""
    X, query = np.array([[0, 2], [10, 6]]), np.array([[5, 10]])
    params = fit_scaler(X, method)
    result = transform_scaler(query, params, method)
    expected = {"minmax": [[0.5, 2]], "zscore": [[0, 3]], "none": [[5, 10]]}
    np.testing.assert_allclose(result, expected[method])
    assert result.dtype.kind == "f"
    np.testing.assert_array_equal(query, [[5, 10]])


@pytest.mark.parametrize("method", ["minmax", "zscore", "none"])
@pytest.mark.parametrize("bad,message", [
    ([], "mảng rỗng"), ([["bad"]], "số thực"),
    ([[None]], "số thực"), ([[np.nan]], "số hữu hạn"),
])
def test_scaler_invalid_input(method, bad, message):
    """Cả ba phương pháp cùng chặn mảng rỗng, không phải số và thiếu dữ liệu."""
    with pytest.raises(ValueError, match=message):
        fit_scaler(bad, method)
    params = fit_scaler([[0], [1]], method)
    with pytest.raises(ValueError, match=message):
        transform_scaler(bad, params, method)


@pytest.mark.parametrize("method", ["minmax", "zscore", "none"])
def test_scaler_wrong_feature_count(method):
    """Test phải có đúng số cột đã dùng để tính tham số train."""
    params = fit_scaler([[0, 1], [2, 3]], method)
    with pytest.raises(ValueError, match="Số cột"):
        transform_scaler([[5]], params, method)


@pytest.mark.parametrize("method", ["other", None, ["minmax"]])
def test_scaler_invalid_method(method):
    """Thông báo phải nêu đủ ba giá trị phương pháp hợp lệ."""
    with pytest.raises(ValueError, match="'minmax', 'zscore' hoặc 'none'"):
        fit_scaler([[1]], method)
    with pytest.raises(ValueError, match="'minmax', 'zscore' hoặc 'none'"):
        transform_scaler([[1]], {}, method)


def test_stratified_kfold_partition_hand_calculated():
    """15 khách chia 5 fold: mỗi test gồm 2 ở lại,1 rời bỏ; không mất/trùng khách."""
    y = np.array([0] * 10 + [1] * 5)
    folds = stratified_kfold_indices(y)
    assert len(folds) == 5
    all_tests = []
    for train, test in folds:
        assert len(train) == 12 and len(test) == 3
        assert np.count_nonzero(y[test] == 0) == 2
        assert np.count_nonzero(y[test] == 1) == 1
        assert set(train).isdisjoint(test)
        np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), np.arange(15))
        assert (np.diff(train) > 0).all() and (np.diff(test) > 0).all()
        all_tests.extend(test.tolist())
    assert len(set(all_tests)) == 15
    np.testing.assert_array_equal(np.sort(all_tests), np.arange(15))


def test_stratified_kfold_remainders_and_exact_rng_plan():
    """26/14 khách chia theo array_split nên test lần lượt có 9,8,8,8,7 mẫu."""
    y = np.array([0] * 26 + [1] * 14)
    folds = stratified_kfold_indices(y, n_splits=5, seed=42)
    assert [len(test) for _, test in folds] == [9, 8, 8, 8, 7]
    assert [np.count_nonzero(y[test] == 0) for _, test in folds] == [6, 5, 5, 5, 5]
    assert [np.count_nonzero(y[test] == 1) for _, test in folds] == [3, 3, 3, 3, 2]
    rng = np.random.default_rng(42)
    zero_parts = np.array_split(rng.permutation(np.arange(26)), 5)
    one_parts = np.array_split(rng.permutation(np.arange(26, 40)), 5)
    for fold, (_, test) in enumerate(folds):
        np.testing.assert_array_equal(test, np.sort(np.concatenate([zero_parts[fold], one_parts[fold]])))


def test_stratified_kfold_seed_reproducibility():
    """Cùng seed cho cùng từng chỉ số, hai seed chọn sẵn cho fold khác nhau."""
    y = [0] * 10 + [1] * 5
    first = stratified_kfold_indices(y, seed=42)
    repeated = stratified_kfold_indices(y, seed=42)
    different = stratified_kfold_indices(y, seed=43)
    for (train, test), (again_train, again_test) in zip(first, repeated):
        np.testing.assert_array_equal(train, again_train)
        np.testing.assert_array_equal(test, again_test)
    assert any(not np.array_equal(left[1], right[1]) for left, right in zip(first, different))


@pytest.mark.parametrize("y,n_splits,message", [
    ([], 5, "rỗng"), ([0, 1, np.nan], 2, "NaN"),
    ([0, None, 1], 2, "giá trị thiếu"),
    ([0] * 5 + [1] * 5, 1, "n_splits.*số nguyên"),
    ([0] * 5 + [1] * 5, 2.5, "n_splits.*số nguyên"),
    ([0] * 5 + [1] * 5, True, "n_splits.*số nguyên"),
    ([0, 1], 3, "lớn hơn số mẫu"),
    ([0] * 10, 5, "chỉ có một lớp"),
    ([0] * 10 + [1] * 4, 5, "Lớp 1 có 4 mẫu.*n_splits=5"),
])
def test_stratified_kfold_errors(y, n_splits, message):
    """Không chia fold khi thiếu nhãn, sai số fold hoặc lớp quá ít khách."""
    with pytest.raises(ValueError, match=message):
        stratified_kfold_indices(y, n_splits=n_splits)


def test_multiple_columns_and_unchanged_inputs():
    """Hai cột khác thang đo vẫn có cùng z-score, không sửa dữ liệu gốc."""
    data = np.array([[1, 10], [3, 30]])
    original = data.copy()
    mean, std = fit_zscore(data)
    mean_before, std_before = mean.copy(), std.copy()
    np.testing.assert_allclose(mean, [2, 20])
    np.testing.assert_allclose(std, [1, 10])
    np.testing.assert_allclose(transform_zscore(data, mean, std), [[-1, -1], [1, 1]])
    np.testing.assert_array_equal(data, original)
    np.testing.assert_array_equal(mean, mean_before)
    np.testing.assert_array_equal(std, std_before)


def test_constant_column_returns_zero_even_on_different_test_values():
    """Cột train hằng trả 0, kể cả khi test có giá trị khác, không chia 0."""
    train = np.array([[1, 7], [2, 7], [3, 7]])
    mean, std = fit_zscore(train)
    assert std[1] == 0
    with np.errstate(divide="raise", invalid="raise"):
        result = transform_zscore(train, mean, std)
        test_result = transform_zscore([[4, 99], [2, -10]], mean, std)
    np.testing.assert_array_equal(result[:, 1], [0, 0, 0])
    np.testing.assert_array_equal(test_result[:, 1], [0, 0])
    np.testing.assert_allclose(test_result[:, 0], [np.sqrt(6), 0])


def test_use_train_parameters_instead_of_refitting_test():
    """Train 1,3 có mean=2,std=1: test 5,7 phải ra 3,5 thay vì -1,1."""
    mean, std = fit_zscore([[1], [3]])
    test = np.array([[5], [7]])
    actual = transform_zscore(test, mean, std)
    test_mean, test_std = fit_zscore(test)
    refitted = transform_zscore(test, test_mean, test_std)
    np.testing.assert_allclose(actual, [[3], [5]])
    np.testing.assert_allclose(refitted, [[-1], [1]])
    assert not np.allclose(actual, refitted)


def test_one_dimensional_input_preserves_shape():
    """Mảng 1D được hiểu là một cột và giữ nguyên hình dạng sau chuẩn hóa."""
    mean, std = fit_zscore([1, 2, 3])
    result = transform_zscore([1, 2, 3], mean, std)
    assert result.shape == (3,)
    np.testing.assert_allclose(result, [-np.sqrt(1.5), 0, np.sqrt(1.5)])


def test_single_sample():
    """Một mẫu có std=0 ở mọi cột nên chuẩn hóa thành 0."""
    mean, std = fit_zscore([[2, 9]])
    np.testing.assert_allclose(mean, [2, 9])
    np.testing.assert_array_equal(std, [0, 0])
    np.testing.assert_array_equal(transform_zscore([[2, 9]], mean, std), [[0, 0]])


@pytest.mark.parametrize("data", [[], np.empty((0, 2)), np.empty((2, 0))])
def test_empty_array(data):
    """Mảng không có mẫu hoặc cột đều phải báo lỗi tiếng Việt."""
    with pytest.raises(ValueError, match="mảng rỗng"):
        fit_zscore(data)
    with pytest.raises(ValueError, match="mảng rỗng"):
        transform_zscore(data, [0], [1])


@pytest.mark.parametrize("data", [[[1, "abc"]], [[None]], [[1 + 2j]], [[True]]])
def test_non_numeric_array(data):
    """Chặn chữ, giá trị thiếu, số phức và boolean trước phép chuẩn hóa."""
    with pytest.raises(ValueError, match="số thực"):
        fit_zscore(data)
    with pytest.raises(ValueError, match="số thực"):
        transform_zscore(data, [0], [1])


@pytest.mark.parametrize("data", [[[np.nan]], [[np.inf]], [[-np.inf]]])
def test_non_finite_array(data):
    """NaN và vô hạn làm z-score vô nghĩa nên phải báo lỗi rõ ràng."""
    with pytest.raises(ValueError, match="số hữu hạn"):
        fit_zscore(data)
    with pytest.raises(ValueError, match="số hữu hạn"):
        transform_zscore(data, [0], [1])


@pytest.mark.parametrize("data", [5, np.ones((2, 2, 2))])
def test_invalid_dimensions(data):
    """Không tự đoán hàng và cột khi dữ liệu không phải 1D hoặc 2D."""
    with pytest.raises(ValueError, match="một chiều hoặc hai chiều"):
        fit_zscore(data)
    with pytest.raises(ValueError, match="một chiều hoặc hai chiều"):
        transform_zscore(data, [0], [1])


@pytest.mark.parametrize("mean,std,message", [
    ([0, 1], [1], "Số cột"),
    ([0], [1, 2], "Số cột"),
    ([[0]], [1], "vector một chiều"),
    ([0], [-1], "không được âm"),
    ([np.nan], [1], "số hữu hạn"),
    ([0], ["bad"], "số thực"),
])
def test_invalid_parameters(mean, std, message):
    """Tham số sai phải bị chặn để tránh broadcasting cho ra kết quả nhầm."""
    with pytest.raises(ValueError, match=message):
        transform_zscore([[1], [2]], mean, std)


def test_split_ten_samples_without_loss_or_overlap():
    """10 mẫu chia 20% ra 8/2, hợp đúng dữ liệu gốc và không trùng mẫu."""
    data = np.arange(10)
    original = data.copy()
    train, test = train_test_split(data)
    assert len(train) == 8 and len(test) == 2
    assert set(train).isdisjoint(test)
    np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), original)
    np.testing.assert_array_equal(data, original)


def test_split_rounds_test_size_up():
    """7 mẫu chia 20% làm tròn lên 2 test, còn 5 train."""
    train, test = train_test_split(np.arange(7), test_size=0.2)
    assert (len(train), len(test)) == (5, 2)


@pytest.mark.parametrize("stratify", [False, True])
def test_split_preserves_feature_label_pairs(stratify):
    """Hai cột và nhãn đi cùng chỉ số gốc, không sửa dữ liệu hay mất mẫu."""
    ids = np.arange(10)
    data = np.column_stack([ids, ids * 10])
    labels = ids % 2
    original_data, original_labels = data.copy(), labels.copy()
    train, test, y_train, y_test = train_test_split(data, labels, stratify=stratify)
    assert train.shape == (8, 2) and test.shape == (2, 2)
    assert set(train[:, 0]).isdisjoint(test[:, 0])
    np.testing.assert_array_equal(np.sort(np.concatenate([train[:, 0], test[:, 0]])), ids)
    np.testing.assert_array_equal(y_train, train[:, 0] % 2)
    np.testing.assert_array_equal(y_test, test[:, 0] % 2)
    np.testing.assert_array_equal(train[:, 1], train[:, 0] * 10)
    np.testing.assert_array_equal(test[:, 1], test[:, 0] * 10)
    np.testing.assert_array_equal(data, original_data)
    np.testing.assert_array_equal(labels, original_labels)


def test_stratified_split_keeps_class_proportions():
    """20 mẫu gồm 12/8 của hai lớp: test 5 gồm 3/2, train 15 gồm 9/6."""
    data = np.arange(20)
    labels = np.array(["A"] * 12 + ["B"] * 8)
    train, test, y_train, y_test = train_test_split(data, labels, test_size=0.25, stratify=True)
    assert (len(train), len(test)) == (15, 5)
    assert np.count_nonzero(y_train == "A") == 9
    assert np.count_nonzero(y_train == "B") == 6
    assert np.count_nonzero(y_test == "A") == 3
    assert np.count_nonzero(y_test == "B") == 2
    np.testing.assert_array_equal(y_train, labels[train])
    np.testing.assert_array_equal(y_test, labels[test])


@pytest.mark.parametrize("counts,ratio", [([5, 5], 0.3), ([2, 2, 16], 0.15)])
def test_stratified_rounding_keeps_all_classes(counts, ratio):
    """Làm tròn vẫn giữ đúng tổng test và ít nhất một mẫu mỗi lớp ở mỗi tập."""
    labels = np.repeat(np.arange(len(counts)), counts)
    data = np.arange(len(labels))
    train, test, y_train, y_test = train_test_split(data, labels, test_size=ratio, stratify=True)
    assert len(test) == int(np.ceil(len(data) * ratio))
    assert set(y_train) == set(y_test) == set(labels)
    assert set(train).isdisjoint(test)
    np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), data)


@pytest.mark.parametrize("stratify", [False, True])
def test_split_seed_reproducibility(stratify):
    """Cùng seed cho cùng kết quả; hai seed chọn sẵn cho cách chia khác nhau."""
    data = np.arange(20)
    labels = data % 2
    first = train_test_split(data, labels, seed=42, stratify=stratify)
    repeated = train_test_split(data, labels, seed=42, stratify=stratify)
    different = train_test_split(data, labels, seed=43, stratify=stratify)
    for actual, expected in zip(first, repeated):
        np.testing.assert_array_equal(actual, expected)
    assert set(first[1]) != set(different[1])


def test_split_preserves_duplicate_sample_multiplicity():
    """Hai dòng có cùng giá trị vẫn là hai mẫu và không được tự loại trùng."""
    data = np.array([1, 1, 2, 2, 3, 3, 4, 4, 5, 5])
    train, test = train_test_split(data)
    np.testing.assert_array_equal(np.sort(np.concatenate([train, test])), data)


@pytest.mark.parametrize("ratio", [0, 1, -0.1, 1.1, np.nan, np.inf, "0.2", True])
def test_split_invalid_ratio(ratio):
    """Tỉ lệ phải là số hữu hạn nằm hẳn giữa 0 và 1."""
    with pytest.raises(ValueError, match="Tỉ lệ test"):
        train_test_split(np.arange(10), test_size=ratio)


@pytest.mark.parametrize("data", [[], [1], np.empty((2, 0))])
def test_split_too_few_samples(data):
    """Không chia dữ liệu rỗng hoặc chỉ có một mẫu."""
    with pytest.raises(ValueError, match="quá ít mẫu"):
        train_test_split(data)


def test_split_ratio_leaves_no_train():
    """Hai mẫu với test 90% không thể giữ mẫu train sau khi làm tròn."""
    with pytest.raises(ValueError, match="tập train"):
        train_test_split([1, 2], test_size=0.9)


def test_stratified_singleton_class():
    """Lớp có một mẫu không thể xuất hiện trong cả hai tập."""
    with pytest.raises(ValueError, match="Lớp có quá ít mẫu"):
        train_test_split(np.arange(10), [0] * 9 + [1], stratify=True)


@pytest.mark.parametrize("ratio", [0.1, 0.9])
def test_stratified_partition_too_small(ratio):
    """Hai lớp cần ít nhất hai mẫu trong mỗi tập để giữ đủ lớp."""
    with pytest.raises(ValueError, match="mỗi lớp xuất hiện"):
        train_test_split(np.arange(10), [0] * 5 + [1] * 5, test_size=ratio, stratify=True)


def test_stratified_requires_labels():
    """Phải có nhãn mới biết lớp để chia phân tầng."""
    with pytest.raises(ValueError, match="Cần truyền nhãn"):
        train_test_split(np.arange(10), stratify=True)


@pytest.mark.parametrize("labels", [[0, 1], [[0]] * 10, [np.nan] * 10, [None] * 10, [""] * 10])
def test_split_invalid_labels(labels):
    """Nhãn phải đủ mẫu, một chiều và không thiếu giá trị."""
    with pytest.raises(ValueError, match="Nhãn"):
        train_test_split(np.arange(10), labels)


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_split_invalid_seed(seed):
    """Báo lỗi tiếng Việt khi seed không phải số nguyên không âm."""
    with pytest.raises(ValueError, match="Seed"):
        train_test_split(np.arange(10), seed=seed)


def test_binary_metrics_hand_calculated():
    """10 khách có TP=2, FP=1, TN=5, FN=2, đối chiếu bốn độ đo bằng tay."""
    actual = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    predicted = np.array([1, 1, 0, 0, 1, 0, 0, 0, 0, 0])
    actual_before, predicted_before = actual.copy(), predicted.copy()
    matrix = confusion_matrix(actual, predicted)
    assert matrix == {"TP": 2, "FP": 1, "TN": 5, "FN": 2}
    metrics = classification_metrics(matrix)
    assert metrics == pytest.approx({
        "accuracy": 0.7, "precision": 2 / 3, "recall": 0.5, "f1": 4 / 7,
    })
    assert round(metrics["precision"], 4) == 0.6667
    assert round(metrics["f1"], 4) == 0.5714
    np.testing.assert_array_equal(actual, actual_before)
    np.testing.assert_array_equal(predicted, predicted_before)


def test_no_positive_predictions():
    """Không báo khách nào rời bỏ: precision, recall, F1 bằng 0."""
    matrix = confusion_matrix([1, 1, 0, 0], [0, 0, 0, 0])
    assert matrix == {"TP": 0, "FP": 0, "TN": 2, "FN": 2}
    with np.errstate(divide="raise", invalid="raise"):
        metrics = classification_metrics(matrix)
    assert metrics == {"accuracy": 0.5, "precision": 0, "recall": 0, "f1": 0}


@pytest.mark.parametrize("actual,predicted,expected", [
    ([0, 0], [0, 0], {"accuracy": 1, "precision": 0, "recall": 0, "f1": 0}),
    ([0, 0], [1, 1], {"accuracy": 0, "precision": 0, "recall": 0, "f1": 0}),
    ([1, 1], [1, 1], {"accuracy": 1, "precision": 1, "recall": 1, "f1": 1}),
])
def test_single_class_metrics(actual, predicted, expected):
    """Một lớp vẫn đánh giá được, kể cả khi không có khách thực sự rời bỏ."""
    with np.errstate(divide="raise", invalid="raise"):
        assert classification_metrics(confusion_matrix(actual, predicted)) == expected


def test_all_zero_confusion():
    """Ma trận toàn 0 trả bốn độ đo 0 mà không chia cho 0."""
    with np.errstate(divide="raise", invalid="raise"):
        assert classification_metrics({"TP": 0, "FP": 0, "TN": 0, "FN": 0}) == {
            "accuracy": 0, "precision": 0, "recall": 0, "f1": 0,
        }


@pytest.mark.parametrize("actual,predicted,positive", [
    ([0, 0, 1, 1], [0, 1, 0, 1], 0),
    (["roi_bo", "roi_bo", "o_lai", "o_lai"],
     ["roi_bo", "o_lai", "roi_bo", "o_lai"], "roi_bo"),
])
def test_custom_positive_label(actual, predicted, positive):
    """Đổi nhãn dương vẫn đếm đúng bốn nhóm khách."""
    assert confusion_matrix(actual, predicted, positive_label=positive) == {
        "TP": 1, "FP": 1, "TN": 1, "FN": 1,
    }


def test_confusion_mismatched_lengths():
    """Không thể ghép khách thật với dự đoán khi số mẫu khác nhau."""
    with pytest.raises(ValueError, match="cùng độ dài"):
        confusion_matrix([1, 0], [1])


@pytest.mark.parametrize("actual,predicted", [([], []), ([], [1]), ([1], [])])
def test_confusion_empty_arrays(actual, predicted):
    """Mảng nhãn rỗng phải báo lỗi tiếng Việt thay vì tính kết quả giả."""
    with pytest.raises(ValueError, match="mảng rỗng"):
        confusion_matrix(actual, predicted)


@pytest.mark.parametrize("actual,predicted,message", [
    ([[1], [0]], [1, 0], "một chiều"),
    ([1, 0], [1, np.nan], "NaN"),
    ([1, None], [1, 0], "giá trị thiếu"),
    ([1, 0, 2], [1, 0, 2], "nhị phân"),
    ([0, 2], [0, 2], "nhị phân"),
])
def test_confusion_invalid_labels(actual, predicted, message):
    """Chặn nhãn thiếu hoặc nhiều lớp để số đếm nhị phân không bị sai."""
    with pytest.raises(ValueError, match=message):
        confusion_matrix(actual, predicted)


@pytest.mark.parametrize("matrix", [
    {"TP": 1}, {"TP": -1, "FP": 0, "TN": 0, "FN": 0},
    {"TP": 1.5, "FP": 0, "TN": 0, "FN": 0},
])
def test_metrics_invalid_counts(matrix):
    """Bảng đếm thiếu khóa hoặc số đếm sai phải báo lỗi tiếng Việt."""
    with pytest.raises(ValueError, match="khóa|số nguyên không âm"):
        classification_metrics(matrix)
