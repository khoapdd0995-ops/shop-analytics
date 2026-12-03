"""Kiểm tra chuẩn hóa bằng các ví dụ nhỏ tính tay được."""

import numpy as np
import pytest

from src.ml import fit_zscore, transform_zscore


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
