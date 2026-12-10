"""Đối chiếu thống kê bằng công thức và ví dụ tính tay."""

import numpy as np
import pandas as pd
import pytest

from src.stats import (
    describe_numeric, detect_outliers_iqr, frequency_table, histogram_values, mode_of,
)


VALUES = [60, 70, 85, 90, 90, 100, 120, 125, 220, 10000]


@pytest.mark.parametrize("missing", [[], [np.nan], [None]])
def test_numeric_hand_calculated(missing):
    """Một chi tiêu lớn kéo trung bình 1096, còn trung vị chỉ 95."""
    result = describe_numeric(pd.Series(VALUES + missing))
    expected_std = (sum((x - 1096) ** 2 for x in VALUES) / 9) ** 0.5
    assert result.to_dict() == pytest.approx(dict(
        n=10, missing=len(missing), mean=1096, trimmed_mean=112.5,
        median=95, std=expected_std, min=60, p25=86.25, p75=123.75,
        max=10000, range=9940,
    ))


def test_iqr_hand_calculated():
    """Rào 30 và 180 chỉ loại 220 cùng 10000, mẫu số bỏ qua thiếu."""
    assert detect_outliers_iqr(VALUES + [None]).to_dict() == pytest.approx(dict(
        below=0, above=2, total=2, ratio=0.2, lower_fence=30, upper_fence=180,
    ))
    assert detect_outliers_iqr([-100, 0, 0, 0, 100])["below"] == 1
    assert detect_outliers_iqr([30, 60, 90], factor=0)["total"] == 2
    assert detect_outliers_iqr([1, 1, 1])["total"] == 0


def test_small_numeric_inputs():
    """Một mẫu có std=0; hai mẫu chưa đủ cắt hai đầu; chuỗi số vẫn nhận."""
    one = describe_numeric(["5"])
    assert one["std"] == 0 and np.isnan(one["trimmed_mean"])
    two = describe_numeric(np.array([1, 3]))
    assert two["std"] == pytest.approx(2 ** 0.5)
    assert np.isnan(two["trimmed_mean"])


@pytest.mark.parametrize("values", [[], [None, np.nan], pd.Series([pd.NA], dtype="Float64")])
def test_empty_or_all_missing(values):
    """Không có số hợp lệ vẫn trả cấu trúc đầy đủ với thống kê NaN."""
    result = describe_numeric(values)
    assert result["n"] == 0 and result["missing"] == len(values)
    assert result.drop(["n", "missing"]).isna().all()
    outliers = detect_outliers_iqr(values)
    assert outliers["total"] == 0 and np.isnan(outliers["ratio"])
    assert np.isnan(outliers["lower_fence"]) and np.isnan(outliers["upper_fence"])


def test_frequency_hand_calculated():
    """Phần trăm là 4/9 khi bỏ thiếu, 4/10 khi tính cả thiếu."""
    values = ["Single"] * 4 + ["Married"] * 3 + ["Divorced"] * 2 + [None]
    table = frequency_table(values)
    assert table["value"].tolist() == ["Single", "Married", "Divorced"]
    assert table["count"].tolist() == [4, 3, 2]
    assert table["percentage"].tolist() == pytest.approx([400/9, 300/9, 200/9])
    full = frequency_table(values, include_missing=True)
    assert full["count"].tolist() == [4, 3, 2, 1]
    assert full["percentage"].tolist() == [40, 30, 20, 10]
    assert pd.isna(full.iloc[-1]["value"])
    assert mode_of(values) == "Single"
    assert frequency_table(values, top=1).iloc[0]["percentage"] == pytest.approx(400/9)


def test_frequency_ties_empty_and_missing():
    """Hòa chọn chữ cái; các kiểu thiếu gộp cùng một dòng."""
    values = ["B", "A", "B", "A"]
    assert frequency_table(values)["value"].tolist() == ["A", "B"]
    assert mode_of(values) == "A"
    assert mode_of([None]) is None
    assert frequency_table([]).columns.tolist() == ["value", "count", "percentage"]
    assert frequency_table([None]).empty
    assert frequency_table([None, np.nan, pd.NA], include_missing=True)["count"].tolist() == [3]


@pytest.mark.parametrize("values", [["abc"], [1, "bad", None], [np.inf], [-np.inf], [[1, 2]]])
def test_invalid_numeric(values):
    """Không biến số sai thành thiếu để tránh báo thống kê sai."""
    for function in (describe_numeric, detect_outliers_iqr, histogram_values):
        with pytest.raises(ValueError, match="chuyển được sang số"):
            function(values)


@pytest.mark.parametrize("factor", [-1, "1.5", None, np.nan, np.inf, True])
def test_invalid_factor(factor):
    """Ngưỡng phải là số hữu hạn không âm."""
    with pytest.raises(ValueError, match="factor.*không âm"):
        detect_outliers_iqr(VALUES, factor=factor)


@pytest.mark.parametrize("top", [0, -1, 1.5, "2", None, True])
def test_invalid_top(top):
    """Chặn số dòng top không phải số nguyên dương."""
    with pytest.raises(ValueError, match="top.*số nguyên"):
        frequency_table(["A"], top=top)


def test_histogram_log():
    """Log10 của 1,10,100 là 0,1,2; loại chính xác hai số không dương."""
    values, removed = histogram_values([-1, 0, 1, 10, 100, None], log=True)
    np.testing.assert_allclose(values, [0, 1, 2])
    assert removed == 2
    values, removed = histogram_values([-1, 0, 1])
    np.testing.assert_array_equal(values, [-1, 0, 1])
    assert removed == 0
