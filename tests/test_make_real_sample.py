"""Đối chiếu lấy mẫu theo khách, giữ nguyên lịch sử và thứ tự dòng nguồn."""

import numpy as np
import pandas as pd
import pytest

from scripts.make_real_sample import main, make_real_sample, sample_customers
from scripts.prepare_online_retail import COLUMNS


@pytest.fixture
def orders():
    """50 khách, mỗi khách đủ mua/hủy; xen kẽ 40 dòng thiếu mã khách."""
    rows = []
    for i in range(50):
        for j in range(5):
            rows.append([f"{'C' if j==4 else ''}O{i:03}-{j}", f"P{j}", "Item", -1 if j==4 else 2,
                         f"2025-{j+1:02}-01 08:00:00", 3.5, f"K{i:03}", "UK"])
        if i < 40:
            rows.append([f"M{i}", "PM", "Missing", 1, "2025-01-01 08:00:00", 1.0, None, "UK"])
    return pd.DataFrame(rows, columns=COLUMNS)


def test_customer_sample_keeps_every_purchase_and_cancellation(orders):
    """10% của 50 là 5 khách; mỗi khách giữ đủ 5 dòng kể cả dòng hủy."""
    original = orders.copy(deep=True)
    result = sample_customers(orders)
    customers = result.CustomerID.dropna().unique()
    assert len(customers) == 5
    for customer in customers:
        pd.testing.assert_frame_equal(result.loc[result.CustomerID.eq(customer)], orders.loc[orders.CustomerID.eq(customer)])
    assert result.InvoiceNo.str.startswith("C").sum() == 5
    assert result.CustomerID.isna().sum() == 4
    assert result.index.is_monotonic_increasing
    pd.testing.assert_frame_equal(result, orders.loc[result.index])
    pd.testing.assert_frame_equal(orders, original)


def test_sample_exact_rng_plan_and_seed_reproducibility(orders):
    """Cùng RNG chọn từ danh sách khách sắp xếp rồi chọn vị trí dòng thiếu."""
    result = sample_customers(orders, ratio=0.1, seed=42)
    pd.testing.assert_frame_equal(result, sample_customers(orders, ratio=0.1, seed=42))
    assert not result.equals(sample_customers(orders, ratio=0.1, seed=43))
    rng = np.random.default_rng(42)
    chosen = rng.choice(sorted(orders.CustomerID.dropna().unique()), size=5, replace=False)
    missing = rng.choice(np.flatnonzero(orders.CustomerID.isna()), size=4, replace=False)
    expected = orders.loc[orders.CustomerID.isin(chosen) | orders.index.isin(missing)]
    pd.testing.assert_frame_equal(result, expected)


def test_rounding_half_up_full_ratio_and_duplicate_indices(orders):
    """2,5 khách làm tròn lên 3; tỉ lệ 1 giữ đủ dòng ngay cả khi trùng index."""
    subset = orders.loc[orders.CustomerID.isna() | orders.CustomerID.isin([f"K{i:03}" for i in range(25)])]
    assert sample_customers(subset, ratio=0.1).CustomerID.nunique() == 3
    duplicate = orders.copy()
    duplicate.index = [0]*len(duplicate)
    pd.testing.assert_frame_equal(sample_customers(duplicate, ratio=1), duplicate)


def test_missing_ids_include_blank_and_tiny_sample_rounds_zero(orders):
    """Ô trống/khoảng trắng cũng là thiếu, mẫu quá ít không tự tăng tỉ lệ."""
    missing = orders.loc[orders.CustomerID.isna()].copy()
    missing.loc[missing.index[::2], "CustomerID"] = "  "
    assert len(sample_customers(missing, ratio=0.1)) == 4
    assert sample_customers(orders.iloc[:1], ratio=0.1).empty


@pytest.mark.parametrize("ratio", [0, -0.1, 1.1, float("nan"), True, "0.1"])
def test_invalid_sample_ratio(orders, ratio):
    """Chặn tỉ lệ không hợp lệ trước khi chọn khách."""
    with pytest.raises(ValueError, match="Tỉ lệ"):
        sample_customers(orders, ratio=ratio)


@pytest.mark.parametrize("seed", [-1, 1.5, True])
def test_invalid_sample_seed(orders, seed):
    """Seed phải là số nguyên không âm để có thể tái lập."""
    with pytest.raises(ValueError, match="Seed"):
        sample_customers(orders, seed=seed)


def test_missing_customer_column():
    """Không lấy mẫu nếu thiếu cột xác định lịch sử khách."""
    with pytest.raises(ValueError, match="CustomerID"):
        sample_customers(pd.DataFrame({"other": [1]}))


def test_make_sample_file_report_and_cli(orders, tmp_path, capsys):
    """Ghi UTF-8, không index; báo cáo đúng số dòng, khách và kích thước thực."""
    source, output = tmp_path / "source.csv", tmp_path / "nested" / "sample.csv"
    orders.to_csv(source, index=False, encoding="utf-8")
    result = make_real_sample(source, output)
    actual = pd.read_csv(output, dtype=object, encoding="utf-8")
    assert actual.columns.tolist() == COLUMNS and len(actual) == len(result) == 29
    assert actual.CustomerID.nunique() == 5
    assert str(output.stat().st_size) in capsys.readouterr().out.replace(",", "")
    main(["--input", str(source), "--output", str(output), "--ratio", "0.1", "--seed", "42"])
    pd.testing.assert_frame_equal(pd.read_csv(output, dtype=object), actual)
