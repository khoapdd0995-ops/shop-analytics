"""Đối chiếu RFM bằng các đơn hàng nhỏ tính tay được."""

import pandas as pd
import pytest

from src.rfm import calculate_rfm


@pytest.fixture
def orders():
    """Khách A có hai đơn tổng 150000, khách B có một đơn tổng 80000."""
    return pd.DataFrame({
        "khach": ["A", "A", "A", "B"],
        "don": ["O1", "O2", "O2", "O3"],
        "ngay": ["2025-01-10", "2025-01-20", "2025-01-20", "2025-01-05"],
        "tien": [100000, 30000, 20000, 80000],
    })


@pytest.fixture
def columns():
    """Tên cột được truyền tường minh để không phụ thuộc file mẫu."""
    return dict(customer_col="khach", order_col="don", date_col="ngay", total_col="tien")


def test_rfm_fixed_snapshot(orders, columns):
    """Ngày 31/1: A có R=11,F=2,M=150000; B có R=26,F=1,M=80000."""
    original = orders.copy(deep=True)
    actual = calculate_rfm(orders, snapshot_date="2025-01-31", **columns)
    expected = pd.DataFrame({
        "Recency": [11, 26], "Frequency": [2, 1], "Monetary": [150000, 80000],
    }, index=pd.Index(["A", "B"], name="khach"))
    pd.testing.assert_frame_equal(actual, expected)
    assert actual.attrs["snapshot_date"] == pd.Timestamp("2025-01-31")
    pd.testing.assert_frame_equal(orders, original)


def test_frequency_counts_unique_orders(orders, columns):
    """O2 có hai dòng nhưng chỉ là một lần mua, thành tiền vẫn cộng cả hai."""
    result = calculate_rfm(orders[orders["don"] == "O2"], **columns)
    assert result.loc["A", "Frequency"] == 1
    assert result.loc["A", "Monetary"] == 50000


def test_default_snapshot(orders, columns):
    """Ngày cuối 20/1 nên chốt mặc định 21/1: R của A=1, B=16."""
    result = calculate_rfm(orders, **columns)
    assert result.attrs["snapshot_date"] == pd.Timestamp("2025-01-21")
    assert result.loc["A", "Recency"] == 1
    assert result.loc["B", "Recency"] == 16


def test_snapshot_before_purchase(orders, columns):
    """Không chấp nhận ngày chốt sớm hơn bất kỳ ngày mua nào trong dữ liệu."""
    with pytest.raises(ValueError, match="Ngày chốt không được sớm hơn"):
        calculate_rfm(orders, snapshot_date="2025-01-19", **columns)


def test_snapshot_on_last_purchase(orders, columns):
    """Ngày chốt trùng ngày mua cuối cho Recency bằng 0."""
    result = calculate_rfm(orders, snapshot_date="2025-01-20", **columns)
    assert result.loc["A", "Recency"] == 0


def test_calendar_days_with_time(orders, columns):
    """Giờ mua khác nhau vẫn tính số ngày lịch, tránh thiếu một ngày."""
    data = orders.copy()
    data["ngay"] = pd.to_datetime(data["ngay"]) + pd.Timedelta(hours=23)
    result = calculate_rfm(data, snapshot_date="2025-01-31", **columns)
    assert result.loc["A", "Recency"] == 11
    assert result.loc["B", "Recency"] == 26


@pytest.mark.parametrize("column", ["khach", "don", "ngay", "tien"])
def test_missing_column(orders, columns, column):
    """Thông báo tiếng Việt phải chỉ rõ cột đang thiếu."""
    with pytest.raises(ValueError, match=f"Thiếu cột.*{column}"):
        calculate_rfm(orders.drop(columns=column), **columns)


def test_empty_data(orders, columns):
    """Không tạo bảng RFM giả khi dữ liệu không có dòng nào."""
    with pytest.raises(ValueError, match="Dữ liệu rỗng"):
        calculate_rfm(orders.iloc[:0], **columns)


def test_renamed_columns(orders):
    """Đổi toàn bộ tên cột đầu vào vẫn ra cùng RFM."""
    renamed = orders.rename(columns={"khach": "buyer", "don": "invoice", "ngay": "purchased", "tien": "amount"})
    result = calculate_rfm(
        renamed, customer_col="buyer", order_col="invoice", date_col="purchased",
        total_col="amount", snapshot_date="2025-01-31",
    )
    assert result.loc["A"].to_dict() == {"Recency": 11, "Frequency": 2, "Monetary": 150000}


@pytest.mark.parametrize("snapshot", ["not-a-date", pd.NaT])
def test_invalid_snapshot(orders, columns, snapshot):
    """Ngày chốt sai hoặc thiếu phải có thông báo tiếng Việt."""
    with pytest.raises(ValueError, match="Ngày chốt"):
        calculate_rfm(orders, snapshot_date=snapshot, **columns)
