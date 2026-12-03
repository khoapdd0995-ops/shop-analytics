"""Kiểm tra đặc trưng, nhãn và biên cửa sổ bằng lịch sử mua nhỏ."""

import pandas as pd
import pytest

from src.churn import build_churn_dataset, default_cutoff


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
