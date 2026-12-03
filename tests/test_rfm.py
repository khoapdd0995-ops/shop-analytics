"""Đối chiếu RFM bằng các đơn hàng nhỏ tính tay được."""

import numpy as np
import pandas as pd
import pytest

from src.rfm import calculate_rfm, kmeans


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


def test_kmeans_hand_calculated():
    """Hai cặp điểm có tâm y=0.5 và 10.5, mỗi điểm cách tâm 0.5."""
    data = np.array([[0, 0], [0, 1], [10, 10], [10, 11]])
    initial = np.array([[0, 0], [10, 10]])
    original, initial_before = data.copy(), initial.copy()
    labels, centroids, inertia, iterations = kmeans(data, 2, initial_centroids=initial)
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    np.testing.assert_allclose(centroids, [[0, 0.5], [10, 10.5]])
    assert inertia == pytest.approx(1.0)
    assert 1 <= iterations <= 100
    np.testing.assert_array_equal(data, original)
    np.testing.assert_array_equal(initial, initial_before)


def test_kmeans_one_cluster():
    """k=1 với 0,2,4 có tâm 2 và inertia=4+0+4=8."""
    labels, centroids, inertia, _ = kmeans([[0], [2], [4]], 1)
    np.testing.assert_array_equal(labels, [0, 0, 0])
    np.testing.assert_allclose(centroids, [[2]])
    assert inertia == pytest.approx(8)


def test_kmeans_one_cluster_per_point():
    """k bằng số điểm khác nhau thì mỗi điểm ở ngay tâm, inertia bằng 0."""
    data = np.array([[0, 0], [0, 1], [10, 10], [10, 11]])
    labels, centroids, inertia, _ = kmeans(data, 4)
    assert len(np.unique(labels)) == 4
    np.testing.assert_allclose(centroids[labels], data)
    assert inertia == 0


def test_kmeans_empty_clusters_use_farthest_distinct_points():
    """Hai cụm rỗng lấy 10 rồi 2, là hai điểm xa tâm 0 nhất."""
    with np.errstate(divide="raise", invalid="raise"):
        labels, centroids, inertia, iterations = kmeans(
            [[0], [2], [10]], 3, initial_centroids=[[0], [0], [0]], max_iter=1,
        )
    np.testing.assert_allclose(centroids, [[4], [10], [2]])
    assert np.isfinite(centroids).all() and np.isfinite(inertia)
    assert len(labels) == 3 and iterations == 1


def test_kmeans_duplicate_points():
    """Dữ liệu trùng nhau vẫn trả kết quả hữu hạn dù không đủ k nhóm có khách."""
    labels, centroids, inertia, iterations = kmeans([[1, 1]] * 4, 3)
    assert len(labels) == 4 and np.isfinite(centroids).all()
    assert inertia == 0 and iterations <= 100


def test_kmeans_same_seed():
    """Cùng seed cho cùng nhãn, tâm, inertia và số vòng của lần tốt nhất."""
    data = np.array([[0, 0], [0, 1], [2, 3], [10, 10], [10, 11], [20, 5]])
    first, repeated = kmeans(data, 3, seed=42), kmeans(data, 3, seed=42)
    np.testing.assert_array_equal(first[0], repeated[0])
    np.testing.assert_array_equal(first[1], repeated[1])
    assert first[2:] == repeated[2:]


def test_kmeans_multiple_initializations_select_best():
    """Thêm lần khởi tạo không thể có inertia tệ hơn lần đầu cùng seed."""
    data = [[0], [1], [2], [5], [9], [10], [11], [20], [21]]
    once = kmeans(data, 3, seed=42, n_init=1)
    multiple = kmeans(data, 3, seed=42, n_init=10)
    assert multiple[2] <= once[2]


def test_kmeans_iteration_limit_returns_consistent_result():
    """Hết một vòng vẫn trả nhãn gần tâm cuối và inertia tính từ đúng tâm đó."""
    data = np.array([[0], [2], [3], [10]])
    labels, centroids, inertia, iterations = kmeans(
        data, 2, initial_centroids=[[0], [2]], max_iter=1, tol=0,
    )
    assert iterations == 1
    distances = ((data[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_array_equal(labels, np.argmin(distances, axis=1))
    assert inertia == pytest.approx(np.sum((data - centroids[labels]) ** 2))


def test_kmeans_tolerance_stops_early():
    """Tâm dịch chuyển dưới ngưỡng cho phép thì dừng sau một vòng."""
    _, _, _, iterations = kmeans([[0], [2]], 1, initial_centroids=[[0]], tol=3)
    assert iterations == 1


def test_kmeans_one_dimensional_data():
    """Mảng một chiều được hiểu là một đặc trưng của nhiều khách."""
    labels, centroids, inertia, _ = kmeans([0, 2, 10, 12], 2, initial_centroids=[0, 10])
    np.testing.assert_array_equal(labels, [0, 0, 1, 1])
    np.testing.assert_allclose(centroids, [[1], [11]])
    assert inertia == pytest.approx(4)


@pytest.mark.parametrize("data,message", [
    ([], "rỗng"), (np.empty((2, 0)), "rỗng"),
    ([["abc"]], "số thực"), ([[None]], "số thực"),
    ([[np.nan]], "NaN"), ([[np.inf]], "vô hạn"),
    (np.ones((2, 2, 2)), "một chiều hoặc hai chiều"),
])
def test_kmeans_invalid_data(data, message):
    """Dữ liệu rỗng hoặc không phải số hữu hạn phải báo lỗi tiếng Việt."""
    with pytest.raises(ValueError, match=message):
        kmeans(data, 1)


@pytest.mark.parametrize("k", [0, -1, 3, 1.5, True])
def test_kmeans_invalid_cluster_count(k):
    """k phải là số nguyên từ 1 đến số điểm dữ liệu."""
    with pytest.raises(ValueError, match="k"):
        kmeans([[0], [1]], k)


@pytest.mark.parametrize("options,message", [
    ({"max_iter": 0}, "max_iter"), ({"max_iter": 1.5}, "max_iter"),
    ({"n_init": 0}, "n_init"), ({"seed": -1}, "Seed"),
    ({"tol": -1}, "tol"), ({"tol": np.nan}, "tol"),
    ({"initial_centroids": [[0, 1], [2, 3]]}, "Tâm khởi tạo"),
    ({"initial_centroids": [[0]]}, "Tâm khởi tạo"),
])
def test_kmeans_invalid_options(options, message):
    """Tham số sai không được âm thầm làm thay đổi cách gom nhóm khách."""
    with pytest.raises(ValueError, match=message):
        kmeans([[0], [1]], 2, **options)
