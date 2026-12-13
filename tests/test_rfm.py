"""Đối chiếu RFM bằng các đơn hàng nhỏ tính tay được."""

import numpy as np
import pandas as pd
import pytest

from src.rfm import (
    calculate_rfm, choose_k, compare_rfm_normalizations, kmeans, normalize_rfm,
    silhouette_samples, silhouette_score, summarize_clusters,
)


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


def test_silhouette_hand_calculated():
    """a=1; b lần lượt 10.5,9.5,9.5,10.5, trung bình s xấp xỉ 0.8997."""
    data = np.array([[0], [1], [10], [11]])
    labels = np.array([0, 0, 1, 1])
    original = data.copy()
    actual = silhouette_samples(data, labels)
    expected = [19 / 21, 17 / 19, 17 / 19, 19 / 21]
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual, [0.9048, 0.8947, 0.8947, 0.9048], atol=0.00005)
    assert silhouette_score(data, labels) == pytest.approx(np.mean(expected))
    assert round(silhouette_score(data, labels), 4) == 0.8997
    np.testing.assert_array_equal(data, original)


def test_silhouette_singleton_cluster():
    """Khách duy nhất trong nhóm có s=0; hai khách còn lại vẫn tính bình thường."""
    with np.errstate(divide="raise", invalid="raise"):
        scores = silhouette_samples([[0], [1], [10]], [0, 0, 1])
    np.testing.assert_allclose(scores, [0.9, 8 / 9, 0])


def test_silhouette_zero_distances():
    """Hai nhóm tọa độ trùng nhau có a=b=0 nên nhận điểm 0, không chia 0."""
    with np.errstate(divide="raise", invalid="raise"):
        np.testing.assert_array_equal(silhouette_samples([[0]] * 4, [0, 0, 1, 1]), [0] * 4)
        assert silhouette_score([[0]] * 4, [0, 0, 1, 1]) == 0


@pytest.mark.parametrize("function", [silhouette_samples, silhouette_score])
def test_silhouette_one_cluster(function):
    """Không thể tính b khi mọi khách đều ở cùng một nhóm."""
    with pytest.raises(ValueError, match="chỉ có một cụm"):
        function([[0], [1], [2]], [0, 0, 0])


@pytest.mark.parametrize("function", [silhouette_samples, silhouette_score])
def test_silhouette_label_length_mismatch(function):
    """Nhãn và khách phải có cùng số mẫu để ghép đúng nhóm."""
    with pytest.raises(ValueError, match="cùng độ dài"):
        function([[0], [1], [10]], [0, 1])


def test_silhouette_all_singletons():
    """Số nhóm bằng số khách không phải một phép phân cụm hợp lệ để đánh giá."""
    with pytest.raises(ValueError, match="nhỏ hơn số điểm"):
        silhouette_samples([[0], [1], [10]], [0, 1, 2])


def test_silhouette_nonconsecutive_string_labels():
    """Tên cụm không bắt buộc là số 0,1 liên tiếp."""
    actual = silhouette_samples([0, 1, 10, 11], ["A", "A", "B", "B"])
    np.testing.assert_allclose(actual, [19 / 21, 17 / 19, 17 / 19, 19 / 21])


def test_silhouette_negative_score():
    """Khách gán xa nhóm của mình hơn nhóm khác có silhouette âm."""
    scores = silhouette_samples([0, 10, 1, 11], [0, 0, 1, 1])
    assert (scores < 0).all()


def test_silhouette_sampling_is_reproducible_and_matches_selected_subset():
    """Giới hạn 12/60 khách; seed chọn đúng mẫu tính tay bằng lời gọi không lấy mẫu."""
    data = np.concatenate([np.arange(30), np.arange(30) * 2 + 100]).reshape(-1, 1)
    labels = np.repeat([0, 1], 30)
    selected = np.random.default_rng(42).choice(60, size=12, replace=False)
    first = silhouette_score(data, labels, max_samples=12, seed=42)
    repeated = silhouette_score(data, labels, max_samples=12, seed=42)
    different = silhouette_score(data, labels, max_samples=12, seed=43)
    expected = silhouette_samples(data[selected], labels[selected]).mean()
    assert first == repeated
    assert first == pytest.approx(expected)
    assert first != different


def test_silhouette_small_data_uses_all_samples():
    """Khi chưa vượt giới hạn thì seed không thay đổi điểm trung bình."""
    data, labels = [0, 1, 10, 11], [0, 0, 1, 1]
    assert silhouette_score(data, labels, seed=42) == silhouette_score(data, labels, seed=43)


def test_choose_k_two_separated_groups():
    """Hai nhóm rất xa nhau phải được chọn là k=2 thay vì chia nhỏ thêm."""
    data = [[0], [0.1], [0.2], [0.3], [10], [10.1], [10.2], [10.3]]
    table, best = choose_k(data, seed=42)
    assert table.columns.tolist() == ["k", "silhouette", "inertia", "smallest_cluster", "WSS", "BSS", "BSS/TSS"]
    assert table["k"].tolist() == [2, 3, 4, 5, 6]
    assert best == 2
    assert table.loc[table["k"] == best, "silhouette"].iloc[0] == table["silhouette"].max()
    assert table["silhouette"].between(-1, 1).all()
    assert (table["inertia"] >= 0).all()


@pytest.mark.parametrize("k_min,k_max", [(1, 3), (2, 4), (3, 2)])
def test_choose_k_invalid_range(k_min, k_max):
    """Không được thử k lớn hơn số điểm trừ một hoặc khoảng k bị đảo ngược."""
    with pytest.raises(ValueError, match="Khoảng k"):
        choose_k([[0], [1], [10], [11]], k_min=k_min, k_max=k_max)


def test_choose_k_identical_points():
    """Nếu mọi điểm trùng nhau thì không giả vờ chọn được số cụm tốt nhất."""
    with pytest.raises(ValueError, match="Không có k nào"):
        choose_k([[1]] * 8)


@pytest.mark.parametrize("options,message", [
    ({"max_samples": 2}, "max_samples"),
    ({"max_samples": 3.5}, "max_samples"),
    ({"seed": -1}, "Seed"),
])
def test_silhouette_invalid_sampling_options(options, message):
    """Giới hạn lấy mẫu và seed phải hợp lệ trước khi cấp phát khoảng cách."""
    with pytest.raises(ValueError, match=message):
        silhouette_score([0, 1, 10, 11], [0, 0, 1, 1], **options)


@pytest.fixture
def clustered_rfm():
    """Bốn khách cho trung bình toàn bộ R=82.5,F=1.5,M=130."""
    return pd.DataFrame({
        "Recency": [10, 20, 100, 200], "Frequency": [3, 1, 1, 1],
        "Monetary": [300, 100, 50, 70], "cluster": [0, 0, 1, 1],
    }, index=["A", "B", "C", "D"])


def test_summarize_clusters_hand_calculated(clustered_rfm):
    """Hai nhóm đều 2 khách, 50%; trung bình lần lượt 15/2/200 và 150/1/60."""
    original = clustered_rfm.copy(deep=True)
    result = summarize_clusters(clustered_rfm)
    assert result.loc[0].to_dict() == {
        "customer_count": 2, "percentage": 50,
        "R_mean": 15, "F_mean": 2, "M_mean": 200,
        "R_level": "thấp", "F_level": "cao", "M_level": "cao",
    }
    assert result.loc[1].to_dict() == {
        "customer_count": 2, "percentage": 50,
        "R_mean": 150, "F_mean": 1, "M_mean": 60,
        "R_level": "cao", "F_level": "thấp", "M_level": "thấp",
    }
    assert result["percentage"].sum() == pytest.approx(100)
    pd.testing.assert_frame_equal(clustered_rfm, original)


@pytest.mark.parametrize("categorical", [False, True])
def test_summarize_clusters_missing_cluster_id(clustered_rfm, categorical):
    """Nhãn 0 và 2, thiếu cụm 1, không được sinh dòng cụm rỗng hoặc lỗi."""
    data = clustered_rfm.copy()
    data["cluster"] = [0, 0, 2, 2]
    if categorical:
        data["cluster"] = pd.Categorical(data["cluster"], categories=[0, 1, 2])
    result = summarize_clusters(data)
    assert result.index.tolist() == [0, 2]
    assert result["customer_count"].tolist() == [2, 2]
    assert result["percentage"].tolist() == [50, 50]


def test_summarize_clusters_weighted_global_average(clustered_rfm):
    """Mốc so sánh tính theo mọi khách, không lấy trung bình không trọng số giữa cụm."""
    data = clustered_rfm.copy()
    data["cluster"] = [0, 0, 0, 1]
    result = summarize_clusters(data)
    assert result.loc[0, "percentage"] == 75
    assert result.loc[1, "percentage"] == 25
    assert result.loc[0, "R_level"] == "thấp"
    assert result.loc[1, "R_level"] == "cao"


def test_summarize_clusters_equal_mean(clustered_rfm):
    """Quy ước bằng trung bình là cao, chỉ dùng hai từ cao hoặc thấp."""
    data = clustered_rfm.assign(Frequency=1)
    assert summarize_clusters(data)["F_level"].tolist() == ["cao", "cao"]


def test_summarize_clusters_custom_columns(clustered_rfm):
    """Có thể truyền tên cột để dùng bảng RFM mang tên khác."""
    data = clustered_rfm.rename(columns={"cluster": "cum", "Recency": "r", "Frequency": "f", "Monetary": "m"})
    result = summarize_clusters(data, cluster_col="cum", r_col="r", f_col="f", m_col="m")
    assert result.loc[0, "M_mean"] == 200


def test_summarize_clusters_empty(clustered_rfm):
    """Bảng rỗng phải báo tiếng Việt trước khi tính tỉ lệ phần trăm."""
    with pytest.raises(ValueError, match="RFM rỗng"):
        summarize_clusters(clustered_rfm.iloc[:0])


def test_summarize_clusters_missing_column(clustered_rfm):
    """Báo rõ cột cần có để tóm tắt cụm."""
    with pytest.raises(ValueError, match="Thiếu cột.*cluster"):
        summarize_clusters(clustered_rfm.drop(columns="cluster"))


def test_summarize_clusters_missing_label(clustered_rfm):
    """Không âm thầm bỏ khách thiếu nhãn khỏi mẫu số phần trăm."""
    with pytest.raises(ValueError, match="không được thiếu nhãn"):
        summarize_clusters(clustered_rfm.assign(cluster=[0, 0, 1, None]))


@pytest.mark.parametrize("method,expected", [
    ("minmax", [[0, 0, 0], [0.5, 0.5, 0.5], [1, 1, 1]]),
    ("zscore", [[-np.sqrt(1.5)] * 3, [0] * 3, [np.sqrt(1.5)] * 3]),
])
def test_normalize_rfm_methods(method, expected):
    """RFM chuẩn hóa đúng theo phương pháp chọn nhưng bảng gốc không thay đổi."""
    rfm = pd.DataFrame({"Recency": [10, 20, 30], "Frequency": [1, 2, 3], "Monetary": [100, 300, 500]})
    before = rfm.copy(deep=True)
    actual, params = normalize_rfm(rfm, method=method)
    np.testing.assert_allclose(actual, expected)
    assert isinstance(params, dict)
    pd.testing.assert_frame_equal(rfm, before)
    if method == "minmax":
        np.testing.assert_allclose(normalize_rfm(rfm)[0], expected)


def test_log_rfm_keeps_all_customers_and_original_values():
    """Log1p giữ cả 0 và khách cực lớn; chỉ đổi thang đo, không xóa dòng."""
    rfm = pd.DataFrame({"Recency": [0, 3, 99], "Frequency": [1, 3, 999], "Monetary": [0, 9, 99999]})
    original = rfm.copy(deep=True)
    normalized, params = normalize_rfm(rfm, "minmax", log_transform=True)
    logged = np.log1p(rfm.to_numpy())
    expected = (logged - logged.min(axis=0)) / (logged.max(axis=0) - logged.min(axis=0))
    np.testing.assert_allclose(normalized, expected)
    assert normalized.shape == (3, 3)
    pd.testing.assert_frame_equal(rfm, original)


def test_log_rfm_negative_values_not_silently_removed():
    """Dữ liệu âm phải báo lỗi thay vì tự bỏ khách để lấy log."""
    rfm = pd.DataFrame({"Recency": [1, 2], "Frequency": [1, 2], "Monetary": [-1, 100]})
    with pytest.raises(ValueError, match="không âm"):
        normalize_rfm(rfm, log_transform=True)


def test_four_normalizations_include_minimum_cluster_size():
    """Bốn tổ hợp có cùng số khách và cột cụm nhỏ nhất đúng nhãn K-Means."""
    rfm = pd.DataFrame({"Recency": [1, 2, 20, 21, 90, 99],
                        "Frequency": [10, 9, 4, 5, 1, 1], "Monetary": [500, 400, 200, 210, 50, 60]})
    comparison = compare_rfm_normalizations(rfm, k_min=2, k_max=3)
    assert len(comparison) == 8
    assert comparison.n_customers.eq(6).all()
    assert set(zip(comparison.normalization, comparison.log_transform)) == {
        ("minmax", False), ("minmax", True), ("zscore", False), ("zscore", True),
    }
    for row in comparison.itertuples():
        values, _ = normalize_rfm(rfm, row.normalization, log_transform=row.log_transform)
        labels, _, inertia, _ = kmeans(values, row.k)
        sizes = np.bincount(labels, minlength=row.k)
        assert row.min_cluster_size == sizes.min()
        assert row.max_cluster_size == sizes.max()
        assert row.inertia == pytest.approx(inertia)


def test_transform_log1p_formula():
    """log1p rồi min-max biến 0,1,3 thành 0,0.5,1 vì ln4=2ln2."""
    rfm = pd.DataFrame({"Recency": [0, 1, 3], "Frequency": [0, 1, 3], "Monetary": [0, 1, 3]})
    actual, _ = normalize_rfm(rfm, transform="log1p")
    np.testing.assert_allclose(actual, [[0] * 3, [0.5] * 3, [1] * 3])


def test_choose_k_smallest_cluster():
    """Bốn điểm 0 và một điểm 10, k=2, cụm nhỏ nhất có một điểm."""
    table, _ = choose_k([[0], [0], [0], [0], [10]], k_min=2, k_max=2)
    assert table.smallest_cluster.tolist() == [1]


@pytest.mark.parametrize("values,clusters,expected_mean", [
    ([1, 1, 1, 100], [0, 0, 0, 1], 1),
    ([1, 3, 1, 1, 100], [0, 0, 1, 1, 1], 2),
])
def test_summary_reference_mean_and_median(values, clusters, expected_mean):
    """Cụm nhỏ thấp hơn mean nhưng >= median; ví dụ mean=2 cần có thêm giá trị 3."""
    rfm = pd.DataFrame({"Recency": values, "Frequency": [1] * len(values),
                        "Monetary": values, "cluster": clusters})
    assert summarize_clusters(rfm).loc[0, "R_mean"] == expected_mean
    assert summarize_clusters(rfm).loc[0, "R_level"] == "thấp"
    assert summarize_clusters(rfm, reference="median").loc[0, "R_level"] == "cao"
def test_median_three_levels_exact_boundaries_keep_numeric_summary():
    """Trung vị 10: 0 thấp, 10 và 29 cao, 30 và 31 rất cao; tổng không đổi."""
    from src.rfm import classify_rfm_levels
    values = [0, 10, 10, 10, 29, 30, 31]
    rfm = pd.DataFrame({"Recency": values, "Frequency": values, "Monetary": values, "cluster": range(7)})
    result = summarize_clusters(rfm, reference="median")
    expected = ["thấp", "cao", "cao", "cao", "cao", "rất cao", "rất cao"]
    assert classify_rfm_levels(values, 10).tolist() == expected
    for key in ("R", "F", "M"):
        assert result[f"{key}_level"].tolist() == expected
        assert result[f"{key}_mean"].tolist() == values
    assert result.customer_count.sum() == 7


def test_median_zero_levels_and_names_are_meaningful():
    """Trung vị 0: nhóm toàn 0 là cao, nhóm dương rất cao, không chia cho 0."""
    from src.rfm import classify_rfm_levels
    from app import suggest_cluster_name
    rfm = pd.DataFrame({"Recency": [0, 0, 0, 1], "Frequency": [0, 0, 0, 2],
                        "Monetary": [0, 0, 0, 3], "cluster": [0, 0, 0, 1]})
    result = summarize_clusters(rfm, reference="median")
    assert classify_rfm_levels([-1, 0, 1], 0).tolist() == ["thấp", "cao", "rất cao"]
    for key in ("R", "F", "M"):
        assert result[f"{key}_level"].tolist() == ["cao", "rất cao"]
    assert suggest_cluster_name(result.loc[0]) == "Khách giá trị khá, đang xa dần"
    assert suggest_cluster_name(result.loc[1]) == "Khách giá trị cao lâu chưa quay lại"


def test_cluster_dispersion_six_points_hand_calculated():
    """Hai tâm 1/11, tâm chung 6: WSS=4, BSS=150, TSS=154."""
    from src.rfm import cluster_dispersion
    values = np.array([[0], [1], [2], [10], [11], [12]])
    original = values.copy()
    result = cluster_dispersion(values, [0, 0, 0, 1, 1, 1])
    assert result == pytest.approx({"WSS": 4, "BSS": 150, "TSS": 154, "BSS/TSS": 150/154})
    assert result["WSS"] + result["BSS"] == pytest.approx(result["TSS"])
    np.testing.assert_array_equal(values, original)


def test_cluster_dispersion_single_cluster_and_zero_total():
    """Một cụm có BSS=0; dữ liệu trùng nhau quy ước tỉ lệ bằng 0."""
    from src.rfm import cluster_dispersion
    assert cluster_dispersion([0, 1, 2, 10, 11, 12], [9]*6) == pytest.approx({
        "WSS": 154, "BSS": 0, "TSS": 154, "BSS/TSS": 0})
    assert cluster_dispersion([[3, 4]]*6, [0, 0, 0, 1, 1, 1]) == {
        "WSS": 0, "BSS": 0, "TSS": 0, "BSS/TSS": 0}


@pytest.mark.parametrize("values, labels", [([], []), ([0, 1], [0]), ([0, 1], [0, float("nan")])])
def test_cluster_dispersion_invalid_inputs(values, labels):
    """Không đưa dữ liệu rỗng hay nhãn lệch vào phép phân rã độ phân tán."""
    from src.rfm import cluster_dispersion
    with pytest.raises(ValueError):
        cluster_dispersion(values, labels)


def test_choose_k_dispersion_preserves_existing_kmeans_results():
    """Cột thêm không thay nhãn, inertia hoặc silhouette đã tính bằng thuật toán cũ."""
    from src.rfm import cluster_dispersion
    values = np.array([0, 1, 2, 10, 11, 12])
    table, _ = choose_k(values, k_min=2, k_max=3, seed=42)
    for row in table.itertuples(index=False):
        labels, _, inertia, _ = kmeans(values, int(row.k), seed=42)
        dispersion = cluster_dispersion(values, labels)
        assert row.inertia == inertia and row.WSS == inertia
        assert row.silhouette == pytest.approx(silhouette_score(values, labels, seed=42))
        assert row.WSS + row.BSS == pytest.approx(dispersion["TSS"])
    assert table["BSS/TSS"].between(0, 1).all()
