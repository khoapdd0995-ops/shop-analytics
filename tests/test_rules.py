"""Đối chiếu Apriori và luật kết hợp bằng năm giỏ hàng tính tay được."""

import numpy as np
import pandas as pd
import pytest

from src.rules import apriori, association_rules, build_baskets, format_itemset, rules_for_product


@pytest.fixture
def orders():
    """Năm giỏ ABC, AB, AC, B, ABC cho A/B=4 đơn và C=3 đơn."""
    baskets = [("A", "B", "C"), ("A", "B"), ("A", "C"), ("B",), ("A", "B", "C")]
    return pd.DataFrame([
        {"don": f"O{index}", "hang": product}
        for index, basket in enumerate(baskets, 1) for product in basket
    ])


def test_build_baskets_boolean_and_duplicate_product(orders):
    """Thêm A vào O1 lần nữa vẫn chỉ có 5 giỏ và A trong 4 giỏ."""
    duplicated = pd.concat([orders, orders.iloc[[0]]], ignore_index=True)
    before = duplicated.copy(deep=True)
    matrix, names = build_baskets(duplicated, order_col="don", product_col="hang")
    assert names == ["A", "B", "C"]
    assert matrix.shape == (5, 3)
    assert matrix.to_numpy().dtype == bool
    np.testing.assert_array_equal(matrix.to_numpy(), [
        [True, True, True], [True, True, False], [True, False, True],
        [False, True, False], [True, True, True],
    ])
    pd.testing.assert_frame_equal(duplicated, before)


@pytest.mark.parametrize("threshold,expected", [
    (0.5, {"A": 4, "B": 4, "C": 3, "AB": 3, "AC": 3}),
    (0.4, {"A": 4, "B": 4, "C": 3, "AB": 3, "AC": 3, "BC": 2, "ABC": 2}),
])
def test_apriori_hand_calculated(orders, threshold, expected):
    """Kiểm tra đủ và đúng từng tập, số đơn và support, bao gồm tập ba món."""
    baskets, _ = build_baskets(orders, order_col="don", product_col="hang")
    result = apriori(baskets, min_support=threshold)
    counts = {row.itemsets: row.count for row in result.itertuples()}
    supports = {row.itemsets: row.support for row in result.itertuples()}
    assert counts == {frozenset(items): count for items, count in expected.items()}
    assert supports == pytest.approx({frozenset(items): count / 5 for items, count in expected.items()})


def test_association_rules_hand_calculated(orders):
    """C->A có confidence=1,lift=1.25; A->B và B->C đối chiếu theo đề."""
    baskets, _ = build_baskets(orders, order_col="don", product_col="hang")
    frequent = apriori(baskets, min_support=0.4)
    rules = association_rules(frequent)
    lookup = {(row.antecedents, row.consequents): row for row in rules.itertuples()}
    c_to_a = lookup[(frozenset("C"), frozenset("A"))]
    a_to_b = lookup[(frozenset("A"), frozenset("B"))]
    b_to_c = lookup[(frozenset("B"), frozenset("C"))]
    assert (c_to_a.support, c_to_a.confidence, c_to_a.lift) == pytest.approx((0.6, 1, 1.25))
    assert (a_to_b.confidence, a_to_b.lift) == pytest.approx((0.75, 0.9375))
    assert (b_to_c.confidence, b_to_c.lift) == pytest.approx((0.5, 5 / 6))
    assert (c_to_a.rule_count, c_to_a.antecedent_count) == (3, 3)
    assert (a_to_b.rule_count, a_to_b.antecedent_count) == (3, 4)
    assert (b_to_c.rule_count, b_to_c.antecedent_count) == (2, 4)
    assert len(rules) == 12  # Ba cặp x hai hướng và một bộ ba x sáu cách chia.
    for row in rules.itertuples():
        assert row.antecedents and row.consequents
        assert row.antecedents.isdisjoint(row.consequents)
    assert list(zip(rules.lift, rules.confidence)) == sorted(
        zip(rules.lift, rules.confidence), reverse=True
    )


def test_apriori_max_len(orders):
    """max_len=2 không được tạo tập ABC dù tập đó đủ support."""
    baskets, _ = build_baskets(orders, order_col="don", product_col="hang")
    frequent = apriori(baskets, min_support=0.4, max_len=2)
    assert frequent.itemsets.map(len).max() == 2
    assert frozenset("ABC") not in frequent.itemsets.tolist()


def test_apriori_filters_rare_products_before_item_limit(orders):
    """A và B cùng cao nhất, chỉ giữ hai món; mẫu số vẫn đủ 5 đơn."""
    baskets, _ = build_baskets(orders, order_col="don", product_col="hang")
    baskets["D"] = [True, False, False, False, False]
    result = apriori(baskets, min_support=0.4, max_items=2)
    assert set(result.itemsets) == {frozenset("A"), frozenset("B"), frozenset("AB")}
    assert result.loc[result.itemsets == frozenset("AB"), "support"].iloc[0] == 0.6


def test_apriori_preserves_names_for_numpy_input(orders):
    """Mảng NumPy dùng danh sách tên để kết quả không bị mất tên sản phẩm."""
    baskets, names = build_baskets(orders, order_col="don", product_col="hang")
    expected = apriori(baskets, min_support=0.4)
    actual = apriori(baskets.to_numpy(), min_support=0.4, item_names=names)
    pd.testing.assert_frame_equal(actual, expected)


def test_high_support_returns_empty_table(orders):
    """Ngưỡng 0.9 cao hơn support mọi món, trả bảng rỗng đúng cột."""
    baskets, _ = build_baskets(orders, order_col="don", product_col="hang")
    frequent = apriori(baskets, min_support=0.9)
    assert frequent.empty and frequent.columns.tolist() == ["itemsets", "count", "support"]
    rules = association_rules(frequent)
    assert rules.empty
    assert rules.columns.tolist() == ["antecedents", "consequents", "support", "confidence", "lift",
                                      "rule_count", "antecedent_count"]


def test_no_frequent_pair_returns_empty_rules():
    """Hai món không mua cùng nhau thì chỉ có tập một món, không có luật."""
    frequent = apriori(np.array([[True, False], [False, True]]), min_support=0.5)
    rules = association_rules(frequent)
    assert rules.empty and len(rules.columns) == 7


def test_high_confidence_returns_empty_rules():
    """Hai hướng đều confidence=0.5, ngưỡng 0.9 loại hết luật."""
    frequent = apriori(np.array([[True, True], [True, False], [False, True]]), min_support=0.1)
    assert association_rules(frequent, min_confidence=0.9).empty


def test_zero_support_does_not_divide_by_zero():
    """Ngưỡng 0 cho phép tập không có đơn nào, nhưng không sinh luật vô nghĩa."""
    frequent = apriori(np.array([[True, False], [True, False]]), min_support=0)
    with np.errstate(divide="raise", invalid="raise"):
        assert association_rules(frequent, min_confidence=0).empty


@pytest.mark.parametrize("threshold", [-0.1, 1.1, np.nan, "0.5", True])
def test_invalid_thresholds(threshold):
    """Ngưỡng không hợp lệ phải có thông báo tiếng Việt rõ tên tham số."""
    with pytest.raises(ValueError, match="min_support.*khoảng 0 đến 1"):
        apriori(np.array([[True]]), min_support=threshold)
    with pytest.raises(ValueError, match="min_confidence.*khoảng 0 đến 1"):
        association_rules(pd.DataFrame(), min_confidence=threshold)


@pytest.mark.parametrize("options,message", [
    ({"max_len": 1}, "max_len"), ({"max_len": 2.5}, "max_len"),
    ({"max_items": 0}, "max_items"),
])
def test_invalid_limits(options, message):
    """Giới hạn độ dài và số sản phẩm phải là số nguyên trong phạm vi cho phép."""
    with pytest.raises(ValueError, match=message):
        apriori(np.array([[True, True]]), **options)


def test_build_baskets_empty_and_missing_column(orders):
    """Dữ liệu rỗng hoặc thiếu cột được chọn phải báo lỗi tiếng Việt."""
    with pytest.raises(ValueError, match="Dữ liệu rỗng"):
        build_baskets(orders.iloc[:0], order_col="don", product_col="hang")
    with pytest.raises(ValueError, match="Thiếu cột.*san_pham"):
        build_baskets(orders, order_col="don", product_col="san_pham")


@pytest.mark.parametrize("matrix", [np.empty((0, 3), dtype=bool), np.empty((2, 0), dtype=bool)])
def test_empty_basket_matrix(matrix):
    """Ma trận không có đơn hoặc sản phẩm không thể dùng làm mẫu số support."""
    with pytest.raises(ValueError, match="rỗng"):
        apriori(matrix)


def test_non_boolean_matrix():
    """Không âm thầm hiểu số lượng mua là giá trị boolean."""
    with pytest.raises(ValueError, match="ma trận boolean"):
        apriori([[1, 0], [1, 1]])


@pytest.mark.parametrize("items", [frozenset({"B", "A"}), ("B", "A"), ["A", "B"], ["B", "A"]])
def test_format_itemset_stable_order(items):
    """Cùng combo phải hiện A, B dù kiểu tập và thứ tự đầu vào khác nhau."""
    assert format_itemset(items) == "A, B"


def test_format_itemset_empty():
    """Tập rỗng hiển thị chuỗi rỗng thay vì ký hiệu kỹ thuật."""
    assert format_itemset(frozenset()) == ""


def test_rules_for_product_hand_calculated_order(orders):
    """Món A cho đúng năm luật, hòa lift 1.25 thì confidence 0.75 đứng trước 0.5."""
    baskets, _ = build_baskets(orders, order_col="don", product_col="hang")
    rules = association_rules(apriori(baskets, min_support=0.4), min_confidence=0.3)
    original = rules.copy(deep=True)
    actual = rules_for_product(rules, "A")
    assert list(zip(actual.antecedents, actual.consequents)) == [
        (frozenset("A"), frozenset("C")),
        (frozenset("A"), frozenset("BC")),
        (frozenset("AB"), frozenset("C")),
        (frozenset("A"), frozenset("B")),
        (frozenset("AC"), frozenset("B")),
    ]
    np.testing.assert_allclose(actual.lift, [1.25, 1.25, 10 / 9, 0.9375, 5 / 6])
    np.testing.assert_allclose(actual.confidence, [0.75, 0.5, 2 / 3, 0.75, 2 / 3])
    pd.testing.assert_frame_equal(rules_for_product(rules, "A", top_n=2), actual.iloc[:2])
    assert rules_for_product(rules, "Z").empty
    assert rules_for_product(rules, "Z").columns.tolist() == rules.columns.tolist()
    pd.testing.assert_frame_equal(rules, original)


def test_rules_for_product_rounds_only_sort_key():
    """Sai số lift cực nhỏ không được lấn thứ tự confidence, số gốc không đổi."""
    rules = pd.DataFrame({
        "antecedents": [frozenset("A"), frozenset("A")],
        "consequents": [frozenset("B"), frozenset("C")],
        "support": [0.2, 0.3], "confidence": [0.5, 0.75],
        "lift": [1.25000000001, 1.25],
        "rule_count": [2, 3], "antecedent_count": [4, 4],
    }, index=[7, 7])
    result = rules_for_product(rules, "A")
    assert result.consequents.tolist() == [frozenset("C"), frozenset("B")]
    assert result.lift.tolist() == [1.25, 1.25000000001]


def test_rules_for_product_empty_table(orders):
    """Bảng luật rỗng vẫn giữ đúng cột để giao diện hiển thị thông báo."""
    baskets, _ = build_baskets(orders, order_col="don", product_col="hang")
    empty = association_rules(apriori(baskets, min_support=1))
    result = rules_for_product(empty, "A")
    assert result.empty and result.columns.tolist() == empty.columns.tolist()


@pytest.mark.parametrize("top_n", [0, -1, 1.5])
def test_rules_for_product_invalid_limit(top_n):
    """Số luật gợi ý cần là số nguyên dương để tránh cắt bảng sai."""
    with pytest.raises(ValueError, match="top_n"):
        rules_for_product(pd.DataFrame(), "A", top_n=top_n)
