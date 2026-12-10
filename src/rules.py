"""Giỏ hàng, Apriori và luật kết hợp tự viết cho shop."""

from itertools import combinations

import numpy as np
import pandas as pd


ITEMSET_COLUMNS = ["itemsets", "count", "support"]
RULE_COLUMNS = ["antecedents", "consequents", "support", "confidence", "lift",
                "rule_count", "antecedent_count"]


def _validate_threshold(value, name):
    """Chặn ngưỡng sai để không lọc nhầm tần suất mua chung của giỏ hàng."""
    if (isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, float, np.integer, np.floating))
            or not np.isfinite(value) or not 0 <= value <= 1):
        raise ValueError(f"{name} phải là số trong khoảng 0 đến 1.")


def build_baskets(data, *, order_col, product_col):
    """Mỗi đơn là một giỏ; sản phẩm xuất hiện nhiều dòng vẫn chỉ tính mua một lần.

    Trả (DataFrame boolean đơn x sản phẩm, danh sách sản phẩm theo thứ tự cột).
    Tên sản phẩm có thể là mã sản phẩm nếu người dùng chọn cột mã.
    """
    if data.empty:
        raise ValueError("Dữ liệu rỗng; cần đơn hàng để tạo giỏ hàng.")
    missing = [column for column in (order_col, product_col) if column not in data.columns]
    if missing:
        raise ValueError("Thiếu cột tạo giỏ hàng: " + ", ".join(map(str, missing)))
    if order_col == product_col or not data.columns.is_unique:
        raise ValueError("Cột mã đơn và sản phẩm phải có tên riêng, không chọn trùng.")
    for column in (order_col, product_col):
        identifiers = data[column].astype("string").str.strip()
        if (identifiers.isna() | identifiers.eq("").fillna(False)).any():
            raise ValueError("Mã đơn và sản phẩm không được thiếu; hãy làm sạch dữ liệu trước.")
    orders, order_names = pd.factorize(data[order_col], sort=True)
    items, item_names = pd.factorize(data[product_col], sort=True)
    matrix = np.zeros((len(order_names), len(item_names)), dtype=bool)
    matrix[orders, items] = True
    baskets = pd.DataFrame(matrix, index=order_names, columns=item_names)
    baskets.index.name = order_col
    baskets.columns.name = product_col
    return baskets, item_names.tolist()


def apriori(baskets, min_support=0.05, max_len=3, max_items=300, *, item_names=None):
    """Tìm tập hay mua chung; support là số đơn chứa tập chia tổng số đơn.

    Ví dụ 3/5 giỏ có cả bánh mì và bơ thì support của cặp là 0.6.
    Lọc sản phẩm hiếm trước, giữ tối đa max_items có support cao nhất (hòa
    thì giữ thứ tự cột). Mẫu số luôn là tổng số đơn ban đầu.
    Ghép tập phổ biến, loại ứng viên có tập con không phổ biến, rồi đếm
    trên mọi đơn bằng NumPy. Chỉ duyệt từng ứng viên để tránh mảng 3 chiều lớn.
    Nhận DataFrame boolean có tên cột; mảng NumPy dùng item_names hoặc chỉ số cột.
    """
    _validate_threshold(min_support, "min_support")
    for name, value, minimum in (("max_len", max_len, 2), ("max_items", max_items, 1)):
        if (isinstance(value, (bool, np.bool_))
                or not isinstance(value, (int, np.integer)) or value < minimum):
            raise ValueError(f"{name} phải là số nguyên lớn hơn hoặc bằng {minimum}.")
    try:
        matrix = np.asarray(baskets)
    except (TypeError, ValueError) as error:
        raise ValueError("Giỏ hàng phải là ma trận boolean hai chiều.") from error
    if matrix.size == 0:
        raise ValueError("Dữ liệu giỏ hàng rỗng.")
    if matrix.ndim != 2 or matrix.dtype.kind != "b":
        raise ValueError("Giỏ hàng phải là ma trận boolean hai chiều.")
    names = (list(baskets.columns) if isinstance(baskets, pd.DataFrame)
             else list(range(matrix.shape[1]))) if item_names is None else list(item_names)
    if len(names) != matrix.shape[1]:
        raise ValueError("Số tên sản phẩm phải bằng số cột của giỏ hàng.")
    try:
        unique_names = len(set(names)) == len(names)
    except TypeError as error:
        raise ValueError("Tên sản phẩm phải là giá trị đơn có thể dùng làm nhãn.") from error
    if not unique_names:
        raise ValueError("Tên sản phẩm không được trùng nhau.")

    n_orders = len(matrix)
    counts = matrix.sum(axis=0)
    selected = np.flatnonzero(counts / n_orders >= min_support)
    selected = selected[np.argsort(-counts[selected], kind="stable")][:max_items]
    matrix = matrix[:, selected]
    names = [names[index] for index in selected]
    previous = [(index,) for index in range(len(selected))]
    rows = [
        {"itemsets": frozenset([names[index]]), "count": int(counts[column]),
         "support": float(counts[column] / n_orders)}
        for index, column in enumerate(selected)
    ]
    for length in range(2, min(max_len, len(selected)) + 1):
        previous_set = set(previous)
        current = []
        for index, left in enumerate(previous):
            for right in previous[index + 1:]:
                if left[:-1] != right[:-1]:
                    break
                candidate = left + (right[-1],)
                if not all(subset in previous_set for subset in combinations(candidate, length - 1)):
                    continue
                count = int(np.count_nonzero(matrix[:, candidate].all(axis=1)))
                support = count / n_orders
                if support >= min_support:
                    current.append(candidate)
                    rows.append({
                        "itemsets": frozenset(names[item] for item in candidate),
                        "count": count, "support": support,
                    })
        if not current:
            break
        previous = sorted(current)
    return pd.DataFrame(rows, columns=ITEMSET_COLUMNS)


def association_rules(frequent_itemsets, min_confidence=0.3):
    """Sinh mọi luật X -> Y từ tập phổ biến, không coi đó là quan hệ nhân quả.

    Support: tỉ lệ đơn có cả X và Y. Confidence: trong các đơn mua X, tỉ lệ
    mua thêm Y. Lift: confidence chia support(Y); lift > 1 nghĩa là mua Y
    phổ biến hơn khi đã mua X. Ví dụ bánh mì -> bơ dùng để gợi ý combo.
    Tập support bằng 0 không sinh luật vì confidence hoặc lift không xác định.
    """
    _validate_threshold(min_confidence, "min_confidence")
    if frequent_itemsets.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)
    if not {"itemsets", "support", "count"}.issubset(frequent_itemsets.columns):
        raise ValueError("Thiếu cột itemsets, support hoặc count trong bảng tập phổ biến.")
    supports = {}
    counts = {}
    for row in frequent_itemsets.itertuples(index=False):
        if not isinstance(row.itemsets, (set, frozenset, list, tuple)) or not row.itemsets:
            raise ValueError("Tập sản phẩm phải là tập không rỗng.")
        itemset = frozenset(row.itemsets)
        _validate_threshold(row.support, "support của tập sản phẩm")
        if itemset in supports:
            raise ValueError("Bảng tập phổ biến có tập sản phẩm bị trùng.")
        supports[itemset] = float(row.support)
        counts[itemset] = int(row.count)
    rows = []
    for itemset, support in supports.items():
        if len(itemset) < 2 or support == 0:
            continue
        ordered = sorted(itemset, key=str)
        for length in range(1, len(itemset)):
            for subset in combinations(ordered, length):
                antecedent = frozenset(subset)
                consequent = itemset - antecedent
                if antecedent not in supports or consequent not in supports:
                    raise ValueError("Bảng tập phổ biến thiếu tập con để tính confidence và lift.")
                left_support, right_support = supports[antecedent], supports[consequent]
                if left_support == 0 or right_support == 0:
                    continue
                confidence = support / left_support
                if confidence >= min_confidence:
                    rows.append({
                        "antecedents": antecedent, "consequents": consequent,
                        "support": support, "confidence": confidence,
                        "lift": confidence / right_support,
                        "rule_count": counts[itemset],
                        "antecedent_count": counts[antecedent],
                    })
    return pd.DataFrame(rows, columns=RULE_COLUMNS).sort_values(
        ["lift", "confidence"], ascending=[False, False], kind="stable"
    ).reset_index(drop=True)


def format_itemset(items):
    """Sắp tên món để cùng một combo luôn được hiển thị giống nhau."""
    if not isinstance(items, (frozenset, set, tuple, list)):
        raise ValueError("Tập sản phẩm phải là frozenset, tuple hoặc list.")
    return ", ".join(sorted(map(str, items)))


def rules_for_product(rules, product, top_n=10):
    """Gợi ý luật có món đã mua ở vế trái, ưu tiên lift rồi confidence cao.

    Chỉ làm tròn lift 6 chữ số khi so sánh; giữ nguyên số gốc trong kết quả.
    Luật nhiều món ở vế trái chỉ áp dụng khi giỏ đã có đủ các món đó.
    """
    if (isinstance(top_n, (bool, np.bool_))
            or not isinstance(top_n, (int, np.integer)) or top_n < 1):
        raise ValueError("top_n phải là số nguyên lớn hơn hoặc bằng 1.")
    if rules.empty:
        return rules.iloc[:0].copy() if len(rules.columns) else pd.DataFrame(columns=RULE_COLUMNS)
    if not set(RULE_COLUMNS).issubset(rules.columns):
        raise ValueError("Bảng luật thiếu cột vế trái, vế phải, support, confidence hoặc lift.")
    selected = rules.loc[rules["antecedents"].map(lambda items: product in items)].copy()
    if selected.empty:
        return selected.reset_index(drop=True)
    # Dùng chỉ mục tạm riêng để không ghi đè cột nào của bảng đầu vào.
    ordering = pd.DataFrame({
        "rounded_lift": selected["lift"].to_numpy().round(6),
        "confidence": selected["confidence"].to_numpy(),
    }).sort_values(["rounded_lift", "confidence"], ascending=False, kind="stable").index
    return selected.iloc[ordering[:top_n]].reset_index(drop=True)
