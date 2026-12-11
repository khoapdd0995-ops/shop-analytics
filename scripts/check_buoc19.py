"""Đối chiếu bước 19 trên dữ liệu mẫu, không cần khởi động giao diện."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import read_orders, clean_orders
from src.churn import (
    build_churn_dataset, default_model_factories, cross_validate_models,
    compare_with_baseline, ranking_stability,
)


def main():
    """Dừng khi lệch mốc bước 18 để phát hiện thay đổi thay vì sửa đáp án."""
    path = ROOT / "data" / "sample_orders.csv"
    clean, _ = clean_orders(
        read_orders(path), order_col="order_id", customer_col="customer_id",
        date_col="order_date", product_col="product_id", quantity_col="quantity",
        price_col="unit_price", total_col="line_total", drop_duplicates=True,
    )
    names = ["baseline", "DecisionTree", "RandomForest", "KNN"]
    expected_means = {
        42: [0.651, 0.671, 0.576, 0.478],
        43: [0.651, 0.699, 0.548, 0.403],
        44: [0.651, 0.773, 0.675, 0.581],
    }
    expected_wins = {"2025-05-01": [4, 3, 4], "2025-07-01": [1],
                     "2025-09-01": [4, 4, 4]}
    expected_verdicts = {
        "2025-05-01": ["Hơn baseline", "Chưa chắc hơn baseline", "Hơn baseline"],
        "2025-07-01": ["Chưa chắc hơn baseline", "Không hơn baseline", "Không hơn baseline"],
        "2025-09-01": ["Hơn baseline"] * 3,
    }
    means = {}
    for cutoff in expected_wins:
        dataset = build_churn_dataset(
            clean, cutoff, customer_col="customer_id", order_col="order_id",
            date_col="order_date", product_col="product_id", total_col="line_total", horizon_days=90,
        )
        X, y = dataset.drop(columns=["customer_id", "churn"]), dataset["churn"]
        for seed in ([42, 43, 44] if cutoff == "2025-07-01" else [42]):
            folds, summary = cross_validate_models(X, y, default_model_factories(seed), n_splits=5, seed=seed)
            compared = compare_with_baseline({
                name: folds.loc[folds.model == name].sort_values("fold").accuracy.tolist()
                for name in names
            }, baseline_name="baseline")
            print(f"\nNgày chốt {cutoff}, seed {seed}")
            display = summary[["model", "accuracy_mean", "accuracy_std"]].merge(
                compared[["model", "wins", "folds", "verdict"]], on="model", how="left",
            )
            display.loc[display.model == "baseline", "verdict"] = "Mốc so sánh"
            print(display.to_string(index=False))
            if cutoff == "2025-07-01":
                means[seed] = summary.set_index("model").accuracy_mean.to_dict()
                for name, expected in zip(names, expected_means[seed]):
                    actual = means[seed][name]
                    if abs(actual - expected) > 0.005:
                        raise SystemExit(f"DỪNG: {name}, seed {seed}, thực tế {actual:.6f}, mốc {expected:.3f}; cần kiểm tra dữ liệu và cấu hình bước 18.")
            if seed == 42:
                # Đề chỉ quy định số fold thắng của cây tại ngày 01/07.
                checked = compared.wins.tolist()[:1] if cutoff == "2025-07-01" else compared.wins.tolist()
                if checked != expected_wins[cutoff][:len(checked)] or compared.verdict.tolist() != expected_verdicts[cutoff]:
                    raise SystemExit("DỪNG: số fold thắng hoặc kết luận khác mốc bước 18.")
    table, best, consistent, spread = ranking_stability(means, baseline_name="baseline")
    print("\nĐộ ổn định tại ngày chốt 2025-07-01:")
    print(table.assign(best_model=best).to_string())
    print("\nKhoảng dao động (spread):")
    print(spread.to_string())
    print(f"Nhất quán: {consistent}")
    if not consistent or not best.eq("DecisionTree").all():
        raise SystemExit("DỪNG: mô hình đứng đầu khác mốc bước 18.")
    print("\nCác kết quả khớp mốc bước 18 trong sai số 0.005.")


if __name__ == "__main__":
    main()
