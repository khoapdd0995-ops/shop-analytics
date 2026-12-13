"""Lấy mẫu Online Retail theo khách, giữ trọn lịch sử kể cả hủy và một phần dòng thiếu khách."""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.prepare_online_retail import read_source, validate_source_columns


DEFAULT_INPUT = ROOT / "data" / "online_retail.csv"
DEFAULT_OUTPUT = ROOT / "data" / "online_retail_sample.csv"


def sample_customers(data, ratio=0.10, seed=42):
    """Chọn khách không hoàn lại, rồi giữ mọi dòng của họ theo thứ tự gốc.

    Số khách và số dòng thiếu khách lấy mẫu đều làm tròn gần nhất, .5 làm tròn lên.
    Một RNG từ seed chọn khách từ danh sách đã sắp xếp, sau đó chọn vị trí dòng
    thiếu khách. Mẫu ít quá có thể làm tròn về 0; không tự tăng số lượng.
    """
    if (isinstance(ratio, (bool, np.bool_)) or not isinstance(ratio, (int, float, np.integer, np.floating))
            or not np.isfinite(ratio) or not 0 < ratio <= 1):
        raise ValueError("Tỉ lệ lấy mẫu phải lớn hơn 0 và không vượt quá 1.")
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("Seed phải là số nguyên không âm.")
    if "CustomerID" not in data.columns:
        raise ValueError("Thiếu cột bắt buộc: CustomerID")
    codes = data["CustomerID"].astype("string").str.strip()
    missing = codes.isna() | codes.eq("").fillna(False)
    customers = sorted(codes.loc[~missing].unique().tolist())
    rng = np.random.default_rng(seed)
    n_customers = int(np.floor(len(customers) * ratio + 0.5))
    selected = rng.choice(customers, size=n_customers, replace=False)
    keep = codes.isin(selected).to_numpy(dtype=bool, copy=True)
    missing_positions = np.flatnonzero(missing.to_numpy(dtype=bool))
    n_missing = int(np.floor(len(missing_positions) * ratio + 0.5))
    keep[rng.choice(missing_positions, size=n_missing, replace=False)] = True
    return data.iloc[np.flatnonzero(keep)].copy()


def make_real_sample(input_path=DEFAULT_INPUT, output_path=DEFAULT_OUTPUT, ratio=0.10, seed=42):
    """Ghi mẫu nguyên dòng bằng UTF-8 và báo kích thước trước khi người dùng đưa vào Git."""
    data = read_source(input_path)
    validate_source_columns(data)
    result = sample_customers(data, ratio, seed)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8")
    codes = result["CustomerID"].astype("string").str.strip().replace("", pd.NA)
    dates = pd.to_datetime(result["InvoiceDate"], format="mixed", errors="coerce")
    size = output_path.stat().st_size
    print(f"Đã ghi: {output_path}")
    print(f"Tỉ lệ: {ratio:.2%}; seed: {seed}")
    print(f"Số dòng: {len(result):,}; số khách: {codes.nunique():,}; dòng thiếu mã khách: {codes.isna().sum():,}")
    print(f"Khoảng ngày: {dates.min() if len(result) else 'không có'} đến {dates.max() if len(result) else 'không có'}")
    print(f"Kích thước: {size:,} byte ({size / 1_000_000:.3f} MB)")
    if size > 8_000_000:
        print("Cảnh báo: file lớn hơn 8 MB; cân nhắc giảm tỉ lệ lấy mẫu.")
    return result


def main(argv=None):
    """Cho thay đường dẫn, tỉ lệ và seed nhưng giữ mặc định tái lập được."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-i", "--input", type=Path, default=DEFAULT_INPUT, help="CSV nguồn, mặc định data/online_retail.csv")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="CSV mẫu, mặc định data/online_retail_sample.csv")
    parser.add_argument("--ratio", type=float, default=0.10, help="Tỉ lệ khách và dòng thiếu khách, mặc định 0.10")
    parser.add_argument("--seed", type=int, default=42, help="Hạt giống ngẫu nhiên, mặc định 42")
    args = parser.parse_args(argv)
    try:
        make_real_sample(args.input, args.output, args.ratio, args.seed)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
