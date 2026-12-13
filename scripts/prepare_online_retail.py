"""Chuyển Online Retail CSV/XLSX về CSV UTF-8, không làm sạch hay bỏ dòng."""

import argparse
from pathlib import Path
import re
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "online_retail.csv"
COLUMNS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate",
           "UnitPrice", "CustomerID", "Country"]


def read_source(path):
    """Ưu tiên UTF-8, chỉ lùi về latin-1 khi giải mã lỗi để giữ đúng ký tự gốc."""
    path = Path(path)
    try:
        if path.suffix.lower() == ".csv":
            try:
                return pd.read_csv(path, dtype=object, encoding="utf-8-sig")
            except UnicodeDecodeError:
                return pd.read_csv(path, dtype=object, encoding="latin-1")
        if path.suffix.lower() == ".xlsx":
            return pd.read_excel(path, dtype=object, engine="openpyxl")
    except (OSError, ValueError) as error:
        raise ValueError(f"Không đọc được dữ liệu đầu vào: {error}") from error
    raise ValueError("File đầu vào phải là CSV hoặc Excel .xlsx.")


def validate_source_columns(data):
    """Báo rõ cột thiếu trước khi chuyển đổi, không tạo file kết quả thiếu dữ liệu."""
    missing = [column for column in COLUMNS if column not in data.columns]
    if missing:
        raise ValueError("Thiếu cột bắt buộc: " + ", ".join(missing))


def customer_id_text(value):
    """Bỏ phần .0 của mã khách số thực; ô trống giữ trống, mã chuỗi giữ nguyên."""
    if pd.isna(value):
        return ""
    text = str(value).strip()
    return re.sub(r"\.0+$", "", text) if re.fullmatch(r"[+-]?\d+\.0+", text) else text


def normalize_online_retail(data):
    """Chuẩn hóa định dạng và thứ tự tám cột, không loại hủy, thiếu khách hay trùng."""
    validate_source_columns(data)
    result = data.loc[:, COLUMNS].copy()
    raw_dates = result["InvoiceDate"]
    kaggle = raw_dates.astype("string").str.fullmatch(r"\d{1,2}/\d{1,2}/\d{2} \d{1,2}:\d{2}", na=False)
    dates = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns]")
    dates.loc[kaggle] = pd.to_datetime(raw_dates.loc[kaggle], format="%m/%d/%y %H:%M", errors="coerce")
    dates.loc[~kaggle] = pd.to_datetime(raw_dates.loc[~kaggle], format="ISO8601", errors="coerce")
    invalid = int(dates.isna().sum())
    if invalid:
        raise ValueError(f"Có {invalid:,} dòng InvoiceDate không parse được; không ghi file đầu ra và không bỏ dòng âm thầm.")
    result["InvoiceDate"] = dates.dt.strftime("%Y-%m-%d %H:%M:%S")
    result["CustomerID"] = result["CustomerID"].map(customer_id_text)
    for column in ("InvoiceNo", "StockCode"):
        result[column] = result[column].map(lambda value: "" if pd.isna(value) else str(value))
    return result


def print_report(data, output_path):
    """In các mốc đối chiếu bộ đầy đủ; bản khác chỉ cảnh báo, không bị từ chối."""
    first = data["InvoiceDate"].min() if len(data) else None
    last = data["InvoiceDate"].max() if len(data) else None
    missing = int(data["CustomerID"].eq("").sum())
    customers = data.loc[data["CustomerID"].ne(""), "CustomerID"].nunique()
    print(f"Đã ghi: {output_path}")
    print(f"Số dòng: {len(data):,}; số khách khác nhau: {customers:,}")
    print(f"Khoảng ngày: {first or 'không có'} đến {last or 'không có'}")
    print(f"Số dòng thiếu CustomerID: {missing:,}")
    if (len(data), first, last, missing) != (541909, "2010-12-01 08:26:00", "2011-12-09 12:50:00", 135080):
        print("Cảnh báo: khác bộ Online Retail đầy đủ kỳ vọng (541,909 dòng; 135,080 dòng thiếu CustomerID; "
              "2010-12-01 08:26:00 đến 2011-12-09 12:50:00). Có thể đây là bản khác hoặc bản rút gọn; vẫn giữ dữ liệu.")


def prepare_online_retail(input_path, output_path=DEFAULT_OUTPUT):
    """Đọc nguồn đã tải, kiểm tra rồi ghi CSV UTF-8; chỉ tạo đầu ra khi ngày hợp lệ."""
    result = normalize_online_retail(read_source(input_path))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False, encoding="utf-8")
    print_report(result, output_path)
    return result


def main(argv=None):
    """Nhận đường dẫn bằng argparse, báo lỗi dễ hiểu khi nguồn không hợp lệ."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="File Online Retail .csv hoặc .xlsx đã tải và giải nén")
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT, help="CSV đầu ra, mặc định data/online_retail.csv")
    args = parser.parse_args(argv)
    try:
        prepare_online_retail(args.input, args.output)
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
