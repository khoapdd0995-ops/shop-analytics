"""Kiểm tra chuyển đổi định dạng gốc bằng file nhỏ, không cần dữ liệu thật."""

from datetime import datetime

import pandas as pd
import pytest

from scripts.prepare_online_retail import (
    COLUMNS, customer_id_text, main, normalize_online_retail, prepare_online_retail, read_source,
)


@pytest.fixture
def raw_orders():
    """Giữ cả hủy, thiếu khách và ký tự đặc biệt để đối chiếu việc không bỏ dòng."""
    return pd.DataFrame([
        ["536365", "00123", "Café", 2, "12/1/10 8:26", 1.5, "17850.0", "United Kingdom"],
        ["C536379", "85123A", "Retour", -1, "12/9/11 12:50", 2.0, None, "France"],
    ], columns=COLUMNS)


def test_latin1_csv_preserves_special_characters_codes_and_all_rows(raw_orders, tmp_path, capsys):
    """latin-1 phải giữ é, ngày tháng kiểu Mỹ, mã chữ/số 0 đầu và ô khách trống."""
    source, output = tmp_path / "source.csv", tmp_path / "nested" / "prepared.csv"
    raw_orders.to_csv(source, index=False, encoding="latin-1")
    result = prepare_online_retail(source, output)
    actual = pd.read_csv(output, encoding="utf-8", dtype=str, keep_default_na=False)
    assert actual.columns.tolist() == COLUMNS and len(actual) == 2
    assert actual.InvoiceDate.tolist() == ["2010-12-01 08:26:00", "2011-12-09 12:50:00"]
    assert actual.CustomerID.tolist() == ["17850", ""]
    assert actual.InvoiceNo.tolist() == ["536365", "C536379"]
    assert actual.StockCode.tolist() == ["00123", "85123A"]
    assert actual.Description.tolist() == ["Café", "Retour"]
    assert result.Quantity.tolist() == ["2", "-1"]
    report = capsys.readouterr().out
    assert "Số dòng: 2" in report and "thiếu CustomerID: 1" in report
    assert "số khách khác nhau: 1" in report and "Cảnh báo" in report


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_utf8_is_tried_first_and_dates_already_iso_are_kept(raw_orders, tmp_path, encoding):
    """Không đọc nhầm UTF-8 thành latin-1 và không đảo tháng/ngày đã là ISO."""
    raw_orders["InvoiceDate"] = ["2010-12-01 08:26:00", "2011-12-09 12:50:00"]
    raw_orders.loc[0, "Description"] = "Café – quà"
    source = tmp_path / "source.csv"
    raw_orders.to_csv(source, encoding=encoding, index=False)
    result = prepare_online_retail(source, tmp_path / "result.csv")
    assert result.Description.iloc[0] == "Café – quà"
    assert result.InvoiceDate.tolist() == raw_orders.InvoiceDate.tolist()


def test_xlsx_datetime_and_float_customer(raw_orders, tmp_path):
    """XLSX dùng openpyxl; datetime không bị hiểu theo định dạng ngày của CSV."""
    raw_orders["InvoiceDate"] = [datetime(2010, 12, 1, 8, 26), datetime(2011, 12, 9, 12, 50)]
    raw_orders["CustomerID"] = [17850.0, None]
    source = tmp_path / "source.xlsx"
    raw_orders.to_excel(source, engine="openpyxl", index=False)
    result = prepare_online_retail(source, tmp_path / "result.csv")
    assert result.CustomerID.tolist() == ["17850", ""]
    assert result.InvoiceDate.tolist() == ["2010-12-01 08:26:00", "2011-12-09 12:50:00"]
    assert result.StockCode.tolist() == ["00123", "85123A"]


def test_missing_columns_named_and_output_not_written(raw_orders, tmp_path):
    """Nêu rõ từng cột thiếu, không tạo file đầu ra dở dang."""
    source, output = tmp_path / "missing.csv", tmp_path / "result.csv"
    raw_orders.drop(columns=["CustomerID", "Country"]).to_csv(source, index=False)
    with pytest.raises(ValueError, match="CustomerID, Country"):
        prepare_online_retail(source, output)
    assert not output.exists()


def test_invalid_dates_counted_without_overwriting_output(raw_orders, tmp_path):
    """Ngày lỗi phải dừng và báo số dòng, không bỏ dòng hoặc ghi đè file cũ."""
    raw_orders["InvoiceDate"] = ["không phải ngày", "13/1/10 8:26"]
    source, output = tmp_path / "bad.csv", tmp_path / "result.csv"
    raw_orders.to_csv(source, index=False)
    output.write_text("giữ nguyên", encoding="utf-8")
    with pytest.raises(ValueError, match="2 dòng InvoiceDate"):
        prepare_online_retail(source, output)
    assert output.read_text(encoding="utf-8") == "giữ nguyên"


def test_normalization_orders_columns_without_mutating_source(raw_orders):
    """Đầu ra có đúng thứ tự tám cột, không chỉnh bảng gốc hay bỏ dòng hủy."""
    original = raw_orders.copy(deep=True)
    result = normalize_online_retail(raw_orders.assign(extra="x")[list(reversed(COLUMNS)) + ["extra"]])
    assert result.columns.tolist() == COLUMNS
    assert result.InvoiceNo.tolist() == original.InvoiceNo.tolist()
    pd.testing.assert_frame_equal(raw_orders, original)


@pytest.mark.parametrize("value,expected", [(17850.0, "17850"), ("17850.0", "17850"),
    (None, ""), (float("nan"), ""), ("", ""), ("C001", "C001"), ("00123", "00123")])
def test_customer_id_format(value, expected):
    """Chuẩn hóa mã số thực mà không mất mã chữ hay số 0 đầu của mã chuỗi."""
    assert customer_id_text(value) == expected


def test_prepare_cli_and_unsupported_extension(raw_orders, tmp_path):
    """Argparse nhận đường dẫn, tạo đúng đầu ra; định dạng lạ báo rõ lỗi."""
    source, output = tmp_path / "source.csv", tmp_path / "out.csv"
    raw_orders.to_csv(source, index=False)
    main([str(source), "--output", str(output)])
    assert output.exists()
    with pytest.raises(ValueError, match="CSV hoặc Excel"):
        read_source(tmp_path / "source.txt")
    with pytest.raises(SystemExit) as error:
        main([str(tmp_path / "missing.csv")])
    assert error.value.code == 2
