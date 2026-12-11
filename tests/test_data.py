"""Đối chiếu dữ liệu nhỏ bằng tay, không dùng thư viện học máy."""

from io import BytesIO

import pandas as pd
import pytest

from src.data import clean_orders, data_quality_report, read_orders, validate_columns


@pytest.fixture
def columns():
    """Dùng tên cột khác dữ liệu mẫu để kiểm tra không phụ thuộc tên cố định."""
    return dict(order_col="don", customer_col="khach", date_col="ngay",
                product_col="hang", quantity_col="sl", price_col="gia")


@pytest.fixture
def small_data():
    """Hai dòng hợp lệ có thành tiền 20 và 15 để đối chiếu bằng tay."""
    return pd.DataFrame({
        "don": ["001", "002"], "khach": ["01", "02"],
        "ngay": ["2025-01-01", "2025-02-02"], "hang": ["A", "B"],
        "sl": ["2", "3"], "gia": ["10", "5"],
    }, dtype=object)


@pytest.mark.parametrize("kind", ["csv", "xlsx"])
@pytest.mark.parametrize("uploaded", [False, True])
def test_read_path_or_upload(kind, uploaded, small_data, tmp_path):
    """Đọc cả đường dẫn và file tải lên, giữ mã có số 0 đầu và con trỏ."""
    path = tmp_path / f"orders.{kind}"
    if kind == "csv":
        small_data.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        small_data.to_excel(path, index=False, engine="openpyxl")
    source = path
    if uploaded:
        source = BytesIO(path.read_bytes())
        source.name = path.name
        source.seek(5)
    actual = read_orders(source)
    pd.testing.assert_frame_equal(actual, small_data)
    if uploaded:
        assert source.tell() == 5
        assert not source.closed


def test_read_unnamed_file():
    """File không có tên vẫn đọc được khi người gọi chỉ rõ định dạng."""
    actual = read_orders(BytesIO(b"ma\n001\n"), file_type="csv")
    assert actual["ma"].tolist() == ["001"]


@pytest.mark.parametrize("name", ["orders.xls", "orders.txt"])
def test_unsupported_format(name):
    """Báo rõ định dạng không hỗ trợ thay vì tự đoán sai."""
    with pytest.raises(ValueError, match="Chỉ hỗ trợ CSV"):
        read_orders(name)


def test_invalid_file():
    """File Excel hỏng phải có thông báo lỗi tiếng Việt."""
    with pytest.raises(ValueError, match="Không đọc được file"):
        read_orders(BytesIO(b"not an excel file"), file_type="xlsx")


def test_missing_columns(small_data, columns):
    """Thông báo phải chỉ ra tất cả cột được chọn nhưng không tồn tại."""
    broken = small_data.drop(columns=["khach", "gia"])
    with pytest.raises(ValueError, match="Thiếu cột") as error:
        validate_columns(broken, **columns)
    assert "mã khách: 'khach'" in str(error.value)
    assert "đơn giá: 'gia'" in str(error.value)
    with pytest.raises(ValueError, match="Thiếu cột"):
        clean_orders(broken, **columns)


def test_clean_errors_and_counts(small_data, columns):
    """12 dòng bỏ 10, còn 2 dòng tổng 35; dòng nhiều lỗi chỉ đếm một lần."""
    changes = [
        {"khach": None}, {"khach": "   "}, {"ngay": "2025-02-30"},
        {"sl": "abc"}, {"gia": "bad"}, {"sl": "-1"},
        {"sl": "0"}, {"gia": "0"}, {"don": "C009"},
        {"khach": None, "ngay": "bad", "sl": "-1", "don": "C010"},
    ]
    bad_rows = [dict(small_data.iloc[0], **change) for change in changes]
    data = pd.concat([small_data, pd.DataFrame(bad_rows)], ignore_index=True)
    before = data.copy(deep=True)
    clean, stats = clean_orders(data, total_col="tien", **columns)
    assert len(data) == 12 and len(clean) == 2
    assert clean["don"].tolist() == ["001", "002"]
    assert clean["tien"].tolist() == [20, 15]
    assert clean["tien"].sum() == 35
    assert pd.api.types.is_datetime64_any_dtype(clean["ngay"])
    assert stats.set_index("ly_do")["so_dong_bo"].to_dict() == {
        "Thiếu mã khách": 3, "Ngày không hợp lệ": 1,
        "Số không hợp lệ": 2, "Số lượng không dương": 2,
        "Đơn giá không dương": 1, "Đơn hủy": 1, "Dòng trùng hoàn toàn": 0,
    }
    assert stats["so_dong_bo"].sum() + len(clean) == len(data)
    pd.testing.assert_frame_equal(data, before)


@pytest.mark.parametrize("field,value", [
    ("sl", None), ("gia", None), ("sl", float("inf")),
    ("gia", float("-inf")), ("gia", -1), ("ngay", None),
])
def test_other_invalid_values(small_data, columns, field, value):
    """Giá âm, ngày thiếu và số thiếu/vô hạn không được giữ lại."""
    data = small_data.copy()
    data.loc[0, field] = value
    clean, stats = clean_orders(data, **columns)
    assert clean["don"].tolist() == ["002"]
    assert stats["so_dong_bo"].sum() == 1


@pytest.mark.parametrize("prefix,expected", [("HUY", 1), ("C", 2), (None, 2), ("", 2)])
def test_custom_cancel_prefix(small_data, columns, prefix, expected):
    """Cho phép thay tiền tố hoặc tắt lọc mà không thay tên cột."""
    data = small_data.copy()
    data.loc[0, "don"] = " HUY001 "
    clean, _ = clean_orders(data, cancel_prefix=prefix, **columns)
    assert len(clean) == expected


def test_empty_data(small_data, columns):
    """Dữ liệu rỗng vẫn có bảng thống kê và cột thành tiền."""
    clean, stats = clean_orders(small_data.iloc[:0], **columns)
    assert clean.empty and "line_total" in clean.columns
    assert stats["so_dong_bo"].sum() == 0


def test_all_removed(small_data, columns):
    """Không có dòng hợp lệ vẫn trả bảng rỗng thay vì phát sinh lỗi."""
    data = small_data.assign(khach=None)
    clean, stats = clean_orders(data, **columns)
    assert clean.empty and stats["so_dong_bo"].sum() == 2


def test_output_column_collision(small_data, columns):
    """Không ghi đè dữ liệu gốc khi tên cột thành tiền đã có."""
    with pytest.raises(ValueError, match="đã tồn tại"):
        clean_orders(small_data, total_col="gia", **columns)


def test_duplicate_mapping(small_data, columns):
    """Chặn một cột đóng hai vai trò để tránh ép kiểu sai."""
    columns["price_col"] = "sl"
    with pytest.raises(ValueError, match="không chọn trùng cột"):
        validate_columns(small_data, **columns)


def test_explicit_date_format(small_data, columns):
    """Ngày dễ nhầm được hiểu đúng khi người gọi chỉ rõ định dạng."""
    data = small_data.assign(ngay=["01/02/2025", "03/04/2025"])
    clean, _ = clean_orders(data, date_format="%d/%m/%Y", **columns)
    assert clean["ngay"].dt.strftime("%Y-%m-%d").tolist() == ["2025-02-01", "2025-04-03"]


def test_float_customer_identifier_from_missing_cells(small_data, columns):
    """Cột khách dạng float vì có ô trống phải giữ mã nguyên, bỏ khách thiếu."""
    data = pd.concat([small_data, small_data.iloc[[0]]], ignore_index=True)
    data["khach"] = [17850.0, 17851.0, float("nan")]
    clean, stats = clean_orders(data, **columns)
    assert clean["khach"].tolist() == ["17850", "17851"]
    assert stats.set_index("ly_do").loc["Thiếu mã khách", "so_dong_bo"] == 1


def test_identifiers_keep_letters_and_normalize_numeric_values(small_data, columns):
    """Giữ C001/C536379/85123A nguyên chuỗi, mã số thực nguyên bỏ đuôi .0."""
    data = small_data.copy()
    data["khach"] = ["C001", 17850.0]
    data["don"] = ["C536379", 536365.0]
    data["hang"] = ["85123A", 12345.0]
    before = data.copy(deep=True)
    clean, _ = clean_orders(data, cancel_prefix=None, **columns)
    assert clean["khach"].tolist() == ["C001", "17850"]
    assert clean["don"].tolist() == ["C536379", "536365"]
    assert clean["hang"].tolist() == ["85123A", "12345"]
    pd.testing.assert_frame_equal(data, before)


def test_data_quality_report():
    """Bốn dòng có y thiếu 1/4 và một dòng lặp, không tính lần đầu."""
    data = pd.DataFrame({"x": ["A", "A", "B", "C"], "y": [1, 1, None, 3]})
    table, duplicates = data_quality_report(data)
    assert duplicates == 1
    assert table["column"].tolist() == ["x", "y"]
    assert table["missing"].tolist() == [0, 1]
    assert table["missing_ratio"].tolist() == [0, 0.25]
    empty, duplicates = data_quality_report(data.iloc[:0])
    assert duplicates == 0 and empty["missing_ratio"].tolist() == [0, 0]


@pytest.mark.parametrize("drop,expected", [(True, 4), (False, 5)])
def test_drop_duplicates(small_data, columns, drop, expected):
    """Năm dòng, một dòng lặp đầu tiên; giữ thứ tự và tổng lý do bỏ."""
    data = pd.concat([small_data, small_data.assign(don=["003", "004"]),
                      small_data.iloc[[0]]], ignore_index=True)
    before = data.copy(deep=True)
    clean, stats = clean_orders(data, drop_duplicates=drop, **columns)
    assert len(clean) == expected
    assert stats.iloc[-1].to_dict() == {"ly_do": "Dòng trùng hoàn toàn", "so_dong_bo": 5-expected}
    assert stats["so_dong_bo"].sum() + len(clean) == 5
    assert clean.iloc[0]["don"] == "001"
    pd.testing.assert_frame_equal(data, before)


def test_duplicates_use_all_original_columns(small_data, columns):
    """Khác cột phụ hoặc kiểu số gốc thì không được xem là dòng trùng hoàn toàn."""
    data = pd.concat([small_data.iloc[[0]]] * 5, ignore_index=True)
    data["ghi_chu"] = ["A", "A", "B", "A", "A"]
    data.loc[3, "sl"] = "2.0"
    data.loc[4, "ngay"] = "bad"
    data.index = [7] * 5
    clean, stats = clean_orders(data, drop_duplicates=True, **columns)
    assert len(clean) == 3
    assert stats.set_index("ly_do")["so_dong_bo"]["Dòng trùng hoàn toàn"] == 1
    assert stats["so_dong_bo"].sum() == 2
