"""Kiểm tra định dạng giao diện không thay đổi dữ liệu hay thuật toán."""

from datetime import date
from itertools import product

import pandas as pd
import pytest

import app
from src.rfm import summarize_clusters


def test_display_copy_keeps_original_attrs_and_values():
    """Bản hiển thị không được sửa tiền hay thông tin đối trừ của bảng gốc."""
    original = pd.DataFrame({"Monetary": [1234.567]})
    original.attrs = {"snapshot_date": pd.Timestamp("2025-01-01"), "net_cancellations": {"matched": 3}}
    result = app.display_copy(original)
    assert result.attrs == {}
    assert original.attrs["snapshot_date"] == pd.Timestamp("2025-01-01")
    assert original.attrs["net_cancellations"] == {"matched": 3}
    result.loc[0, "Monetary"] = 0
    assert original.loc[0, "Monetary"] == 1234.567


def test_display_dates_midnight_time_missing_and_invalid():
    """Ẩn giờ không có ý nghĩa nhưng giữ giờ phút thực và dữ liệu sai để đối chiếu."""
    original = pd.DataFrame({
        "ngay": ["2025-01-01 00:00:00", "2025-01-02 14:30:59", "sai", None],
        "datetime": pd.to_datetime(["2025-01-01", "2025-01-02 09:15:00", None, None], format="mixed"),
        "ngay_khac": [date(2025, 1, 1), None, None, None],
        "ma": ["00123", "00001", "A", "B"],
    })
    result = app.display_copy(original, date_columns=("ngay",))
    assert result.ngay.tolist() == ["2025-01-01", "2025-01-02 14:30", "sai", "—"]
    assert result["datetime"].tolist() == ["2025-01-01", "2025-01-02 09:15", "—", "—"]
    assert result.ngay_khac.iloc[0] == "2025-01-01"
    assert result.ma.tolist() == original.ma.tolist()
    assert original.ngay.iloc[0].endswith("00:00:00")


@pytest.mark.parametrize("value, expected", [(12345, "12,345"), (1000.0, "1,000"),
    ("1000", "1,000"), (1.5, "1.5"), (None, "—"), ("sai", "sai"), (float("inf"), "inf")])
def test_format_integer(value, expected):
    """Số đếm có dấu hàng nghìn, giá trị thiếu hoặc lỗi vẫn đọc được."""
    assert app.format_integer(value) == expected


@pytest.mark.parametrize("value, expected", [(1234.567, "1,234.57"), (1000, "1,000.00"),
    ("12.5", "12.50"), (None, "—"), ("sai", "sai")])
def test_format_money(value, expected):
    """Tiền hiển thị hai chữ số thập phân mà không đổi số dùng tính toán."""
    assert app.format_money(value) == expected


def test_prepare_display_plain_frame_and_empty():
    """Định dạng số đếm và tiền, giữ nguyên mã định danh và hỗ trợ bảng rỗng."""
    frame = pd.DataFrame({"Monetary": [1234.567], "Số khách": [2000.0], "id": [12345]})
    frame.attrs["ngay_chot"] = pd.Timestamp("2025-01-01")
    styled = app.prepare_display(frame, identifier_columns=("id",))
    html = styled.to_html()
    assert "1,234.57" in html and "2,000" in html and "12345" in html
    assert styled.data.attrs == {} and frame.attrs
    assert styled.data.Monetary.iloc[0] == 1234.567
    assert app.prepare_display(pd.DataFrame()).data.empty


def test_prepare_display_styler_preserves_specific_precision_and_original():
    """Giữ định dạng riêng của từng bảng khi bổ sung định dạng tiền thống nhất."""
    frame = pd.DataFrame({"R trung bình": [12.345], "Monetary": [1234.567], "confidence": [0.12345]})
    frame.attrs["ngay_chot"] = pd.Timestamp("2025-01-01")
    original = frame.style.format({"R trung bình": "{:.1f}", "Monetary": "{:.0f}", "confidence": "{:.3f}"})
    styled = app.prepare_display(original)
    html = styled.to_html()
    assert "12.3" in html and "1,234.57" in html and "0.123" in html
    assert styled.data.attrs == {} and original.data.attrs
    assert "1,234.57" not in original.to_html()
    assert frame.Monetary.iloc[0] == 1234.567


def test_display_table_passes_only_clean_copy_to_streamlit(monkeypatch):
    """Ánh xạ do người dùng chọn được áp dụng trên bản sao trước khi vẽ bảng."""
    monkeypatch.setattr(app.st, "session_state", {
        "column_mapping": {"date_col": "d", "price_col": "p", "quantity_col": "q", "customer_col": "id"},
        "cleaning_options": {"total_col": "total"},
    })
    captured = {}
    def capture(data, **kwargs):
        """Thay lớp vẽ để kiểm tra dữ liệu gửi tới Streamlit, không mở server."""
        captured.update(data=data, kwargs=kwargs)
        return "ok"
    monkeypatch.setattr(app.st, "dataframe", capture)
    original = pd.DataFrame({"d": ["2025-01-01 00:00:00"], "p": [1234], "q": [2000], "id": [12345], "total": [2468000]})
    original.attrs["net_cancellations"] = {"matched": 1}
    assert app.display_table(original, hide_index=True) == "ok"
    assert captured["kwargs"] == {"width": "stretch", "hide_index": True}
    assert captured["data"].data.attrs == {}
    html = captured["data"].to_html()
    assert "1,234.00" in html and "2,000" in html and "2,468,000.00" in html
    assert original.attrs == {"net_cancellations": {"matched": 1}}


def test_default_service_exclusions_keep_real_products_available():
    """Hai sản phẩm thật không bị gợi ý loại và mã có chữ số vẫn được giữ."""
    values = ["POST", "DCGSSGIRL", "DCGSSBOY", "M", "85123A", "C2"]
    assert app.default_service_exclusions(values) == ["M", "POST"]
    assert app.default_service_exclusions([]) == []
    assert values[1:3] == ["DCGSSGIRL", "DCGSSBOY"]


@pytest.mark.parametrize("levels", list(product(("cao", "thấp", "rất cao"), repeat=3)))
def test_suggest_cluster_name_depends_on_characteristics_not_cluster_id(levels):
    """Mọi tổ hợp đặc điểm đều có tên độc lập với số thứ tự cụm."""
    row = dict(zip(("R_level", "F_level", "M_level"), levels))
    assert app.suggest_cluster_name(dict(row, cluster=0)) == app.suggest_cluster_name(dict(row, cluster=7))
    assert app.suggest_cluster_name(row)


def test_names_follow_median_levels_when_cluster_ids_are_swapped():
    """Đổi mã cụm không đổi tên nhóm có cùng đặc điểm so với trung vị."""
    frame = pd.DataFrame({"Recency": [1, 2, 100, 200, 300, 400], "Frequency": [4, 5, 1, 1, 1, 1],
                          "Monetary": [400, 500, 10, 20, 30, 40], "cluster": [0, 0, 1, 1, 1, 1]})
    summary = summarize_clusters(frame, reference="median")
    swapped = summarize_clusters(frame.assign(cluster=1-frame.cluster), reference="median")
    assert app.suggest_cluster_name(summary.loc[0]) == "Khách vàng"
    assert app.suggest_cluster_name(swapped.loc[1]) == "Khách vàng"
    assert app.suggest_cluster_name(summary.loc[1]) != "Khách vàng"


def test_suggest_cluster_name_rejects_invalid_levels():
    """Không đặt tên kinh doanh khi thiếu các mức R/F/M hợp lệ."""
    with pytest.raises(ValueError, match="Mức R, F, M"):
        app.suggest_cluster_name({"R_level": "không biết"})


def test_fold_accuracy_figure_distinguishes_identical_lines_without_changing_values():
    """Nét và ký hiệu phân biệt các đường trùng nhau nhưng giữ accuracy gốc."""
    folds = pd.DataFrame([dict(model=name, fold=fold, accuracy=0.75)
                          for name in app.CHURN_MODEL_LABELS for fold in (2, 1)])
    original = folds.copy(deep=True)
    chart = app.fold_accuracy_figure(folds)
    assert len({trace.line.dash for trace in chart.data}) == 4
    assert len({trace.marker.symbol for trace in chart.data}) == 4
    for trace in chart.data:
        assert list(trace.x) == [1, 2] and list(trace.y) == [0.75, 0.75]
    pd.testing.assert_frame_equal(folds, original)


def test_sample_interface_defaults_and_segmentation_keep_original_attrs(caplog):
    """Chạy luồng mẫu để kiểm tra mặc định, tên nhóm và attrs mà không mở server."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(app.Path(app.__file__)), default_timeout=60).run()
    at.checkbox[0].check().run()
    next(button for button in at.button if button.label == "Làm sạch dữ liệu").click().run()
    assert not at.exception and not at.error
    assert at.selectbox(key="rfm_normalization_choice").value == "minmax"
    assert next(item for item in at.selectbox if item.label == "Biến đổi trước khi chuẩn hóa").value == "log1p"
    assert next(item for item in at.number_input if item.label == "Số cụm k").value == 4
    assert any({"WSS", "BSS", "BSS/TSS"}.issubset(item.value.columns) for item in at.dataframe)
    original_attrs = dict(at.session_state["cleaning_stats"].attrs)
    assert "net_cancellations" in original_attrs
    next(button for button in at.button if button.label == "Phân cụm").click().run()
    assert not at.exception and not at.error
    result = at.session_state["segmentation_result"]
    suggested_names = app.unique_cluster_names(result["summary"])
    for cluster in result["summary"].index:
        assert at.text_input(key=f"cluster_name_{cluster}").value == suggested_names[cluster]
    assert len(set(result["names"].values())) == len(result["names"])
    clusters = list(result["summary"].index)
    at.text_input(key=f"cluster_name_{clusters[0]}").set_value("Tên tự chọn").run()
    at.text_input(key=f"cluster_name_{clusters[1]}").set_value("Tên tự chọn").run()
    manual_names = at.session_state["segmentation_result"]["names"]
    assert len(set(manual_names.values())) == len(manual_names)
    assert all(manual_names[cluster].startswith("Tên tự chọn") for cluster in clusters[:2])
    assert not at.exception and not at.error
    assert at.session_state["cleaning_stats"].attrs == original_attrs
    assert "Could not serialize pd.DataFrame.attrs" not in caplog.text
    assert "replace `use_container_width`" not in caplog.text


@pytest.mark.parametrize("r, f, m, expected", [
    ("thấp", "rất cao", "thấp", "Khách vàng"),
    ("thấp", "thấp", "rất cao", "Khách vàng"),
    ("thấp", "cao", "cao", "Khách thường xuyên, mức chi vừa"),
    ("thấp", "thấp", "thấp", "Khách mới hoặc chi ít"),
    ("rất cao", "cao", "cao", "Khách giá trị cao lâu chưa quay lại"),
    ("rất cao", "rất cao", "rất cao", "Khách giá trị cao lâu chưa quay lại"),
    ("cao", "cao", "rất cao", "Khách giá trị khá, đang xa dần"),
    ("cao", "thấp", "thấp", "Khách ít mua lâu chưa quay lại"),
    ("rất cao", "thấp", "thấp", "Khách ít mua lâu chưa quay lại"),
    ("thấp", "cao", "thấp", "Khách nhóm trung gian"),
    ("cao", "thấp", "rất cao", "Khách nhóm trung gian"),
])
def test_cluster_name_priority_rules(r, f, m, expected):
    """Đối chiếu từng nhánh ưu tiên và trường hợp trung gian bằng tay."""
    assert app.suggest_cluster_name({"R_level": r, "F_level": f, "M_level": m}) == expected


def test_unique_cluster_names_follow_money_not_cluster_numbers():
    """Cụm chi nhiều hơn nhận hậu tố tương ứng dù đổi thứ tự hoặc mã cụm."""
    summary = pd.DataFrame({"R_level": ["thấp"]*2, "F_level": ["rất cao"]*2,
        "M_level": ["cao"]*2, "M_mean": [1000, 7000], "R_mean": [10, 20], "F_mean": [10, 20]}, index=[7, 2])
    names = app.unique_cluster_names(summary)
    assert names == {7: "Khách vàng (chi ít hơn)", 2: "Khách vàng (chi nhiều hơn)"}
    assert app.unique_cluster_names(summary.iloc[::-1]) == names
    assert app.unique_cluster_names(summary, {7: "Shop", 2: "Shop"}) == {
        7: "Shop (chi ít hơn)", 2: "Shop (chi nhiều hơn)"}


def test_unique_cluster_names_resolve_equal_money_and_suffix_collisions():
    """Tên sửa tay trùng hoặc đã có hậu tố vẫn phải duy nhất, không sửa số liệu."""
    summary = pd.DataFrame({"R_level": ["thấp"]*3, "F_level": ["cao"]*3,
        "M_level": ["cao"]*3, "M_mean": [1000]*3, "R_mean": [1, 2, 3], "F_mean": [2]*3})
    original = summary.copy(deep=True)
    names = app.unique_cluster_names(summary)
    assert len(set(names.values())) == 3
    assert list(names.values()) == ["Khách thường xuyên, mức chi vừa (1)",
        "Khách thường xuyên, mức chi vừa (2)", "Khách thường xuyên, mức chi vừa (3)"]
    manual = app.unique_cluster_names(summary, {0: "Shop", 1: "Shop", 2: "Shop (1)"})
    assert len(set(manual.values())) == 3 and manual[2] == "Shop (1)"
    pd.testing.assert_frame_equal(summary, original)


def test_churn_criterion_form_defaults_gini_and_keeps_separate_cache():
    """Đổi entropy trong form phải tạo kết quả riêng, không ghi đè cache Gini."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(app.Path(app.__file__)), default_timeout=60).run()
    at.checkbox[0].check().run()
    next(button for button in at.button if button.label == "Làm sạch dữ liệu").click().run()
    at.checkbox(key="churn_enabled").check().run()
    assert at.selectbox(key="churn_criterion").value == "gini"
    next(button for button in at.button if button.label == "Chạy kiểm tra chéo").click().run()
    assert not at.exception and not at.error
    cache = at.session_state["churn_results"]
    original_key = next(iter(cache))
    original_gini = cache[original_key][1].copy(deep=True)
    assert original_key[-1] == "gini"
    at.selectbox(key="churn_criterion").select("entropy")
    next(button for button in at.button if button.label == "Chạy kiểm tra chéo").click().run()
    assert not at.exception and not at.error
    cache = at.session_state["churn_results"]
    assert {key[-1] for key in cache} == {"gini", "entropy"}
    pd.testing.assert_frame_equal(cache[original_key][1], original_gini)


def test_sidebar_real_sample_selection_preserves_small_default():
    """Vẫn mặc định tải file/mẫu nhỏ; đổi mẫu thật không dùng nhầm dữ liệu cũ."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(app.Path(app.__file__)), default_timeout=60).run()
    assert not at.checkbox[0].value
    at.checkbox[0].check().run()
    assert at.selectbox(key="sample_file").value == "sample_orders.csv"
    real_path = app.Path(app.__file__).parent / "data" / "online_retail_sample.csv"
    if real_path.is_file():
        at.selectbox(key="sample_file").select("online_retail_sample.csv").run()
        assert not at.exception and not at.error
        assert at.session_state["input_signature"][0] == "online_retail_sample.csv"
        assert any("online_retail_sample.csv" in item.value for item in at.caption)
    else:
        assert "online_retail_sample.csv" not in at.selectbox(key="sample_file").options
