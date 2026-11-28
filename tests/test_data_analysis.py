from io import BytesIO

import pandas as pd
import pytest
from openpyxl import Workbook

import src.data_analysis as data_analysis
from src.data_analysis import (
    DataAnalysisError,
    answer_dataset_question,
    load_dataset,
    profile_dataset,
)


def _csv_bytes(text=None):
    text = text or (
        "sales,marketing,region\n"
        "10,2,A\n"
        "20,4,B\n"
        "30,,A\n"
        "40,8,B\n"
        "1000,10,C\n"
        "20,4,B\n"
    )
    return text.encode("utf-8")


def _xlsx_bytes():
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Sales"
    sheet.append(["Sales", "Marketing", "Region", "Formula"])
    sheet.append([10, 2, "A", "=1+2"])
    sheet.append([20, 4, "B", None])
    sheet.append([30, 6, "A", None])
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def test_csv_profile_reports_missing_values_correlations_outliers_and_duplicates():
    frame = load_dataset("sales.csv", _csv_bytes())
    profile = profile_dataset(frame, "sales.csv")

    assert (profile.row_count, profile.column_count, profile.duplicate_rows) == (6, 3, 1)
    assert {item["column"]: item["missing_count"] for item in profile.columns}["marketing"] == 1
    assert profile.numeric_summary[0]["column"] == "sales"
    assert profile.correlations
    assert profile.outliers[0]["column"] == "sales"
    assert any("duplicate row" in item for item in profile.cleaning_suggestions)


def test_xlsx_is_read_locally_from_first_sheet_without_evaluating_formulas():
    frame = load_dataset("sales.xlsx", _xlsx_bytes())

    assert list(frame.columns) == ["Sales", "Marketing", "Region", "Formula"]
    assert len(frame) == 3
    assert pd.isna(frame.loc[0, "Formula"])


def test_dataset_question_maps_to_fixed_pandas_operations():
    frame = load_dataset("sales.csv", _csv_bytes())
    profile = profile_dataset(frame)

    missing = answer_dataset_question(frame, "Which columns have missing values?", profile)
    correlation = answer_dataset_question(frame, "What numeric factors correlate?", profile)
    outliers = answer_dataset_question(frame, "Are there unusual values?", profile)
    summary = answer_dataset_question(frame, "What is the average sales?", profile)
    overview = answer_dataset_question(frame, "Predict next month's sales", profile)

    assert missing["intent"] == "missing_values" and "marketing" in missing["answer"]
    assert correlation["intent"] == "correlation" and correlation["data"]
    assert outliers["intent"] == "outliers" and "sales" in outliers["answer"]
    assert summary["intent"] == "numeric_summary" and "mean" in summary["answer"]
    assert overview["intent"] == "unsupported" and "No model was trained" in overview["answer"]


def test_dataset_validation_rejects_bad_file_type_encoding_and_oversized_inputs(monkeypatch):
    with pytest.raises(DataAnalysisError, match="CSV or XLSX"):
        load_dataset("report.xls", b"anything")
    with pytest.raises(DataAnalysisError, match="UTF-8"):
        load_dataset("bad.csv", b"\xff\xfe\xfa")

    monkeypatch.setattr(data_analysis, "MAX_UPLOAD_BYTES", 5)
    with pytest.raises(DataAnalysisError, match="limited to"):
        load_dataset("large.csv", b"a,b\n1,2\n")


def test_csv_schema_limits_and_row_cell_caps_are_checked_before_full_load(monkeypatch):
    monkeypatch.setattr(data_analysis, "MAX_DATASET_COLUMNS", 2)
    with pytest.raises(DataAnalysisError, match="limited to 2 columns"):
        load_dataset("wide.csv", b"a,b,c\n1,2,3\n")

    monkeypatch.setattr(data_analysis, "MAX_DATASET_COLUMNS", 100)
    monkeypatch.setattr(data_analysis, "MAX_DATASET_ROWS", 2)
    with pytest.raises(DataAnalysisError, match="exceeds the current limit of 2 rows"):
        load_dataset("many.csv", b"x\n1\n2\n3\n")


def test_profile_rejects_empty_or_over_limit_frames(monkeypatch):
    with pytest.raises(DataAnalysisError, match="at least one row"):
        profile_dataset(pd.DataFrame())

    monkeypatch.setattr(data_analysis, "MAX_DATASET_ROWS", 2)
    with pytest.raises(DataAnalysisError, match="profiling limits"):
        profile_dataset(pd.DataFrame({"x": range(3)}), filename="large")


def test_profile_excludes_infinite_values_from_numeric_results():
    frame = pd.DataFrame({"x": [1.0, 2.0, float("inf")], "y": [2.0, 4.0, 6.0]})
    profile = profile_dataset(frame)

    x_summary = next(item for item in profile.numeric_summary if item["column"] == "x")
    x_column = next(item for item in profile.columns if item["column"] == "x")
    assert x_summary["count"] == 2
    assert x_summary["max"] == 2.0
    assert x_column["non_finite_count"] == 1
    correlation = next(item for item in profile.correlations if item["left"] == "x" and item["right"] == "y")
    assert correlation["correlation"] == 1.0
    assert any("infinite value" in item for item in profile.cleaning_suggestions)
