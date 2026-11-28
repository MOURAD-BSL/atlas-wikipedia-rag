"""Bounded, local Pandas profiling and deterministic dataset questions."""

from __future__ import annotations

import csv
import io
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import MAX_UPLOAD_BYTES

MAX_DATASET_ROWS = 50_000
MAX_DATASET_COLUMNS = 100
MAX_DATASET_CELLS = 1_000_000
MAX_XLSX_EXPANDED_BYTES = 100 * 1024 * 1024
MAX_XLSX_ENTRIES = 10_000
MAX_QUESTION_CHARACTERS = 2_000
SUPPORTED_DATASETS = {".csv", ".xlsx"}


class DataAnalysisError(ValueError):
    """The dataset or query exceeds the supported safe analysis limits."""


@dataclass(frozen=True)
class DatasetProfile:
    filename: str
    row_count: int
    column_count: int
    duplicate_rows: int
    columns: list[dict[str, Any]]
    numeric_summary: list[dict[str, Any]]
    correlations: list[dict[str, Any]]
    outliers: list[dict[str, Any]]
    cleaning_suggestions: list[str]


def _safe_headers(raw_headers: list[Any]) -> list[str]:
    if not raw_headers:
        raise DataAnalysisError("The dataset needs a header row with at least one column.")
    if len(raw_headers) > MAX_DATASET_COLUMNS:
        raise DataAnalysisError(f"Datasets are limited to {MAX_DATASET_COLUMNS} columns.")
    headers: list[str] = []
    used: set[str] = set()
    for index, value in enumerate(raw_headers, start=1):
        name = re.sub(r"\s+", " ", str(value or "")).strip() or f"column_{index}"
        name = name[:128]
        base = name
        suffix = 2
        while name.casefold() in used:
            name = f"{base[:120]}_{suffix}"
            suffix += 1
        used.add(name.casefold())
        headers.append(name)
    return headers


def _validate_xlsx_archive(payload: bytes) -> None:
    try:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_XLSX_ENTRIES:
                raise DataAnalysisError("This workbook contains too many internal files.")
            if sum(entry.file_size for entry in entries) > MAX_XLSX_EXPANDED_BYTES:
                raise DataAnalysisError("This workbook expands beyond Atlas's 100 MB safety limit.")
            if any(".." in Path(entry.filename).parts or entry.filename.startswith(("/", "\\")) for entry in entries):
                raise DataAnalysisError("This workbook contains an unsafe internal file path.")
            names = set(archive.namelist())
            if "[Content_Types].xml" not in names or "xl/workbook.xml" not in names:
                raise DataAnalysisError("This file is not a valid XLSX workbook.")
    except (zipfile.BadZipFile, OSError) as error:
        raise DataAnalysisError("This file is not a valid XLSX workbook.") from error


def load_dataset(filename: str, payload: bytes) -> pd.DataFrame:
    """Read one bounded CSV or first-sheet XLSX into memory without executing workbook formulas."""
    if not isinstance(filename, str) or Path(filename).suffix.casefold() not in SUPPORTED_DATASETS:
        raise DataAnalysisError("Upload a CSV or XLSX dataset.")
    if not isinstance(payload, bytes) or not payload:
        raise DataAnalysisError("Choose a non-empty dataset file.")
    if len(payload) > MAX_UPLOAD_BYTES:
        raise DataAnalysisError(f"Dataset uploads are limited to {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")

    extension = Path(filename).suffix.casefold()
    if extension == ".csv":
        try:
            text = payload.decode("utf-8-sig")
            reader = csv.reader(io.StringIO(text), strict=True)
            raw_headers = next(reader, [])
            headers = _safe_headers(raw_headers)
            row_limit = min(MAX_DATASET_ROWS, MAX_DATASET_CELLS // len(headers)) + 1
            frame = pd.read_csv(
                io.BytesIO(payload),
                encoding="utf-8-sig",
                header=0,
                names=headers,
                nrows=row_limit,
                low_memory=False,
            )
        except DataAnalysisError:
            raise
        except (UnicodeDecodeError, csv.Error, pd.errors.ParserError, ValueError, OSError) as error:
            raise DataAnalysisError("Atlas could not parse this CSV. Check its UTF-8 encoding and consistent rows.") from error
        if len(frame) >= row_limit:
            raise DataAnalysisError(
                f"This dataset exceeds the current limit of {min(MAX_DATASET_ROWS, MAX_DATASET_CELLS // len(headers)):,} rows."
            )
    else:
        _validate_xlsx_archive(payload)
        try:
            from openpyxl import load_workbook

            workbook = load_workbook(io.BytesIO(payload), read_only=True, data_only=True, keep_links=False)
            try:
                sheet = workbook.active
                if sheet.max_column is not None and sheet.max_column > MAX_DATASET_COLUMNS:
                    raise DataAnalysisError(f"Datasets are limited to {MAX_DATASET_COLUMNS} columns.")
                max_rows = min(MAX_DATASET_ROWS, MAX_DATASET_CELLS // max(1, int(sheet.max_column or 1)))
                if sheet.max_row is not None and sheet.max_row > max_rows + 1:
                    raise DataAnalysisError(f"This workbook exceeds the current limit of {max_rows:,} rows.")
                rows = sheet.iter_rows(values_only=True)
                raw_headers = list(next(rows, ()))
                headers = _safe_headers(raw_headers)
                max_rows = min(MAX_DATASET_ROWS, MAX_DATASET_CELLS // len(headers))
                records = []
                for index, row in enumerate(rows, start=1):
                    if index > max_rows:
                        raise DataAnalysisError(f"This workbook exceeds the current limit of {max_rows:,} rows.")
                    records.append(row[: len(headers)])
                frame = pd.DataFrame(records, columns=headers)
            finally:
                workbook.close()
        except DataAnalysisError:
            raise
        except Exception as error:
            raise DataAnalysisError("Atlas could not read this XLSX workbook. Try saving a clean .xlsx copy.") from error

    if frame.empty or frame.shape[1] == 0:
        raise DataAnalysisError("The dataset contains no data rows or columns.")
    if frame.shape[0] > MAX_DATASET_ROWS or frame.shape[1] > MAX_DATASET_COLUMNS:
        raise DataAnalysisError("This dataset exceeds Atlas's row or column limit.")
    if frame.shape[0] * frame.shape[1] > MAX_DATASET_CELLS:
        raise DataAnalysisError(f"Datasets are limited to {MAX_DATASET_CELLS:,} cells.")
    frame.columns = [str(column)[:128] for column in frame.columns]
    return frame


def profile_dataset(frame: pd.DataFrame, filename: str = "dataset") -> DatasetProfile:
    """Compute missingness, descriptive statistics, correlations, outliers, and cleaning hints."""
    if not isinstance(frame, pd.DataFrame) or frame.empty or frame.shape[1] == 0:
        raise DataAnalysisError("The dataset must contain at least one row and one column.")
    if frame.shape[0] > MAX_DATASET_ROWS or frame.shape[1] > MAX_DATASET_COLUMNS or frame.size > MAX_DATASET_CELLS:
        raise DataAnalysisError("This dataset exceeds Atlas's profiling limits.")

    columns: list[dict[str, Any]] = []
    numeric_summary: list[dict[str, Any]] = []
    outliers: list[dict[str, Any]] = []
    suggestions: list[str] = []
    numeric_columns = list(frame.select_dtypes(include=[np.number]).columns)
    for name in frame.columns:
        series = frame[name]
        missing_count = int(series.isna().sum())
        unique_count = int(series.nunique(dropna=True))
        non_finite_count = (
            int(np.isinf(pd.to_numeric(series, errors="coerce").dropna()).sum())
            if name in numeric_columns else 0
        )
        column_profile = {
            "column": str(name),
            "dtype": str(series.dtype),
            "missing_count": missing_count,
            "missing_percent": round(100 * missing_count / len(frame), 2),
            "unique_values": unique_count,
        }
        if name in numeric_columns:
            column_profile["non_finite_count"] = non_finite_count
        columns.append(column_profile)
        if missing_count:
            suggestions.append(f"{name}: {missing_count:,} missing value(s); review an explicit fill or removal rule.")
        if non_finite_count:
            suggestions.append(f"{name}: {non_finite_count:,} infinite value(s); replace or investigate before numeric analysis.")
        if unique_count <= 1:
            suggestions.append(f"{name}: constant or empty column; consider excluding it from analysis.")

    for name in numeric_columns:
        raw_values = pd.to_numeric(frame[name], errors="coerce").dropna()
        values = raw_values[np.isfinite(raw_values)]
        if values.empty:
            continue
        summary = {
            "column": str(name),
            "count": int(values.count()),
            "mean": float(values.mean()),
            "median": float(values.median()),
            "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }
        numeric_summary.append({key: round(value, 5) if isinstance(value, float) and math.isfinite(value) else value
                                for key, value in summary.items()})
        q1, q3 = values.quantile(0.25), values.quantile(0.75)
        iqr = q3 - q1
        if iqr > 0:
            low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            count = int(((values < low) | (values > high)).sum())
            if count:
                outliers.append({"column": str(name), "count": count, "lower_bound": round(float(low), 5),
                                 "upper_bound": round(float(high), 5)})
                suggestions.append(f"{name}: {count:,} potential IQR outlier(s); inspect before removing or winsorizing.")

    correlations: list[dict[str, Any]] = []
    if len(numeric_columns) > 1:
        finite_numeric = frame[numeric_columns].replace([np.inf, -np.inf], np.nan)
        corr = finite_numeric.corr(method="pearson", min_periods=2)
        for left_index, left in enumerate(numeric_columns):
            for right in numeric_columns[left_index + 1 :]:
                value = corr.loc[left, right]
                if pd.notna(value):
                    correlations.append({"left": str(left), "right": str(right), "correlation": round(float(value), 5)})
        correlations.sort(key=lambda pair: (-abs(pair["correlation"]), pair["left"], pair["right"]))
    duplicates = int(frame.duplicated().sum())
    if duplicates:
        suggestions.append(f"{duplicates:,} duplicate row(s); confirm whether they represent repeated observations.")
    if not suggestions:
        suggestions.append("No missing values, constant columns, IQR outliers, or duplicate rows were detected by these checks.")
    return DatasetProfile(
        filename=Path(filename).name[:255],
        row_count=int(len(frame)),
        column_count=int(frame.shape[1]),
        duplicate_rows=duplicates,
        columns=columns,
        numeric_summary=numeric_summary,
        correlations=correlations,
        outliers=outliers,
        cleaning_suggestions=suggestions[:50],
    )


def answer_dataset_question(frame: pd.DataFrame, question: str, profile: DatasetProfile | None = None) -> dict[str, Any]:
    """Map common analysis questions to fixed Pandas summaries; never generate or execute code."""
    if not isinstance(question, str) or not question.strip():
        raise DataAnalysisError("Enter a question about the dataset.")
    question = question.strip()
    if len(question) > MAX_QUESTION_CHARACTERS:
        raise DataAnalysisError(f"Dataset questions are limited to {MAX_QUESTION_CHARACTERS:,} characters.")
    profile = profile or profile_dataset(frame)
    lowered = question.casefold()
    if any(word in lowered for word in ("missing", "null", "empty", "na values")):
        missing = [item for item in profile.columns if item["missing_count"]]
        if not missing:
            return {"intent": "missing_values", "answer": "No missing values were detected in the uploaded dataset.", "data": []}
        labels = ", ".join(f"{item['column']} ({item['missing_count']:,}, {item['missing_percent']:.1f}%)" for item in missing)
        return {"intent": "missing_values", "answer": f"Missing values appear in: {labels}.", "data": missing}

    if any(word in lowered for word in ("correlation", "correlat", "relationship", "affect", "factors")):
        if not profile.correlations:
            return {"intent": "correlation", "answer": "At least two usable numeric columns are needed for a correlation analysis.", "data": []}
        strongest = profile.correlations[:10]
        description = "; ".join(f"{item['left']} ↔ {item['right']}: r={item['correlation']:.3f}" for item in strongest)
        return {"intent": "correlation", "answer": f"Strongest numeric relationships in this dataset: {description}.", "data": strongest}

    if any(word in lowered for word in ("outlier", "anomal", "unusual")):
        if not profile.outliers:
            return {"intent": "outliers", "answer": "The IQR check found no potential outliers in numeric columns.", "data": []}
        data = profile.outliers[:20]
        description = "; ".join(f"{item['column']}: {item['count']:,} potential outlier(s)" for item in data)
        return {"intent": "outliers", "answer": f"Potential IQR outliers: {description}.", "data": data}

    if any(word in lowered for word in ("clean", "duplicate", "quality")):
        return {"intent": "cleaning", "answer": " ".join(profile.cleaning_suggestions), "data": profile.cleaning_suggestions}

    if any(word in lowered for word in ("predict", "forecast", "time series", "time-series", "train a model")):
        return {
            "intent": "unsupported",
            "answer": (
                "Prediction and time-series forecasting are not enabled in this Data Analysis Lab slice. "
                "No model was trained; use the descriptive summaries and charts for the uploaded data."
            ),
            "data": [],
        }

    matching_columns = sorted(
        (str(column) for column in frame.columns if str(column).casefold() in lowered),
        key=lambda column: (-len(column), column.casefold()),
    )
    if matching_columns:
        name = matching_columns[0]
        series = frame[name]
        if pd.api.types.is_numeric_dtype(series):
            summary = next((item for item in profile.numeric_summary if item["column"] == name), None)
            if summary:
                answer = (
                    f"{name}: mean {summary['mean']:.3f}, median {summary['median']:.3f}, "
                    f"range {summary['min']:.3f} to {summary['max']:.3f}, based on {summary['count']:,} non-missing rows."
                )
                return {"intent": "numeric_summary", "answer": answer, "data": [summary]}
        counts = series.value_counts(dropna=True).head(5)
        values = [
            {
                "value": (str(value)[:256] + "…" if len(str(value)) > 256 else str(value)),
                "count": int(count),
            }
            for value, count in counts.items()
        ]
        if values:
            description = ", ".join(f"{item['value']} ({item['count']:,})" for item in values)
            return {"intent": "category_summary", "answer": f"Most common values in {name}: {description}.", "data": values}

    return {
        "intent": "overview",
        "answer": (
            f"The dataset has {profile.row_count:,} rows and {profile.column_count} columns. "
            "I can report missing values, numeric summaries, strongest correlations, potential IQR outliers, "
            "duplicate rows, and common values for a named column."
        ),
        "data": {"rows": profile.row_count, "columns": profile.column_count, "duplicates": profile.duplicate_rows},
    }
