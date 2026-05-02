"""Data utilities for robust, reusable churn analysis."""

from pathlib import Path

import pandas as pd


SUPPORTED_FILE_TYPES = {".csv", ".xlsx", ".xls"}
COMMON_CHURN_COLUMNS = {"churn", "is_churn", "exited", "attrition", "target"}
COMMON_ID_COLUMNS = {
    "customerid",
    "customer_id",
    "userid",
    "user_id",
    "accountid",
    "account_id",
    "id",
}
COMMON_MISSING_VALUES = {"": pd.NA, "na": pd.NA, "n/a": pd.NA, "null": pd.NA, "none": pd.NA}


def load_dataset(data_source):
    """Load a dataset from a CSV or Excel file path or uploaded file."""
    if hasattr(data_source, "read"):
        return _load_uploaded_dataset(data_source)

    return _load_path_dataset(data_source)


def normalize_dataset(dataset):
    """Normalize column names and common missing placeholders."""
    normalized_dataset = dataset.copy()
    normalized_dataset.columns = [_normalize_column_name(column) for column in dataset.columns]
    normalized_dataset = normalized_dataset.replace(COMMON_MISSING_VALUES)
    return normalized_dataset


def validate_dataset(dataset, required_columns=None):
    """Validate that a dataset is suitable for churn analysis."""
    _validate_dataset_not_empty(dataset)
    _validate_minimum_column_count(dataset)
    _validate_required_columns(dataset, required_columns or [])


def build_dataset_profile(dataset):
    """Build a business-friendly profile for the uploaded dataset."""
    missing_cells = int(dataset.isna().sum().sum())
    duplicate_rows = int(dataset.duplicated().sum())
    churn_column = find_churn_column(dataset)
    id_column = find_id_column(dataset)
    numeric_columns = dataset.select_dtypes(include=["number", "bool"]).columns.tolist()

    return {
        "row_count": int(len(dataset)),
        "column_count": int(len(dataset.columns)),
        "missing_cells": missing_cells,
        "duplicate_rows": duplicate_rows,
        "churn_column": churn_column,
        "id_column": id_column,
        "numeric_column_count": int(len(numeric_columns)),
        "categorical_column_count": int(len(dataset.columns) - len(numeric_columns)),
        "data_quality_score": _estimate_data_quality_score(dataset, missing_cells, duplicate_rows),
    }


def infer_feature_groups(dataset):
    """Group columns into numeric, categorical, target, and identifier types."""
    churn_column = find_churn_column(dataset)
    id_column = find_id_column(dataset)

    numeric_columns = dataset.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [column for column in dataset.columns if column not in numeric_columns]

    return {
        "numeric": [column for column in numeric_columns if column not in {churn_column, id_column}],
        "categorical": [column for column in categorical_columns if column not in {churn_column, id_column}],
        "target": churn_column,
        "identifier": id_column,
        "all_features": [
            column for column in dataset.columns if column not in {churn_column, id_column}
        ],
    }


def find_churn_column(dataset):
    """Detect a likely churn label column from common names."""
    for column in dataset.columns:
        if str(column).strip().lower() in COMMON_CHURN_COLUMNS:
            return column
    return None


def find_id_column(dataset):
    """Detect a likely identifier column."""
    for column in dataset.columns:
        if str(column).strip().lower() in COMMON_ID_COLUMNS:
            return column
    return None


def _load_uploaded_dataset(data_source):
    """Load an uploaded file object into a dataframe."""
    file_name = getattr(data_source, "name", "")
    file_suffix = Path(file_name).suffix.lower()
    _validate_file_suffix(file_suffix)

    if hasattr(data_source, "seek"):
        data_source.seek(0)

    if file_suffix == ".csv":
        return pd.read_csv(data_source)

    return pd.read_excel(data_source)


def _load_path_dataset(data_source):
    """Load a dataset from a filesystem path."""
    path = Path(data_source)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    file_suffix = path.suffix.lower()
    _validate_file_suffix(file_suffix)

    if file_suffix == ".csv":
        return pd.read_csv(path)

    return pd.read_excel(path)


def _validate_dataset_not_empty(dataset):
    """Ensure a dataset object exists and contains rows."""
    if dataset is None or getattr(dataset, "empty", False):
        raise ValueError("Dataset is empty.")


def _validate_minimum_column_count(dataset):
    """Ensure the dataset contains enough columns for analysis."""
    if len(dataset.columns) < 2:
        raise ValueError("Dataset must contain at least two columns.")


def _validate_required_columns(dataset, required_columns):
    """Ensure caller-required columns exist after normalization."""
    missing_columns = [
        _normalize_column_name(column)
        for column in required_columns
        if _normalize_column_name(column) not in dataset.columns
    ]
    if missing_columns:
        raise ValueError(
            "Dataset is missing required columns: " + ", ".join(sorted(missing_columns))
        )


def _estimate_data_quality_score(dataset, missing_cells, duplicate_rows):
    """Estimate a simple data quality score for quick UI feedback."""
    total_cells = max(int(len(dataset) * len(dataset.columns)), 1)
    missing_ratio = missing_cells / total_cells
    duplicate_ratio = duplicate_rows / max(len(dataset), 1)

    score = 100 - (missing_ratio * 60) - (duplicate_ratio * 40)
    return round(max(0.0, min(100.0, score)), 1)


def _normalize_column_name(column_name):
    """Normalize column names to a compact snake-like style."""
    normalized = str(column_name).strip().lower()
    for old_value, new_value in ((" ", "_"), ("-", "_"), ("/", "_")):
        normalized = normalized.replace(old_value, new_value)
    while "__" in normalized:
        normalized = normalized.replace("__", "_")
    return normalized


def _validate_file_suffix(file_suffix):
    """Ensure only supported file formats are accepted."""
    if file_suffix not in SUPPORTED_FILE_TYPES:
        supported_formats = ", ".join(sorted(SUPPORTED_FILE_TYPES))
        raise ValueError(
            f"Unsupported file format: {file_suffix}. Supported: {supported_formats}"
        )
