"""Risk scoring and churn pattern utilities."""

import pandas as pd

from multi_agent.tools.data_tools import find_churn_column


POSITIVE_CHURN_VALUES = {"1", "true", "yes", "churned", "exited", "left"}
RETENTION_FEATURE_KEYWORDS = {
    "tenure",
    "satisfaction",
    "engagement",
    "usage_days",
    "activity_score",
    "monthly_logins",
    "nps",
    "loyalty",
}


def build_risk_result(prepared_data, risk_threshold=60.0):
    """Build a complete risk analysis payload for downstream agents and dashboards."""
    dataset = prepared_data["dataset"]
    feature_groups = prepared_data["feature_groups"]
    churn_column = feature_groups["target"] or find_churn_column(dataset)

    scored_dataset = _build_scored_dataset(dataset, feature_groups, risk_threshold)
    high_risk_dataset = scored_dataset.loc[scored_dataset["risk_score"] >= float(risk_threshold)].copy()
    top_drivers = infer_top_drivers(scored_dataset, feature_groups, churn_column)

    return {
        "summary": _build_risk_summary(scored_dataset, churn_column, risk_threshold),
        "high_risk_preview": _build_high_risk_preview(high_risk_dataset),
        "top_drivers": top_drivers,
        "driver_summary": _build_driver_summary(top_drivers),
        "scored_dataset": scored_dataset,
    }


def calculate_risk_scores(dataset, feature_groups):
    """Create a normalized heuristic churn-risk score from dataset features."""
    numeric_columns = feature_groups["numeric"]
    categorical_columns = feature_groups["categorical"]

    if len(dataset) == 0:
        return pd.Series(dtype="float64")

    score_parts = []
    score_parts.extend(_build_numeric_score_parts(dataset, numeric_columns))
    score_parts.extend(_build_categorical_score_parts(dataset, categorical_columns))

    if not score_parts:
        return pd.Series([50.0] * len(dataset), index=dataset.index, dtype="float64")

    score_frame = pd.concat(score_parts, axis=1)
    mean_score = score_frame.mean(axis=1).fillna(0)
    return (mean_score * 100).round(2)


def infer_top_drivers(dataset, feature_groups, churn_column):
    """Infer the strongest churn drivers from available features."""
    if churn_column is None or churn_column not in dataset.columns:
        return []

    churn_series = _to_binary_churn(dataset[churn_column])
    if churn_series.notna().sum() < 2:
        return []

    drivers = []
    drivers.extend(_infer_numeric_drivers(dataset, feature_groups["numeric"], churn_series))
    drivers.extend(_infer_categorical_drivers(dataset, feature_groups["categorical"], churn_series))

    drivers.sort(key=lambda item: item["strength"], reverse=True)
    return drivers[:5]


def _build_scored_dataset(dataset, feature_groups, risk_threshold):
    """Create a scored dataset with business-friendly risk levels."""
    scored_dataset = dataset.copy()
    scored_dataset["risk_score"] = calculate_risk_scores(dataset, feature_groups)
    scored_dataset["risk_level"] = scored_dataset["risk_score"].apply(
        lambda score: _to_risk_level(score, risk_threshold)
    )
    return scored_dataset


def _build_risk_summary(scored_dataset, churn_column, risk_threshold):
    """Generate a concise analytical summary of churn risk."""
    high_risk_mask = scored_dataset["risk_score"] >= float(risk_threshold)
    total_rows = int(len(scored_dataset))

    return {
        "total_rows": total_rows,
        "high_risk_count": int(high_risk_mask.sum()),
        "high_risk_share": round((high_risk_mask.mean() * 100), 2) if total_rows > 0 else None,
        "average_risk_score": round(float(scored_dataset["risk_score"].mean()), 2) if total_rows > 0 else None,
        "observed_churn_rate": _observed_churn_rate(scored_dataset, churn_column),
        "churn_column": churn_column,
        "risk_threshold": float(risk_threshold),
        "low_risk_count": int((scored_dataset["risk_level"] == "low").sum()) if total_rows > 0 else 0,
        "medium_risk_count": int((scored_dataset["risk_level"] == "medium").sum()) if total_rows > 0 else 0,
    }


def _build_numeric_score_parts(dataset, numeric_columns):
    """Transform numeric columns into normalized risk signals."""
    score_parts = []

    for column in numeric_columns:
        series = pd.to_numeric(dataset[column], errors="coerce")
        if series.notna().sum() < 2:
            continue

        scaled = _min_max_scale(series)
        if _is_retention_feature(column):
            scaled = 1 - scaled

        filled = scaled.fillna(scaled.median() if scaled.notna().any() else 0)
        score_parts.append(filled.rename(column))

    return score_parts


def _build_categorical_score_parts(dataset, categorical_columns):
    """Transform categorical columns into weak rarity-based risk signals."""
    score_parts = []

    for column in categorical_columns:
        series = dataset[column].astype("string").str.strip().str.lower()
        if series.dropna().empty:
            continue

        rarity = _category_rarity_score(series)
        filled = rarity.fillna(rarity.median() if rarity.notna().any() else 0)
        score_parts.append(filled.rename(column))

    return score_parts


def _infer_numeric_drivers(dataset, numeric_columns, churn_series):
    """Estimate churn driver strength for numeric features."""
    drivers = []

    for column in numeric_columns:
        numeric_series = pd.to_numeric(dataset[column], errors="coerce")
        paired = pd.concat([numeric_series, churn_series], axis=1).dropna()
        if len(paired) < 3 or paired.iloc[:, 0].nunique() < 2:
            continue

        churn_mean = paired.loc[paired.iloc[:, 1] == 1, paired.columns[0]].mean()
        retain_mean = paired.loc[paired.iloc[:, 1] == 0, paired.columns[0]].mean()
        if pd.isna(churn_mean) or pd.isna(retain_mean):
            continue

        diff = abs(churn_mean - retain_mean)
        direction = "higher" if churn_mean > retain_mean else "lower"
        drivers.append(
            {
                "feature": column,
                "strength": round(float(diff), 4),
                "reason": f"churned customers show {direction} values than retained customers",
                "type": "numeric",
            }
        )

    return drivers


def _infer_categorical_drivers(dataset, categorical_columns, churn_series):
    """Estimate churn driver strength for categorical features."""
    drivers = []

    for column in categorical_columns:
        series = dataset[column].astype("string").str.strip().str.lower()
        paired = pd.concat([series, churn_series], axis=1).dropna()
        if len(paired) < 3 or paired.iloc[:, 0].nunique() < 2:
            continue

        category_stats = paired.groupby(paired.columns[0])[paired.columns[1]].mean()
        if category_stats.empty:
            continue

        top_category = category_stats.sort_values(ascending=False).index[0]
        top_rate = category_stats.loc[top_category]
        baseline = churn_series.mean()
        lift = abs(float(top_rate - baseline))

        drivers.append(
            {
                "feature": column,
                "strength": round(lift, 4),
                "reason": f"category '{top_category}' has elevated churn probability",
                "type": "categorical",
                "at_risk_category": str(top_category),
            }
        )

    return drivers


def _build_driver_summary(top_drivers):
    """Create a short narrative summary from the strongest drivers."""
    if not top_drivers:
        return "No strong churn drivers could be inferred from the available dataset."

    lead_driver = top_drivers[0]
    return (
        f"Top churn driver is {lead_driver['feature']} because {lead_driver['reason']}."
    )


def _build_high_risk_preview(dataset, limit=10):
    """Return a small preview for UI display."""
    if dataset.empty:
        return []

    preferred_columns = [
        column
        for column in dataset.columns
        if column in {"customer_id", "customerid", "risk_score", "risk_level"}
    ]
    preview_columns = preferred_columns or dataset.columns[: min(5, len(dataset.columns))].tolist()
    preview = dataset.sort_values("risk_score", ascending=False).head(limit)[preview_columns]
    return preview.to_dict(orient="records")


def _observed_churn_rate(dataset, churn_column):
    """Calculate churn rate from the detected churn column."""
    if churn_column is None or churn_column not in dataset.columns:
        return None

    churn_series = _to_binary_churn(dataset[churn_column]).dropna()
    if churn_series.empty:
        return None

    return round(float(churn_series.mean() * 100), 2)


def _to_binary_churn(series):
    """Normalize common churn labels into binary form."""
    normalized = series.astype("string").str.strip().str.lower()
    result = normalized.map(lambda value: 1 if value in POSITIVE_CHURN_VALUES else 0)

    numeric_series = pd.to_numeric(series, errors="coerce")
    result.loc[numeric_series == 1] = 1
    result.loc[numeric_series == 0] = 0

    return result


def _min_max_scale(series):
    """Scale numeric values into a 0-1 range safely."""
    series_min = series.min()
    series_max = series.max()
    if pd.isna(series_min) or pd.isna(series_max) or series_min == series_max:
        return pd.Series([0.5] * len(series), index=series.index, dtype="float64")

    return (series - series_min) / (series_max - series_min)


def _category_rarity_score(series):
    """Use category rarity as a weak risk signal for unfamiliar segments."""
    frequencies = series.value_counts(normalize=True, dropna=True)
    return series.map(lambda value: 1 - frequencies.get(value, 0))


def _is_retention_feature(column_name):
    """Detect numeric columns where higher values usually imply lower churn risk."""
    normalized = str(column_name).strip().lower()
    return any(keyword in normalized for keyword in RETENTION_FEATURE_KEYWORDS)


def _to_risk_level(score, risk_threshold):
    """Map a numeric score into a business-friendly risk level."""
    if score >= risk_threshold:
        return "high"
    if score >= 40:
        return "medium"
    return "low"
