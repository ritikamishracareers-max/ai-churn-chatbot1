"""Agent responsible for loading, validating, and normalizing data."""

from multi_agent.tools.data_tools import (
    build_dataset_profile,
    infer_feature_groups,
    load_dataset,
    normalize_dataset,
    validate_dataset,
)


class DataAgent:
    """Prepare raw churn data for downstream agents."""

    def __init__(self, required_columns=None) -> None:
        self.required_columns = required_columns or []

    def load(self, data_source):
        """Load, normalize, validate, and profile a dataset."""
        raw_dataset = self._load_dataset(data_source)
        normalized_dataset = self._normalize_dataset(raw_dataset)
        validated_dataset = self._validate_dataset(normalized_dataset)
        return self._build_prepared_payload(validated_dataset)

    def _load_dataset(self, data_source):
        """Read the incoming dataset from file or upload source."""
        return load_dataset(data_source)

    def _normalize_dataset(self, dataset):
        """Standardize dataset structure for consistent downstream analysis."""
        return normalize_dataset(dataset)

    def _validate_dataset(self, dataset):
        """Ensure the dataset meets the minimum schema requirements."""
        validate_dataset(dataset, required_columns=self.required_columns)
        return dataset

    def _build_prepared_payload(self, dataset):
        """Package the dataset with profile and feature metadata."""
        return {
            "dataset": dataset,
            "profile": build_dataset_profile(dataset),
            "feature_groups": infer_feature_groups(dataset),
            "data_quality": {
                "required_columns": self.required_columns,
                "validation_status": "passed",
            },
        }
