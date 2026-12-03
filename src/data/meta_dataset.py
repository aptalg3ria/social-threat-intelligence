"""
src/data/meta_dataset.py
------------------------
Schema, provenance validation utilities, and anti-fabrication guards for
Agent 3 Meta-Datasets.

Enforces strict separation between:
  - 'human_annotated'   : Genuine human moderator decisions
  - 'policy_derived'    : Rule-generated labels over REAL base-agent model outputs
  - 'synthetic_bootstrap': Legacy simulated proof-of-concept records

Also provides `validate_real_evidence_meta_dataset()` which strictly rejects:
  1. Synthetic/simulated model predictions (`is_synthetic=True` or synthetic origins).
  2. Fabricated combined news-account pairs lacking genuine single-case linkage.
"""

from __future__ import annotations

import os
from typing import Iterable

import numpy as np
import pandas as pd

from src.models.logistic_regression import (
    EVIDENCE_FEATURE_COLUMNS,
    META_CLASSES,
    META_FEATURE_COLUMNS,
    validate_and_prepare_evidence_array,
)


VALID_LABEL_SOURCES: tuple[str, ...] = (
    "human_annotated",
    "policy_derived",
    "synthetic_bootstrap",
)

SYNTHETIC_METADATA_COLUMNS: tuple[str, ...] = (
    "is_synthetic",
    "data_origin",
)

VALID_DATA_ORIGINS: tuple[str, ...] = (
    "human",
    "real_model_output",
    "synthetic",
)

VALID_EVIDENCE_MODES: tuple[str, ...] = (
    "NEWS_ONLY",
    "ACCOUNT_ONLY",
    "COMBINED",
)

RAW_REQUIRED_COLUMNS: tuple[str, ...] = (
    "case_id",
    "text",
    "followers_count",
    "friends_count",
    "statuses_count",
)

RAW_OPTIONAL_ACCOUNT_COLUMNS: tuple[str, ...] = (
    "favourites_count",
    "average_tweets_per_day",
    "account_age_days",
    "default_profile",
    "default_profile_image",
    "geo_enabled",
    "verified",
    "created_at",
    "description",
    "screen_name",
)

PROVENANCE_AND_ANNOTATION_COLUMNS: tuple[str, ...] = (
    "source_text_id",
    "source_account_id",
    "moderation_label",
    "label_source",
    "annotator_id",
    "annotation_notes",
)

ANNOTATION_TEMPLATE_COLUMNS: tuple[str, ...] = (
    RAW_REQUIRED_COLUMNS
    + RAW_OPTIONAL_ACCOUNT_COLUMNS
    + PROVENANCE_AND_ANNOTATION_COLUMNS
)

EXTRACTED_META_DATASET_COLUMNS: tuple[str, ...] = (
    "case_id",
    "source_text_id",
    "source_account_id",
    "fake_news_prediction",
    "bot_prediction",
) + META_FEATURE_COLUMNS + (
    "moderation_label",
    "label_source",
    "annotator_id",
)


def _check_missing_columns(df: pd.DataFrame, required: Iterable[str], context: str) -> None:
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"{context} is missing required columns: {missing}")


def _coerce_bool_series(series: pd.Series, column_name: str) -> pd.Series:
    """Parse a boolean metadata column strictly without silent NaN coercion."""
    if series.isna().any():
        raise ValueError(f"Column '{column_name}' contains missing values.")
    parsed = []
    for val in series:
        if isinstance(val, (bool, np.bool_)):
            parsed.append(bool(val))
        elif isinstance(val, str):
            norm = val.strip().lower()
            if norm in ("true", "1", "yes"):
                parsed.append(True)
            elif norm in ("false", "0", "no"):
                parsed.append(False)
            else:
                raise ValueError(f"Invalid boolean value {val!r} in '{column_name}'.")
        elif isinstance(val, (int, np.integer)) and int(val) in (0, 1):
            parsed.append(bool(int(val)))
        else:
            raise ValueError(f"Unsupported value {val!r} in '{column_name}'.")
    return pd.Series(parsed, index=series.index, dtype=bool)


def _validate_labels_and_provenance(
    df: pd.DataFrame,
    require_human_annotated: bool,
    context: str,
) -> pd.Series:
    """Validate moderation labels, label_source, and synthetic metadata consistency."""
    _check_missing_columns(df, ("moderation_label", "label_source"), context)

    labels = df["moderation_label"].astype(str).str.strip().str.upper()
    invalid_mask = df["moderation_label"].isna() | (~labels.isin(META_CLASSES))
    if invalid_mask.any():
        bad_vals = df.loc[invalid_mask, "moderation_label"].unique().tolist()[:5]
        raise ValueError(
            f"Invalid or missing moderation_label values: {bad_vals}. "
            f"Expected one of {META_CLASSES}."
        )

    sources = df["label_source"].astype(str).str.strip().str.lower()
    invalid_src = df["label_source"].isna() | (~sources.isin(VALID_LABEL_SOURCES))
    if invalid_src.any():
        bad_src = df.loc[invalid_src, "label_source"].unique().tolist()[:5]
        raise ValueError(
            f"Invalid 'label_source' values: {bad_src}. "
            f"Expected one of {VALID_LABEL_SOURCES}."
        )

    is_synth_series = None
    if "is_synthetic" in df.columns:
        is_synth_series = _coerce_bool_series(df["is_synthetic"], "is_synthetic")

    origin_series = None
    if "data_origin" in df.columns:
        origin_series = df["data_origin"].astype(str).str.strip().str.lower()
        invalid_origin = df["data_origin"].isna() | (~origin_series.isin(VALID_DATA_ORIGINS))
        if invalid_origin.any():
            bad_org = df.loc[invalid_origin, "data_origin"].unique().tolist()[:5]
            raise ValueError(
                f"Invalid 'data_origin' values: {bad_org}. "
                f"Expected one of {VALID_DATA_ORIGINS}."
            )

    if is_synth_series is not None and origin_series is not None:
        mismatch = (is_synth_series & (origin_series != "synthetic")) | (
            (~is_synth_series) & (origin_series == "synthetic")
        )
        if mismatch.any():
            raise ValueError(
                "Inconsistent synthetic metadata: 'is_synthetic' and 'data_origin' disagree."
            )

    if is_synth_series is not None and (is_synth_series & (sources == "human_annotated")).any():
        raise ValueError(
            "Inconsistent provenance: 'is_synthetic=True' cannot be marked as 'human_annotated'."
        )
    if origin_series is not None and ((origin_series == "synthetic") & (sources == "human_annotated")).any():
        raise ValueError(
            "Inconsistent provenance: data_origin='synthetic' cannot be marked as 'human_annotated'."
        )

    if require_human_annotated:
        if (sources != "human_annotated").any():
            bad_non_human = sorted(sources[sources != "human_annotated"].unique().tolist())
            raise ValueError(
                f"Training rejected: dataset contains non-human-annotated rows "
                f"({bad_non_human}). Keep synthetic_bootstrap / policy_derived data "
                "separate from genuine human-reviewed labels."
            )
        if is_synth_series is not None and is_synth_series.any():
            raise ValueError(
                "Training rejected: dataset has is_synthetic=True rows. "
                "Genuine human-reviewed labels are required."
            )
        if origin_series is not None and (origin_series == "synthetic").any():
            raise ValueError(
                "Training rejected: dataset has data_origin='synthetic' rows. "
                "Genuine human-reviewed labels are required."
            )

    return labels


def validate_raw_meta_dataset(
    df: pd.DataFrame,
    require_labels: bool = True,
    require_human_annotated: bool = True,
) -> pd.DataFrame:
    """Validate a raw paired (text + account metadata) Meta-Dataset DataFrame."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Raw Meta-Dataset cannot be empty.")

    _check_missing_columns(df, RAW_REQUIRED_COLUMNS, "Raw Meta-Dataset")

    if df["case_id"].isna().any() or (df["case_id"].astype(str).str.strip() == "").any():
        raise ValueError("Raw Meta-Dataset contains empty or missing 'case_id' values.")
    if df["case_id"].duplicated().any():
        dupes = df.loc[df["case_id"].duplicated(), "case_id"].tolist()[:5]
        raise ValueError(f"Duplicate 'case_id' entries detected: {dupes}")
    if df["text"].isna().any():
        raise ValueError("Raw Meta-Dataset contains missing 'text' values.")

    if require_labels:
        _validate_labels_and_provenance(
            df,
            require_human_annotated=require_human_annotated,
            context="Labeled Meta-Dataset",
        )

    return df


def validate_meta_features_dataset(
    df: pd.DataFrame,
    require_labels: bool = True,
    require_human_annotated: bool = True,
    require_all_classes: bool = False,
) -> pd.DataFrame:
    """Validate a legacy 6-feature coupled Meta-Dataset."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Extracted Meta-Dataset cannot be empty.")

    _check_missing_columns(df, ("case_id",) + META_FEATURE_COLUMNS, "Meta-Feature Dataset")

    feat_values = df[list(META_FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    if np.isnan(feat_values).any() or np.isinf(feat_values).any():
        raise ValueError("Meta-feature columns contain NaN or infinite values.")
    if (feat_values < 0.0).any() or (feat_values > 1.0).any():
        raise ValueError("All meta-feature probabilities/confidences must lie in [0.0, 1.0].")

    if require_labels:
        labels = _validate_labels_and_provenance(
            df,
            require_human_annotated=require_human_annotated,
            context="Labeled Meta-Feature Dataset",
        )

        if require_all_classes:
            present = set(labels.unique())
            missing_classes = [c for c in META_CLASSES if c not in present]
            if missing_classes:
                raise ValueError(
                    f"Dataset does not contain all 3 required classes; missing: {missing_classes}."
                )

    return df


def validate_real_evidence_meta_dataset(
    df: pd.DataFrame,
    require_labels: bool = True,
    require_human_annotated: bool = True,
    reject_synthetic_predictions: bool = True,
) -> pd.DataFrame:
    """
    Validate a Separate-Evidence Meta-Dataset built from REAL base-agent predictions.

    Enforces:
      1. Exact 6 `EVIDENCE_FEATURE_COLUMNS` with valid 0/1 masks and None/NaN iff mask==0.
      2. When `reject_synthetic_predictions=True` (default): rejects any row marked
         `is_synthetic=True`, `data_origin='synthetic'`, `label_source='synthetic_bootstrap'`,
         or `feature_origin` containing 'synthetic' or 'simulated'.
      3. Anti-fabrication guard on COMBINED rows (`news=1` & `account=1`): rejects any
         COMBINED row unless `relationship_provenance == 'genuine_linked_observation'`
         and `source_dataset` does not mix unlinked datasets (e.g. pairing `Fake.csv`
         with `twitter_human_bots_dataset`).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise ValueError("Evidence Meta-Dataset cannot be empty.")

    _check_missing_columns(df, ("case_id",) + EVIDENCE_FEATURE_COLUMNS, "Evidence Meta-Dataset")

    if df["case_id"].isna().any() or (df["case_id"].astype(str).str.strip() == "").any():
        raise ValueError("Evidence Meta-Dataset contains empty or missing 'case_id' values.")
    if df["case_id"].duplicated().any():
        dupes = df.loc[df["case_id"].duplicated(), "case_id"].tolist()[:5]
        raise ValueError(f"Duplicate 'case_id' entries detected: {dupes}")

    validate_and_prepare_evidence_array(df[list(EVIDENCE_FEATURE_COLUMNS)])

    mn = df["news_evidence_available"].astype(int)
    ma = df["account_evidence_available"].astype(int)
    if ((mn == 0) & (ma == 0)).any():
        raise ValueError(
            "Evidence Meta-Dataset contains rows with both news_evidence_available=0 "
            "and account_evidence_available=0."
        )

    if "evidence_mode" in df.columns:
        modes = df["evidence_mode"].astype(str).str.strip().str.upper()
        invalid_m = ~modes.isin(VALID_EVIDENCE_MODES)
        if invalid_m.any():
            raise ValueError(
                f"Invalid 'evidence_mode' values: {df.loc[invalid_m, 'evidence_mode'].unique().tolist()[:5]}. "
                f"Expected {VALID_EVIDENCE_MODES}."
            )
        expected_modes = np.where(
            (mn == 1) & (ma == 1),
            "COMBINED",
            np.where(mn == 1, "NEWS_ONLY", "ACCOUNT_ONLY"),
        )
        if (modes.to_numpy() != expected_modes).any():
            raise ValueError(
                "Column 'evidence_mode' disagrees with (news_evidence_available, account_evidence_available)."
            )

    if reject_synthetic_predictions:
        if "is_synthetic" in df.columns and _coerce_bool_series(df["is_synthetic"], "is_synthetic").any():
            raise ValueError(
                "Synthetic predictions rejected: real-prediction dataset cannot contain 'is_synthetic=True' rows."
            )
        if "data_origin" in df.columns:
            origins = df["data_origin"].astype(str).str.strip().str.lower()
            if (origins == "synthetic").any():
                raise ValueError(
                    "Synthetic predictions rejected: real-prediction dataset cannot contain data_origin='synthetic'."
                )
        if "label_source" in df.columns:
            lsrc = df["label_source"].astype(str).str.strip().str.lower()
            if (lsrc == "synthetic_bootstrap").any():
                raise ValueError(
                    "Synthetic records rejected: 'synthetic_bootstrap' rows are not permitted in real-prediction training."
                )
        if "feature_origin" in df.columns:
            forig = df["feature_origin"].astype(str).str.strip().str.lower()
            bad_f = forig.str.contains("synthetic|simulated|random", regex=True)
            if bad_f.any():
                raise ValueError(
                    f"Simulated/synthetic feature_origin rejected: {df.loc[bad_f, 'feature_origin'].unique().tolist()[:5]}."
                )

    # Anti-fabrication guard for COMBINED rows
    combined_mask = (mn == 1) & (ma == 1)
    if combined_mask.any():
        if "relationship_provenance" not in df.columns:
            raise ValueError(
                "Fabricated COMBINED rows rejected: COMBINED records require explicit "
                "'relationship_provenance=\"genuine_linked_observation\"'."
            )
        rel_prov = df.loc[combined_mask, "relationship_provenance"].astype(str).str.strip().str.lower()
        if (rel_prov != "genuine_linked_observation").any():
            raise ValueError(
                "Fabricated COMBINED rows rejected: all COMBINED records must have "
                "relationship_provenance='genuine_linked_observation' (never artificially paired)."
            )
        if "source_dataset" in df.columns:
            s_ds = df.loc[combined_mask, "source_dataset"].astype(str).str.lower()
            cross_paired = s_ds.str.contains("fake.csv|true.csv") & s_ds.str.contains("twitter_human_bots")
            if cross_paired.any():
                raise ValueError(
                    "Fabricated COMBINED rows rejected: cross-dataset pairing of unrelated "
                    "news articles and bot dataset accounts is forbidden."
                )

    if require_labels:
        labels = _validate_labels_and_provenance(
            df,
            require_human_annotated=require_human_annotated,
            context="Labeled Real-Evidence Meta-Dataset",
        )
        if labels.nunique() < 2:
            raise ValueError(
                f"Labeled Evidence Meta-Dataset requires at least 2 distinct moderation classes; "
                f"found {sorted(labels.unique().tolist())}."
            )

    return df


def create_annotation_template(output_path: str | None = None) -> pd.DataFrame:
    """Create an empty human-annotation template DataFrame."""
    template_df = pd.DataFrame(columns=list(ANNOTATION_TEMPLATE_COLUMNS))
    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        template_df.to_csv(output_path, index=False)
    return template_df
