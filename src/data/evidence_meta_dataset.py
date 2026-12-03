"""
src/data/evidence_meta_dataset.py
---------------------------------
Real-Prediction-Only Meta-Dataset Builder for Agent 3 (Separate Evidence Architecture).

STRICT DATA INTEGRITY GUARANTEES:
  1. ZERO synthetic predictions, ZERO random probability generators, and ZERO
     fabricated pairings between news articles and user accounts.
  2. NEWS_ONLY records (`news_evidence_available=1, account_evidence_available=0`):
     Extracted strictly by running the untouched frozen `FakeNewsDetector` on real
     cleaned articles from `Data/raw/fake_news/Fake.csv` and `True.csv`.
     - Because Agent 1's original training split / random_state was not recorded in Git,
       every NEWS_ONLY record explicitly stamps `upstream_split_provenance='unknown'`
       (potential overlap with Agent 1's 35,246 training samples).
  3. ACCOUNT_ONLY records (`news_evidence_available=0, account_evidence_available=1`):
     Extracted strictly by running the untouched frozen `BotDetector` on the verified
     `5,616` held-out test records of `twitter_human_bots_dataset-1.csv`
     (`upstream_split_provenance='verified_heldout_test'`).
  4. COMBINED records (`news_evidence_available=1, account_evidence_available=1`):
     `0` records are created unless a genuinely linked single-case dataset is explicitly
     provided with `relationship_provenance='genuine_linked_observation'`.
  5. Moderation labels (`APPROVE`, `REVIEW`, `RESTRICT`) are explicitly stamped
     `label_source='policy_derived'` and must never be described as human moderation
     ground truth.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.data.loader import load_bot_dataset, resolve_bot_dataset_path
from src.data.meta_dataset import validate_real_evidence_meta_dataset
from src.data.preprocessing import preprocess
from src.detection.bot_detector import BotDetector
from src.detection.fake_news_detector import FakeNewsDetector
from src.moderation.policy import HIGH_CONFIDENCE
from src.utils.helpers import resolve_project_path


REAL_EVIDENCE_DATASET_DEFAULT_PATH = "Data/processed/meta_dataset_real_evidence.csv"
FAKE_NEWS_RAW_DEFAULT_PATH = "Data/raw/fake_news/Fake.csv"
TRUE_NEWS_RAW_DEFAULT_PATH = "Data/raw/fake_news/True.csv"
REAL_EVIDENCE_POLICY_VERSION = "real_evidence_policy_v1"


def normalize_article_text(text: Any) -> str:
    """
    Produce a deterministic normalized key for news-article duplicate detection:
      - Coerce missing/NaN values to ''
      - Strip leading/trailing whitespace
      - Collapse repeated whitespace to single spaces
      - Apply Unicode casefold() for consistent case normalization
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    collapsed = re.sub(r"\s+", " ", str(text).strip())
    return collapsed.casefold()


def compute_text_group_id(normalized_text: str) -> str:
    """Return a stable SHA-256 prefix group identifier for a normalized article text."""
    digest = hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()[:16]
    return f"txt_{digest}"


def derive_policy_moderation_label(
    *,
    news_evidence_available: int,
    account_evidence_available: int,
    fake_probability: float | None = None,
    fake_news_confidence: float | None = None,
    bot_probability: float | None = None,
    bot_confidence: float | None = None,
    high_confidence_threshold: float = HIGH_CONFIDENCE,
) -> str:
    """
    Assign explicit `policy_derived` moderation labels (NOT human ground truth)
    strictly from evidence features available at inference time.

    Base-model ground-truth labels (`Fake`/`Real`, `Bot`/`Human`) are NEVER read
    or used here; ground truth is stored separately for Agent 1/Agent 2 evaluation
    and probability calibration.

    Policy rules:
      - ACCOUNT_ONLY (`news=0, account=1`):
          Always 'REVIEW' (identifying an account as HUMAN does not verify unseen
          content safety; BOT alone never auto-restricts).
      - NEWS_ONLY (`news=1, account=0`):
          'APPROVE' only when content is predicted 'real' (`p_fake < 0.50`) at high
          confidence (`>= 0.85`). Otherwise 'REVIEW' (never 'RESTRICT' from
          single-signal news evidence).
      - COMBINED (`news=1, account=1` — only for genuine linked cases):
          * High-confidence REAL + HUMAN -> 'APPROVE'
          * High-confidence FAKE + BOT   -> 'RESTRICT'
          * Single threat or uncertain   -> 'REVIEW'
    """
    mn = int(news_evidence_available)
    ma = int(account_evidence_available)

    if mn == 0 and ma == 0:
        return "REVIEW"

    if mn == 0 and ma == 1:
        return "REVIEW"

    if mn == 1 and ma == 0:
        if fake_probability is None or fake_news_confidence is None:
            raise ValueError("NEWS_ONLY row requires fake_probability and fake_news_confidence.")
        is_pred_real = float(fake_probability) < 0.50
        is_high_conf = float(fake_news_confidence) >= high_confidence_threshold
        if is_pred_real and is_high_conf:
            return "APPROVE"
        return "REVIEW"

    # Genuine COMBINED case (mn == 1 and ma == 1)
    if (
        fake_probability is None
        or fake_news_confidence is None
        or bot_probability is None
        or bot_confidence is None
    ):
        raise ValueError("COMBINED row requires both news and account probabilities/confidences.")

    cf = float(fake_news_confidence)
    cb = float(bot_confidence)
    if cf < high_confidence_threshold or cb < high_confidence_threshold:
        return "REVIEW"

    is_fake = float(fake_probability) >= 0.50
    is_bot = float(bot_probability) >= 0.50
    if not is_fake and not is_bot:
        return "APPROVE"

    if is_fake and is_bot:
        return "RESTRICT"

    return "REVIEW"


def load_cleaned_agent1_news_dataframe(
    fake_csv_path: str = FAKE_NEWS_RAW_DEFAULT_PATH,
    true_csv_path: str = TRUE_NEWS_RAW_DEFAULT_PATH,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """
    Load `Fake.csv` and `True.csv`, remove empty/whitespace-only `text` rows,
    compute a stable normalized article-text key (`normalized_text_key` and
    `text_group_id`), deduplicate across normalized article text before sampling,
    and preserve exact source file + original row index provenance.
    """
    resolved_fake = resolve_project_path(fake_csv_path)
    resolved_true = resolve_project_path(true_csv_path)
    if not os.path.exists(resolved_fake):
        raise FileNotFoundError(f"Agent 1 Fake news dataset not found at '{fake_csv_path}'.")
    if not os.path.exists(resolved_true):
        raise FileNotFoundError(f"Agent 1 True news dataset not found at '{true_csv_path}'.")

    fake_raw = pd.read_csv(resolved_fake).copy()
    true_raw = pd.read_csv(resolved_true).copy()

    raw_fake_len = len(fake_raw)
    raw_true_len = len(true_raw)

    fake_raw["orig_row_idx"] = fake_raw.index
    fake_raw["source_file"] = "Data/raw/fake_news/Fake.csv"
    fake_raw["base_ground_truth"] = "fake"
    fake_raw["binary_label"] = 0

    true_raw["orig_row_idx"] = true_raw.index
    true_raw["source_file"] = "Data/raw/fake_news/True.csv"
    true_raw["base_ground_truth"] = "real"
    true_raw["binary_label"] = 1

    combined = pd.concat([fake_raw, true_raw], ignore_index=True)
    combined["normalized_text_key"] = combined["text"].map(normalize_article_text)

    non_empty_mask = combined["normalized_text_key"] != ""
    non_empty = combined.loc[non_empty_mask].copy()
    non_empty_len = len(non_empty)

    cleaned = non_empty.drop_duplicates(subset=["normalized_text_key"], keep="first").reset_index(drop=True)
    cleaned["text_group_id"] = cleaned["normalized_text_key"].map(compute_text_group_id)

    stats = {
        "raw_fake_rows": raw_fake_len,
        "raw_true_rows": raw_true_len,
        "raw_total_rows": raw_fake_len + raw_true_len,
        "non_empty_rows": non_empty_len,
        "duplicate_normalized_text_removed": non_empty_len - len(cleaned),
        "cleaned_total_rows": len(cleaned),
        "cleaned_fake_rows": int((cleaned["binary_label"] == 0).sum()),
        "cleaned_real_rows": int((cleaned["binary_label"] == 1).sum()),
    }
    return cleaned, stats


def extract_real_agent1_news_records(
    fake_csv_path: str = FAKE_NEWS_RAW_DEFAULT_PATH,
    true_csv_path: str = TRUE_NEWS_RAW_DEFAULT_PATH,
    max_records: int | None = 8812,
    sample_seed: int = 101,
    fake_news_detector: FakeNewsDetector | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Run frozen Agent 1 (`FakeNewsDetector`) on real cleaned news articles from
    `Fake.csv` and `True.csv`.

    IMPORTANT LIMITATION:
    Because Agent 1's original training split and `random_state` cannot be recovered,
    `upstream_split_provenance` is explicitly recorded as `'unknown'` (never claimed
    as strictly unseen). Articles are deduplicated on normalized text (`38,637` unique
    articles from `44,267` non-empty rows). If `max_records` is specified (default
    `8,812`), draws a deterministic class-stratified subset of unique normalized
    articles; if `max_records=None`, extracts predictions across all unique cleaned
    articles.
    """
    cleaned_df, stats = load_cleaned_agent1_news_dataframe(
        fake_csv_path=fake_csv_path,
        true_csv_path=true_csv_path,
    )

    if max_records is not None and max_records < len(cleaned_df):
        sampled_df, _ = train_test_split(
            cleaned_df,
            train_size=max_records,
            random_state=sample_seed,
            stratify=cleaned_df["binary_label"].to_numpy(),
        )
        eval_df = sampled_df.reset_index(drop=True)
    else:
        eval_df = cleaned_df

    detector = fake_news_detector or FakeNewsDetector()
    texts = eval_df["text"].astype(str).tolist()
    outputs = detector.predict_batch(texts)

    records: list[dict[str, Any]] = []
    for idx, out in enumerate(outputs):
        row = eval_df.iloc[idx]
        p_fake = round(float(out["scores"]["fake"]), 6)
        c_fake = round(float(max(out["confidence"], max(p_fake, 1.0 - p_fake))), 6)
        gt = str(row["base_ground_truth"])
        mod_label = derive_policy_moderation_label(
            news_evidence_available=1,
            account_evidence_available=0,
            fake_probability=p_fake,
            fake_news_confidence=c_fake,
        )
        records.append({
            "case_id": f"REAL-NEWS-{idx + 1:05d}",
            "evidence_mode": "NEWS_ONLY",
            "fake_probability": p_fake,
            "fake_news_confidence": c_fake,
            "bot_probability": np.nan,
            "bot_confidence": np.nan,
            "news_evidence_available": 1,
            "account_evidence_available": 0,
            "fake_news_prediction": out["prediction"],
            "bot_prediction": "unavailable",
            "base_ground_truth": gt,
            "base_binary_threat": int(row["binary_label"] == 0),  # 1 = fake (threat), 0 = real
            "source_dataset": str(row["source_file"]),
            "source_record_id": f"{os.path.basename(str(row['source_file']))}:row_{int(row['orig_row_idx'])}",
            "text_group_id": str(row["text_group_id"]),
            "upstream_split_provenance": "unknown",
            "relationship_provenance": "single_modality_news",
            "feature_origin": "real_agent1_model_output",
            "moderation_label": mod_label,
            "label_source": "policy_derived",
            "annotator_id": REAL_EVIDENCE_POLICY_VERSION,
            "is_synthetic": False,
            "data_origin": "real_model_output",
        })

    stats["extracted_news_records"] = len(records)
    return records, stats


def extract_real_agent2_heldout_records(
    bot_csv_path: str | None = None,
    bot_detector: BotDetector | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Run frozen Agent 2 (`BotDetector`) strictly on the verified 5,616 held-out test
    records of `twitter_human_bots_dataset-1.csv` (`test_size=0.15, random_state=42,
    stratify=y_raw`, matching `train_bot_rnn.py` verbatim).
    """
    resolved_bot = resolve_bot_dataset_path(bot_csv_path)
    raw_df = load_bot_dataset(resolved_bot)
    proc_df = preprocess(raw_df)
    y_raw = proc_df["bot_label"].astype(int).to_numpy()
    all_idx = np.arange(len(proc_df))

    train_val_idx, test_idx = train_test_split(
        all_idx,
        test_size=0.15,
        random_state=42,
        stratify=y_raw,
    )
    heldout_df = proc_df.iloc[test_idx].reset_index(drop=True)

    detector = bot_detector or BotDetector()
    outputs = detector.predict_batch(heldout_df)

    records: list[dict[str, Any]] = []
    for idx, out in enumerate(outputs):
        row = heldout_df.iloc[idx]
        p_bot = round(float(out["scores"]["bot"]), 6)
        c_bot = round(float(max(out["confidence"], max(p_bot, 1.0 - p_bot))), 6)
        gt_int = int(row["bot_label"])
        gt_str = "bot" if gt_int == 1 else "human"
        acc_id = str(row["id"]) if "id" in heldout_df.columns else f"idx_{int(test_idx[idx])}"

        mod_label = derive_policy_moderation_label(
            news_evidence_available=0,
            account_evidence_available=1,
            bot_probability=p_bot,
            bot_confidence=c_bot,
        )
        records.append({
            "case_id": f"REAL-ACC-{idx + 1:05d}",
            "evidence_mode": "ACCOUNT_ONLY",
            "fake_probability": np.nan,
            "fake_news_confidence": np.nan,
            "bot_probability": p_bot,
            "bot_confidence": c_bot,
            "news_evidence_available": 0,
            "account_evidence_available": 1,
            "fake_news_prediction": "unavailable",
            "bot_prediction": out["prediction"],
            "base_ground_truth": gt_str,
            "base_binary_threat": gt_int,  # 1 = bot (threat), 0 = human
            "source_dataset": resolved_bot.name,
            "source_record_id": f"{resolved_bot.name}:id_{acc_id}",
            "text_group_id": np.nan,
            "upstream_split_provenance": "verified_heldout_test",
            "relationship_provenance": "single_modality_account",
            "feature_origin": "real_agent2_heldout_output",
            "moderation_label": mod_label,
            "label_source": "policy_derived",
            "annotator_id": REAL_EVIDENCE_POLICY_VERSION,
            "is_synthetic": False,
            "data_origin": "real_model_output",
        })

    stats = {
        "total_bot_dataset_rows": len(proc_df),
        "excluded_train_val_rows": len(train_val_idx),
        "verified_heldout_test_rows": len(heldout_df),
        "heldout_human_rows": int((heldout_df["bot_label"] == 0).sum()),
        "heldout_bot_rows": int((heldout_df["bot_label"] == 1).sum()),
        "extracted_account_records": len(records),
    }
    return records, stats


def build_real_evidence_meta_dataset(
    fake_csv_path: str = FAKE_NEWS_RAW_DEFAULT_PATH,
    true_csv_path: str = TRUE_NEWS_RAW_DEFAULT_PATH,
    bot_csv_path: str | None = None,
    max_news_records: int | None = 8812,
    news_sample_seed: int = 101,
    fake_news_detector: FakeNewsDetector | None = None,
    bot_detector: BotDetector | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Build the complete Real-Prediction Agent 3 Meta-Dataset from frozen Agent 1
    (`NEWS_ONLY`) and frozen Agent 2 (`ACCOUNT_ONLY`) predictions.

    No synthetic probabilities and no fabricated COMBINED records are generated.
    """
    news_records, news_stats = extract_real_agent1_news_records(
        fake_csv_path=fake_csv_path,
        true_csv_path=true_csv_path,
        max_records=max_news_records,
        sample_seed=news_sample_seed,
        fake_news_detector=fake_news_detector,
    )
    acc_records, acc_stats = extract_real_agent2_heldout_records(
        bot_csv_path=bot_csv_path,
        bot_detector=bot_detector,
    )

    df = pd.DataFrame(news_records + acc_records)
    validate_real_evidence_meta_dataset(
        df,
        require_labels=True,
        require_human_annotated=False,
        reject_synthetic_predictions=True,
    )

    summary = {
        "total_records": len(df),
        "news_stats": news_stats,
        "account_stats": acc_stats,
        "combined_records": 0,
        "evidence_mode_counts": df["evidence_mode"].value_counts().to_dict(),
        "moderation_label_counts": df["moderation_label"].value_counts().to_dict(),
        "upstream_split_provenance_counts": df["upstream_split_provenance"].value_counts().to_dict(),
    }
    return df, summary


def save_real_evidence_meta_dataset(
    output_path: str = REAL_EVIDENCE_DATASET_DEFAULT_PATH,
    fake_csv_path: str = FAKE_NEWS_RAW_DEFAULT_PATH,
    true_csv_path: str = TRUE_NEWS_RAW_DEFAULT_PATH,
    bot_csv_path: str | None = None,
    max_news_records: int | None = 8812,
    news_sample_seed: int = 101,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Extract and persist the Real-Prediction Meta-Dataset CSV to a separate file."""
    resolved_out = resolve_project_path(output_path)
    df, summary = build_real_evidence_meta_dataset(
        fake_csv_path=fake_csv_path,
        true_csv_path=true_csv_path,
        bot_csv_path=bot_csv_path,
        max_news_records=max_news_records,
        news_sample_seed=news_sample_seed,
    )
    os.makedirs(os.path.dirname(resolved_out) or ".", exist_ok=True)
    df.to_csv(resolved_out, index=False)
    return df, summary


if __name__ == "__main__":
    saved_df, info = save_real_evidence_meta_dataset()
    print(f"[REAL PREDICTIONS ONLY] Saved {len(saved_df)} rows to '{REAL_EVIDENCE_DATASET_DEFAULT_PATH}'.")
    print("  Evidence modes :", info["evidence_mode_counts"])
    print("  Policy labels  :", info["moderation_label_counts"])
    print("  Split lineage  :", info["upstream_split_provenance_counts"])
