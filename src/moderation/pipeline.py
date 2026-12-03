"""
src/moderation/pipeline.py
--------------------------
End-to-End Integration Pipeline connecting:
  - Agent 1: FakeNewsDetector (frozen Naive Bayes + TF-IDF)
  - Agent 2: BotDetector (frozen PyTorch GRU + StandardScaler)
  - Agent 3: MetaSupervisorAgent (Evidence-Aware Logistic Regression + guardrails)
  - Human Review Queue (ReviewQueue)

Supports three Separate-Evidence scenarios when using the Evidence-Aware model:
  1. News Evidence Only    (`text` provided, `account_data=None`)
  2. Account Evidence Only (`text=None`, `account_data` provided)
  3. Combined Evidence     (both `text` and `account_data` provided)

Whenever a modality IS provided, input validation remains strict and refuses
empty text or incomplete/invalid account metadata (never zero-imputing).
"""

from __future__ import annotations

import math
import os
from typing import Any

import pandas as pd

from src.detection.bot_detector import BotDetector
from src.detection.fake_news_detector import FakeNewsDetector
from src.models.logistic_regression import (
    DEFAULT_REAL_EVIDENCE_META_MODEL_PATH,
    MetaLogisticRegression,
    extract_evidence_features,
    extract_meta_features_from_outputs,
)
from src.moderation.human_review import ReviewQueue
from src.moderation.meta_supervisor import MetaSupervisorAgent
from src.moderation.policy import SupervisorPolicy
from src.utils.helpers import resolve_project_path


# Exact raw fields needed to compute all 15 Agent 2 features without silent
# zero-imputation (created_at supplies hour_of_day, day_of_week, and year).
REQUIRED_ACCOUNT_METADATA_FIELDS: tuple[str, ...] = (
    "followers_count",
    "friends_count",
    "statuses_count",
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

_NUMERIC_ACCOUNT_FIELDS: tuple[str, ...] = (
    "followers_count",
    "friends_count",
    "statuses_count",
    "favourites_count",
    "average_tweets_per_day",
    "account_age_days",
)

_BOOLEAN_ACCOUNT_FIELDS: tuple[str, ...] = (
    "default_profile",
    "default_profile_image",
    "geo_enabled",
    "verified",
)


def validate_post_text(text: Any) -> str:
    """Validate that post text is a non-empty string."""
    if not isinstance(text, str):
        raise TypeError(f"Post text must be a str, got {type(text).__name__}.")
    if not text.strip():
        raise ValueError("Post text cannot be empty or whitespace-only.")
    return text


def validate_account_metadata(account_data: Any) -> dict[str, Any]:
    """
    Validate that account_data contains all required raw metadata fields needed
    by Agent 2 without inventing missing values or silently replacing with zeros.
    """
    if not isinstance(account_data, dict):
        raise TypeError(
            f"Account metadata must be a dict, got {type(account_data).__name__}."
        )
    if not account_data:
        raise ValueError("Account metadata dictionary cannot be empty.")

    missing = [
        key for key in REQUIRED_ACCOUNT_METADATA_FIELDS
        if key not in account_data or account_data[key] is None
    ]
    if missing:
        raise ValueError(
            f"Missing required account metadata fields for Agent 2 (refusing to "
            f"invent or zero-impute missing data): {missing}"
        )

    for col in _NUMERIC_ACCOUNT_FIELDS:
        val = account_data[col]
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ValueError(
                f"Account field '{col}' must be numeric, got {type(val).__name__}."
            )
        try:
            fval = float(val)
        except OverflowError as exc:
            raise ValueError(
                f"Account field '{col}' is too large to convert to a finite number."
            ) from exc
        if math.isnan(fval) or math.isinf(fval) or fval < 0.0:
            raise ValueError(
                f"Account field '{col}' must be a finite non-negative number, got {val!r}."
            )

    for col in _BOOLEAN_ACCOUNT_FIELDS:
        val = account_data[col]
        if not isinstance(val, bool) and not (isinstance(val, int) and val in (0, 1)):
            raise ValueError(
                f"Account field '{col}' must be a boolean (or 0/1), got {val!r}."
            )

    created_ts = pd.to_datetime(account_data["created_at"], errors="coerce")
    if pd.isna(created_ts):
        raise ValueError(
            f"Account field 'created_at' is not a valid timestamp: {account_data['created_at']!r}."
        )

    if not isinstance(account_data["description"], str):
        raise ValueError(
            f"Account field 'description' must be a str, got {type(account_data['description']).__name__}."
        )
    if not isinstance(account_data["screen_name"], str) or not account_data["screen_name"].strip():
        raise ValueError("Account field 'screen_name' must be a non-empty str.")

    return account_data


class SocialThreatPipeline:
    """
    End-to-End Social Threat Intelligence pipeline connecting Agent 1, Agent 2,
    Agent 3 (MetaSupervisorAgent), and Human Review Queue.
    """

    def __init__(
        self,
        fake_news_detector: FakeNewsDetector | Any | None = None,
        bot_detector: BotDetector | Any | None = None,
        meta_classifier: MetaLogisticRegression | Any | None = None,
        meta_model_path: str | None = None,
        policy: SupervisorPolicy | None = None,
        meta_confidence_threshold: float = 0.60,
        review_queue: ReviewQueue | None = None,
    ):
        self.fake_news_detector = fake_news_detector or FakeNewsDetector()
        self.bot_detector = bot_detector or BotDetector()
        self.policy = policy or SupervisorPolicy()
        self.review_queue = review_queue if review_queue is not None else ReviewQueue()

        if meta_model_path is None:
            meta_model_path = DEFAULT_REAL_EVIDENCE_META_MODEL_PATH

        self.meta_model_path = resolve_project_path(meta_model_path)

        self.meta_supervisor = MetaSupervisorAgent(
            meta_classifier=meta_classifier,
            model_path=self.meta_model_path,
            policy=self.policy,
            meta_confidence_threshold=meta_confidence_threshold,
            fake_news_detector=self.fake_news_detector,
            bot_detector=self.bot_detector,
        )

    def run(
        self,
        text: str | None = None,
        account_data: dict[str, Any] | None = None,
        case_id: str | None = None,
        enqueue_review: bool = True,
        validate_inputs: bool = True,
    ) -> dict[str, Any]:
        """
        Execute the End-to-End moderation pipeline across Separate or Combined Evidence:
          - Combined Evidence:     `text` and `account_data` both provided
          - News Evidence Only:    `text` provided, `account_data=None`
          - Account Evidence Only: `text=None`, `account_data` provided

        Note: If the loaded `meta_classifier` uses the legacy coupled schema
        (`is_evidence_aware == False`), both `text` and `account_data` are required.
        """
        is_ev_aware = bool(getattr(self.meta_supervisor, "is_evidence_aware", False))

        if not is_ev_aware:
            # Legacy coupled model strictly requires both post text and account metadata
            if validate_inputs:
                validate_post_text(text)
                validate_account_metadata(account_data)
        else:
            if text is None and account_data is None:
                raise ValueError(
                    "Insufficient input: at least one of 'text' (News Evidence) or "
                    "'account_data' (Account Evidence) must be provided."
                )
            if validate_inputs:
                if text is not None:
                    validate_post_text(text)
                if account_data is not None:
                    validate_account_metadata(account_data)

        fn_out = self.fake_news_detector.predict(text) if text is not None else None
        bot_out = self.bot_detector.predict(account_data) if account_data is not None else None

        evidence = extract_evidence_features(fn_out, bot_out)
        meta_features = (
            extract_meta_features_from_outputs(fn_out, bot_out)
            if (fn_out is not None and bot_out is not None)
            else dict(evidence)
        )

        supervisor_out = self.meta_supervisor.evaluate(fn_out, bot_out)

        review_case = (
            self.review_queue.submit(supervisor_out, case_id=case_id)
            if enqueue_review
            else None
        )

        meta_info = supervisor_out["meta_classifier"]
        model_origin = (
            "policy_derived_real_predictions" if is_ev_aware else "human_annotated"
        )

        fake_news_payload = None
        if fn_out is not None:
            fn_scores = fn_out.get("scores", {})
            fake_news_payload = {
                "available": True,
                "prediction": fn_out["prediction"],
                "probability": float(fn_scores.get("fake", evidence["fake_probability"])),
                "confidence": float(fn_out["confidence"]),
                "scores": dict(fn_scores),
                "raw_class": fn_out.get("raw_class"),
            }

        bot_detection_payload = None
        if bot_out is not None:
            bot_scores = bot_out.get("scores", {})
            bot_detection_payload = {
                "available": True,
                "prediction": bot_out["prediction"],
                "probability": float(bot_scores.get("bot", evidence["bot_probability"])),
                "confidence": float(bot_out["confidence"]),
                "scores": dict(bot_scores),
                "raw_class": bot_out.get("raw_class"),
            }

        return {
            "evidence_mode": supervisor_out["evidence_mode"],
            "evidence": evidence,
            "fake_news": fake_news_payload,
            "bot_detection": bot_detection_payload,
            "meta_features": meta_features,
            "moderation": {
                "decision": supervisor_out["decision"],
                "evidence_mode": supervisor_out["evidence_mode"],
                "account_assessment": supervisor_out.get("account_assessment"),
                "confidence": float(meta_info["confidence"]),
                "probabilities": dict(meta_info["probabilities"]),
                "reason": " ".join(supervisor_out["reasons"]),
                "reasons": list(supervisor_out["reasons"]),
                "risk_level": supervisor_out["risk_level"],
                "risk_score": supervisor_out["risk_score"],
                "human_review_required": supervisor_out["human_review_required"],
                "guardrail_applied": meta_info["guardrail_applied"],
                "raw_meta_prediction": meta_info["raw_prediction"],
                "decision_basis": meta_info.get("decision_basis"),
                "probability_basis": meta_info.get("probability_basis"),
                "learned_classes": meta_info.get("learned_classes"),
                "model_origin": model_origin,
            },
            "review_queue": {
                "queued": review_case is not None,
                "case_id": review_case.case_id if review_case is not None else None,
                "status": review_case.status if review_case is not None else None,
            },
            "supervisor_output": supervisor_out,
        }
