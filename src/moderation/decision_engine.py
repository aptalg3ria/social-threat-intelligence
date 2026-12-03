"""
src/moderation/decision_engine.py
---------------------------------
Agent 3 — Rule-Based Supervisor & Decision Engine (Baseline).

Supports both Combined Evidence and Separate Evidence modes:
  - Combined (News + Account):
      * REAL + HUMAN (high conf) -> APPROVE
      * REAL + BOT               -> REVIEW
      * FAKE + HUMAN             -> REVIEW
      * FAKE + BOT (high conf)   -> RESTRICT (temporary, pending human review)
      * Any uncertain signal     -> REVIEW
  - News-Only (Agent 1 available, Agent 2 unavailable):
      * REAL (high conf)         -> APPROVE
      * FAKE or uncertain        -> REVIEW (never RESTRICT on single signal)
  - Account-Only (Agent 2 available, Agent 1 unavailable):
      * HUMAN / BOT / uncertain  -> REVIEW (account identity alone cannot prove
        unseen content is safe, and bot alone never auto-restricts; exposes
        `account_assessment` separately).
"""

from __future__ import annotations

import copy
import math
from typing import Any

from src.models.logistic_regression import extract_evidence_features
from src.moderation.policy import SupervisorPolicy


VALID_FAKE_NEWS_LABELS = ("fake", "real")
VALID_BOT_LABELS = ("bot", "human")
VALID_DECISIONS = ("APPROVE", "REVIEW", "RESTRICT")
VALID_RISK_LEVELS = ("LOW", "MEDIUM", "HIGH")


def classify_account_assessment(bot_pred: str | None, bot_tier: str | None) -> str | None:
    """Return a descriptive standalone account assessment when Agent 2 ran."""
    if bot_pred is None or bot_tier is None:
        return None
    if bot_tier != "HIGH":
        return "UNCERTAIN_ACCOUNT"
    if bot_pred == "human":
        return "LIKELY_HUMAN"
    return "SUSPICIOUS_BOT"


class SupervisorAgent:
    """
    Coordinates Agent 1 (Fake News) and Agent 2 (Bot Detection) outputs to
    produce a transparent risk score, moderation decision, structured reasons,
    and human-review requirement flag.
    """

    def __init__(
        self,
        policy: SupervisorPolicy | None = None,
        fake_news_detector: Any = None,
        bot_detector: Any = None,
    ):
        self.policy = policy or SupervisorPolicy()
        self._fake_news_detector = fake_news_detector
        self._bot_detector = bot_detector

    @staticmethod
    def _validate_agent_output(
        output: Any,
        agent_name: str,
        valid_labels: tuple[str, ...],
        threat_key: str,
    ) -> tuple[str, float, float]:
        """
        Validate a single agent's output dictionary and return:
        (normalized_prediction_label, confidence, independent_threat_signal).
        """
        if output is None:
            raise ValueError(f"Missing {agent_name} agent output.")
        if not isinstance(output, dict):
            raise TypeError(
                f"{agent_name} output must be a dict, got {type(output).__name__}."
            )

        raw_pred = output.get("prediction")
        if not isinstance(raw_pred, str) or raw_pred.strip().lower() not in valid_labels:
            raise ValueError(
                f"Invalid {agent_name} prediction label: {raw_pred!r}. "
                f"Expected one of {valid_labels}."
            )
        prediction = raw_pred.strip().lower()

        if "confidence" not in output or output["confidence"] is None:
            raise ValueError(f"Missing 'confidence' value in {agent_name} output.")

        conf = output["confidence"]
        if isinstance(conf, bool) or not isinstance(conf, (int, float)):
            raise ValueError(
                f"Invalid 'confidence' type in {agent_name} output: {type(conf).__name__}."
            )
        conf = float(conf)
        if math.isnan(conf) or math.isinf(conf) or not (0.0 <= conf <= 1.0):
            raise ValueError(
                f"Invalid 'confidence' in {agent_name} output: {conf}. "
                "Expected a finite float in [0.0, 1.0]."
            )

        scores = output.get("scores")
        if (
            isinstance(scores, dict)
            and threat_key in scores
            and scores[threat_key] is not None
            and not isinstance(scores[threat_key], bool)
            and isinstance(scores[threat_key], (int, float))
        ):
            threat_signal = float(scores[threat_key])
            if math.isnan(threat_signal) or math.isinf(threat_signal) or not (0.0 <= threat_signal <= 1.0):
                raise ValueError(
                    f"Invalid scores['{threat_key}'] in {agent_name} output: {threat_signal}."
                )
        else:
            threat_signal = conf if prediction == threat_key else (1.0 - conf)

        return prediction, conf, threat_signal

    def _confidence_tier(self, confidence: float) -> str:
        """Map a [0.0, 1.0] confidence score to HIGH, MEDIUM, or LOW."""
        if confidence >= self.policy.high_confidence:
            return "HIGH"
        if confidence >= self.policy.medium_confidence:
            return "MEDIUM"
        return "LOW"

    def _compute_risk_score(self, fake_signal: float, bot_signal: float) -> float:
        """Compute bounded heuristic risk score in [0.0, 100.0] when both signals exist."""
        w_fake, w_bot = self.policy.normalized_weights
        score = 100.0 * (w_fake * fake_signal + w_bot * bot_signal)
        return round(min(100.0, max(0.0, score)), 2)

    def _compute_evidence_risk_score(
        self,
        fake_signal: float | None,
        bot_signal: float | None,
    ) -> float:
        """
        Compute bounded heuristic risk score across available evidence only,
        renormalizing active weights so missing evidence is never treated as 0.0.
        """
        if fake_signal is not None and bot_signal is not None:
            return self._compute_risk_score(fake_signal, bot_signal)
        if fake_signal is not None:
            return round(min(100.0, max(0.0, 100.0 * fake_signal)), 2)
        if bot_signal is not None:
            return round(min(100.0, max(0.0, 100.0 * bot_signal)), 2)
        return 0.0

    def _classify_risk_level(self, risk_score: float) -> str:
        """Map risk_score (0-100) to LOW, MEDIUM, or HIGH."""
        if risk_score >= self.policy.high_risk_threshold:
            return "HIGH"
        if risk_score >= self.policy.medium_risk_threshold:
            return "MEDIUM"
        return "LOW"

    def evaluate(
        self,
        fake_news_output: dict | None,
        bot_output: dict | None,
        *,
        allow_partial_evidence: bool = False,
    ) -> dict:
        """
        Analyze outputs from Agent 1 and/or Agent 2 and return a structured
        moderation decision.

        When `allow_partial_evidence=False` (legacy default), both dicts are
        required. Use `evaluate_evidence(...)` or `allow_partial_evidence=True`
        for News-Only or Account-Only scenarios.
        """
        if not allow_partial_evidence:
            if fake_news_output is None:
                raise ValueError("Missing fake_news agent output.")
            if bot_output is None:
                raise ValueError("Missing bot_detection agent output.")

        fake_pred = fake_tier = None
        fake_conf = fake_signal = None
        if fake_news_output is not None:
            fake_pred, fake_conf, fake_signal = self._validate_agent_output(
                fake_news_output,
                agent_name="fake_news",
                valid_labels=VALID_FAKE_NEWS_LABELS,
                threat_key="fake",
            )
            fake_tier = self._confidence_tier(fake_conf)

        bot_pred = bot_tier = None
        bot_conf = bot_signal = None
        if bot_output is not None:
            bot_pred, bot_conf, bot_signal = self._validate_agent_output(
                bot_output,
                agent_name="bot_detection",
                valid_labels=VALID_BOT_LABELS,
                threat_key="bot",
            )
            bot_tier = self._confidence_tier(bot_conf)

        evidence = extract_evidence_features(fake_news_output, bot_output)
        news_avail = evidence["news_evidence_available"] == 1
        acc_avail = evidence["account_evidence_available"] == 1
        account_assessment = classify_account_assessment(bot_pred, bot_tier)

        risk_score = self._compute_evidence_risk_score(fake_signal, bot_signal)
        risk_level = self._classify_risk_level(risk_score)
        reasons: list[str] = []

        # Case A: Insufficient evidence (neither agent available)
        if not news_avail and not acc_avail:
            evidence_mode = "NONE"
            decision = "REVIEW"
            reasons.extend([
                "Fake News Agent evidence is unavailable (news_evidence_available=0).",
                "Bot Detection Agent evidence is unavailable (account_evidence_available=0).",
                "Insufficient evidence to approve or restrict; routing case to human review.",
            ])

        # Case B: News Evidence Only (Agent 1 available, Agent 2 unavailable)
        elif news_avail and not acc_avail:
            evidence_mode = "NEWS_ONLY"
            reasons.append(
                f"Fake News Agent classified content as '{fake_pred}' "
                f"(confidence={fake_conf:.4f}, tier={fake_tier})."
            )
            reasons.append(
                "Bot Detection Agent evidence is unavailable (account_evidence_available=0); "
                "evaluating news content independently without assuming account safety or bot status."
            )
            if self.policy.review_on_uncertainty and fake_tier != "HIGH":
                decision = "REVIEW"
                reasons.append(
                    f"Uncertain news prediction ({fake_tier.lower()} confidence {fake_conf:.4f}); "
                    "routing to human review."
                )
            elif fake_pred == "real":
                decision = "APPROVE"
                reasons.append(
                    "News content is classified as real with high confidence; "
                    "approving based on standalone content evaluation."
                )
            else:
                decision = "REVIEW"
                reasons.append(
                    "Potential fake news detected from news-only evidence; "
                    "routing to human review (single-signal evidence never auto-restricts)."
                )

        # Case C: Account Evidence Only (Agent 2 available, Agent 1 unavailable)
        elif acc_avail and not news_avail:
            evidence_mode = "ACCOUNT_ONLY"
            reasons.append(
                "Fake News Agent evidence is unavailable (news_evidence_available=0); "
                "content safety has not been evaluated."
            )
            reasons.append(
                f"Bot Detection Agent classified account as '{bot_pred}' "
                f"(confidence={bot_conf:.4f}, tier={bot_tier}, assessment={account_assessment})."
            )
            decision = "REVIEW"
            if bot_tier != "HIGH":
                reasons.append(
                    f"Account prediction has {bot_tier.lower()} confidence ({bot_conf:.4f}) "
                    "and post content is unavailable; routing to human review."
                )
            elif bot_pred == "human":
                reasons.append(
                    "Account appears human-operated, but account evidence alone cannot verify "
                    "unseen content safety; routing to human review rather than auto-approving."
                )
            else:
                reasons.append(
                    "Account exhibits automated bot behavior; single-signal account evidence "
                    "never triggers automatic restriction, routing to human review."
                )

        # Case D: Combined Evidence (both Agent 1 and Agent 2 available)
        else:
            evidence_mode = "COMBINED"
            reasons.extend([
                f"Fake News Agent classified content as '{fake_pred}' "
                f"(confidence={fake_conf:.4f}, tier={fake_tier}).",
                f"Bot Detection Agent classified account as '{bot_pred}' "
                f"(confidence={bot_conf:.4f}, tier={bot_tier}).",
            ])

            uncertain_agents = []
            if fake_tier != "HIGH":
                uncertain_agents.append(f"fake_news ({fake_tier.lower()} confidence {fake_conf:.4f})")
            if bot_tier != "HIGH":
                uncertain_agents.append(f"bot_detection ({bot_tier.lower()} confidence {bot_conf:.4f})")

            if uncertain_agents and self.policy.review_on_uncertainty:
                decision = "REVIEW"
                reasons.append(
                    "Uncertain prediction(s) detected for "
                    + " and ".join(uncertain_agents)
                    + "; routing to human review instead of automated approval or restriction."
                )
                if fake_pred == "fake" or bot_pred == "bot":
                    reasons.append(
                        "At least one threat signal is present alongside uncertainty; "
                        "manual verification is required."
                    )
            elif fake_pred == "real" and bot_pred == "human":
                decision = "APPROVE"
                reasons.append(
                    "Content is classified as real news and account as human, both with high confidence."
                )
            elif fake_pred == "fake" and bot_pred == "human":
                decision = "REVIEW"
                reasons.append(
                    "Potential misinformation published by an account classified as human; "
                    "requires human review."
                )
            elif fake_pred == "real" and bot_pred == "bot":
                decision = "REVIEW"
                reasons.append(
                    "Account is classified as a bot, but content is classified as real news; "
                    "bot classification alone never triggers automatic restriction."
                )
            elif fake_pred == "fake" and bot_pred == "bot":
                if (not self.policy.restrict_requires_both_high) or (
                    fake_tier == "HIGH" and bot_tier == "HIGH"
                ):
                    decision = "RESTRICT"
                    reasons.append(
                        "Both fake news and bot activity detected with high confidence; "
                        "applying temporary restriction / reduced distribution pending review."
                    )
                else:
                    decision = "REVIEW"
                    reasons.append(
                        "Both threat signals present without dual high confidence; routing to review."
                    )
            else:
                decision = "REVIEW"
                reasons.append("Fallback routing to human review.")

        if decision == "APPROVE":
            human_review_required = False
        elif decision == "RESTRICT":
            human_review_required = self.policy.require_human_review_on_restrict
        else:
            human_review_required = True

        return {
            "agent": "supervisor",
            "decision": decision,
            "evidence_mode": evidence_mode,
            "account_assessment": account_assessment,
            "evidence": evidence,
            "risk_level": risk_level,
            "risk_score": risk_score,
            "reasons": reasons,
            "human_review_required": human_review_required,
            "input_predictions": {
                "fake_news": copy.deepcopy(fake_news_output) if fake_news_output is not None else None,
                "bot_detection": copy.deepcopy(bot_output) if bot_output is not None else None,
            },
        }

    def evaluate_evidence(
        self,
        fake_news_output: dict | None = None,
        bot_output: dict | None = None,
    ) -> dict:
        """Evaluate News-Only, Account-Only, or Combined evidence under the Rule-Based policy."""
        return self.evaluate(
            fake_news_output,
            bot_output,
            allow_partial_evidence=True,
        )

    def analyze(
        self,
        text: str | None = None,
        account_data: dict | None = None,
    ) -> dict:
        """
        End-to-end convenience method: run Agent 1 on text (when provided) and/or
        Agent 2 on account_data (when provided), then evaluate via SupervisorAgent.
        """
        fn_output = None
        if text is not None:
            if self._fake_news_detector is None:
                from src.detection.fake_news_detector import FakeNewsDetector
                self._fake_news_detector = FakeNewsDetector()
            fn_output = self._fake_news_detector.predict(text)

        bot_output = None
        if account_data is not None:
            if self._bot_detector is None:
                from src.detection.bot_detector import BotDetector
                self._bot_detector = BotDetector()
            bot_output = self._bot_detector.predict(account_data)

        allow_partial = (text is None) or (account_data is None)
        return self.evaluate(
            fn_output,
            bot_output,
            allow_partial_evidence=allow_partial,
        )


def evaluate_threat(
    fake_news_output: dict | None = None,
    bot_output: dict | None = None,
    policy: SupervisorPolicy | None = None,
    allow_partial_evidence: bool = False,
) -> dict:
    """Functional helper to run SupervisorAgent.evaluate() in one call."""
    return SupervisorAgent(policy=policy).evaluate(
        fake_news_output,
        bot_output,
        allow_partial_evidence=allow_partial_evidence,
    )
