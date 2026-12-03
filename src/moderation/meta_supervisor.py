"""
src/moderation/meta_supervisor.py
---------------------------------
Agent 3 moderation integration over frozen Agent 1 and Agent 2 outputs.

Evidence modes (availability is explicit, never a fake 0.0 probability):
  NEWS_ONLY     - Agent 1 only
  ACCOUNT_ONLY  - Agent 2 only
  COMBINED      - both agents evaluated for the same case

Decision basis:
  * NEWS_ONLY / ACCOUNT_ONLY: Logistic Regression (trained on real predictions with
    `policy_derived` labels) followed by deterministic guardrails.
  * COMBINED: if the loaded model was NOT trained on genuinely linked COMBINED
    observations (`trained_on_combined_empirical == False`), the decision is an
    explicit moderation policy applied to CALIBRATED Agent 1 / Agent 2 outputs.
    It is NOT learned from paired empirical examples. Legacy coupled models keep
    their original Logistic Regression behaviour.
"""

from __future__ import annotations

import copy
from typing import Any

from src.models.logistic_regression import (
    DEFAULT_EVIDENCE_META_MODEL_PATH,
    MetaLogisticRegression,
    extract_evidence_features,
)
from src.moderation.decision_engine import (
    SupervisorAgent,
    VALID_BOT_LABELS,
    VALID_FAKE_NEWS_LABELS,
    classify_account_assessment,
)
from src.moderation.policy import SupervisorPolicy


class MetaSupervisorAgent:
    """Logistic-Regression-based supervisor with evidence-aware safety guardrails."""

    def __init__(
        self,
        meta_classifier: MetaLogisticRegression | None = None,
        model_path: str = DEFAULT_EVIDENCE_META_MODEL_PATH,
        policy: SupervisorPolicy | None = None,
        meta_confidence_threshold: float = 0.60,
        fake_news_detector: Any = None,
        bot_detector: Any = None,
    ):
        if not (0.0 < meta_confidence_threshold <= 1.0):
            raise ValueError("meta_confidence_threshold must be in (0.0, 1.0].")

        self.policy = policy or SupervisorPolicy()
        self.meta_confidence_threshold = meta_confidence_threshold
        self._fake_news_detector = fake_news_detector
        self._bot_detector = bot_detector

        if meta_classifier is not None:
            if not getattr(meta_classifier, "is_fitted_", False):
                raise ValueError("Provided MetaLogisticRegression instance is not fitted.")
            self.meta_classifier = meta_classifier
        else:
            self.meta_classifier = MetaLogisticRegression.load(model_path)

        self.is_evidence_aware: bool = bool(
            getattr(self.meta_classifier, "is_evidence_aware", False)
        )
        self._helper = SupervisorAgent(policy=self.policy)

    # ------------------------------------------------------------------
    def _combined_policy_decision(
        self,
        fake_news_output: dict,
        bot_output: dict,
        lr_result: dict,
        fake_pred: str,
        fake_conf: float,
        bot_pred: str,
        bot_conf: float,
    ) -> tuple[str, float, dict[str, float], list[str], dict[str, Any]]:
        """
        Explicit moderation policy for COMBINED mode (used when Component C has
        no paired COMBINED training records).

        Uses ONE consistent probability representation (calibrated Agent 1 &
        Agent 2 probabilities when fitted calibrators are attached, otherwise raw
        probabilities) across threshold gates, class probabilities, confidence,
        and downstream guardrails.
        """
        cal = lr_result.get("calibration") or {}
        news_cal = cal.get("news")
        acc_cal = cal.get("account")

        if news_cal is not None:
            p_fake = float(news_cal["calibrated_threat_probability"])
            note_n = "calibrated"
        else:
            p_fake = float(extract_evidence_features(fake_news_output, None)["fake_probability"])
            note_n = "raw (no calibrator attached)"
        if acc_cal is not None:
            p_bot = float(acc_cal["calibrated_threat_probability"])
            note_a = "calibrated"
        else:
            p_bot = float(extract_evidence_features(None, bot_output)["bot_probability"])
            note_a = "raw (no calibrator attached)"

        c_fake = max(p_fake, 1.0 - p_fake)
        c_bot = max(p_bot, 1.0 - p_bot)
        high = self.policy.high_confidence
        is_fake, is_bot = p_fake >= 0.5, p_bot >= 0.5
        eff_fake_pred = "fake" if is_fake else "real"
        eff_bot_pred = "bot" if is_bot else "human"
        eff_fake_tier = self._helper._confidence_tier(c_fake)
        eff_bot_tier = self._helper._confidence_tier(c_bot)
        polarity_disagreement = (eff_fake_pred != fake_pred) or (eff_bot_pred != bot_pred)
        both_high = (c_fake >= high) and (c_bot >= high)

        basis_label = (
            "calibrated"
            if (news_cal is not None and acc_cal is not None)
            else ("calibrated_partial" if (news_cal is not None or acc_cal is not None) else "raw_uncalibrated")
        )

        reasons = [
            f"COMBINED decision uses an explicit moderation policy on {note_n} news "
            f"(P(fake)={p_fake:.4f}, conf={c_fake:.4f}, tier={eff_fake_tier}) and "
            f"{note_a} account (P(bot)={p_bot:.4f}, conf={c_bot:.4f}, tier={eff_bot_tier}); "
            "it was NOT learned from paired empirical training examples."
        ]

        pol_guardrail = False
        if polarity_disagreement:
            decision = "REVIEW"
            pol_guardrail = True
            reasons.append(
                "Safety guardrail override: raw base-agent prediction and calibrated "
                "probability disagree on class polarity; routing to human review."
            )
        elif not both_high:
            decision = "REVIEW"
            reasons.append(
                f"At least one {basis_label} signal is below the high-confidence "
                f"threshold ({high:.2f}); routing uncertain case to human review."
            )
        elif not is_fake and not is_bot:
            decision = "APPROVE"
            reasons.append("High-confidence REAL content and HUMAN account.")
        elif is_fake and is_bot:
            decision = "RESTRICT"
            reasons.append("High-confidence FAKE content and BOT account (pending human review).")
        else:
            decision = "REVIEW"
            reasons.append("Single threat signal (conflicting evidence); routing to human review.")

        p_both_benign = (1.0 - p_fake) * (1.0 - p_bot)
        p_both_threat = p_fake * p_bot

        if decision in ("APPROVE", "RESTRICT") or (
            decision == "REVIEW" and (is_fake != is_bot) and not polarity_disagreement
        ):
            probs = {
                "APPROVE": round(p_both_benign, 4),
                "RESTRICT": round(p_both_threat, 4),
            }
            probs["REVIEW"] = round(max(0.0, 1.0 - probs["APPROVE"] - probs["RESTRICT"]), 4)
        else:
            # Uncertainty gate or polarity disagreement routed to REVIEW: scale
            # non-authorized joint extreme probabilities strictly < 0.5 so REVIEW
            # holds dominant probability mass and confidence reflects certainty in REVIEW.
            min_c = min(c_fake, c_bot)
            denom = max(high - 0.5, 1e-6)
            readiness = max(0.0, min(1.0, (min_c - 0.5) / denom))
            damp = 0.0 if polarity_disagreement else (0.5 * readiness)
            probs = {
                "APPROVE": round(p_both_benign * damp, 4),
                "RESTRICT": round(p_both_threat * damp, 4),
            }
            probs["REVIEW"] = round(max(0.0, 1.0 - probs["APPROVE"] - probs["RESTRICT"]), 4)

        eff_state = {
            "fake_pred": eff_fake_pred,
            "fake_conf": c_fake,
            "fake_tier": eff_fake_tier,
            "bot_pred": eff_bot_pred,
            "bot_conf": c_bot,
            "bot_tier": eff_bot_tier,
            "probability_basis": basis_label,
            "pol_guardrail": pol_guardrail,
            "polarity_disagreement": polarity_disagreement,
        }
        return decision, probs[decision], probs, reasons, eff_state

    # ------------------------------------------------------------------
    def evaluate(
        self,
        fake_news_output: dict | None = None,
        bot_output: dict | None = None,
    ) -> dict:
        news_avail = fake_news_output is not None
        acc_avail = bot_output is not None

        if not self.is_evidence_aware and (not news_avail or not acc_avail):
            missing = "fake_news" if not news_avail else "bot_detection"
            raise ValueError(
                f"Missing {missing} agent output (legacy coupled meta_classifier "
                "requires both agents; load an evidence-aware model for partial evidence)."
            )

        fake_pred = fake_tier = None
        fake_conf = fake_signal = None
        if news_avail:
            fake_pred, fake_conf, fake_signal = SupervisorAgent._validate_agent_output(
                fake_news_output, agent_name="fake_news",
                valid_labels=VALID_FAKE_NEWS_LABELS, threat_key="fake",
            )
            fake_tier = self._helper._confidence_tier(fake_conf)

        bot_pred = bot_tier = None
        bot_conf = bot_signal = None
        if acc_avail:
            bot_pred, bot_conf, bot_signal = SupervisorAgent._validate_agent_output(
                bot_output, agent_name="bot_detection",
                valid_labels=VALID_BOT_LABELS, threat_key="bot",
            )
            bot_tier = self._helper._confidence_tier(bot_conf)

        evidence = extract_evidence_features(fake_news_output, bot_output)
        account_assessment = classify_account_assessment(bot_pred, bot_tier)
        risk_score = self._helper._compute_evidence_risk_score(fake_signal, bot_signal)
        risk_level = self._helper._classify_risk_level(risk_score)

        if not news_avail and not acc_avail:
            return {
                "agent": "supervisor",
                "decision": "REVIEW",
                "evidence_mode": "NONE",
                "account_assessment": None,
                "evidence": evidence,
                "risk_level": risk_level,
                "risk_score": risk_score,
                "reasons": [
                    "Fake News Agent evidence is unavailable (news_evidence_available=0).",
                    "Bot Detection Agent evidence is unavailable (account_evidence_available=0).",
                    "Safety guardrail override: no evidence available; routing to human review.",
                ],
                "human_review_required": True,
                "meta_classifier": {
                    "model": "LogisticRegression",
                    "raw_prediction": "REVIEW",
                    "confidence": 1.0,
                    "probabilities": {"APPROVE": 0.0, "REVIEW": 1.0, "RESTRICT": 0.0},
                    "guardrail_applied": True,
                    "decision_basis": "insufficient_evidence_guardrail",
                },
                "input_predictions": {"fake_news": None, "bot_detection": None},
            }

        lr_result = self.meta_classifier.predict_from_outputs(fake_news_output, bot_output)
        decision = lr_result["prediction"]
        lr_conf = lr_result["confidence"]
        lr_probs = lr_result["probabilities"]
        raw_prediction = decision
        decision_basis = "learned_logistic_regression"

        reasons: list[str] = []
        reasons.append(
            f"Fake News Agent classified content as '{fake_pred}' "
            f"(confidence={fake_conf:.4f}, tier={fake_tier})."
            if news_avail else
            "Fake News Agent evidence is unavailable (news_evidence_available=0)."
        )
        reasons.append(
            f"Bot Detection Agent classified account as '{bot_pred}' "
            f"(confidence={bot_conf:.4f}, tier={bot_tier}"
            + (f", assessment={account_assessment}" if account_assessment else "") + ")."
            if acc_avail else
            "Bot Detection Agent evidence is unavailable (account_evidence_available=0)."
        )

        guardrail_applied = False
        use_combined_policy = (
            news_avail and acc_avail
            and self.is_evidence_aware
            and not getattr(self.meta_classifier, "trained_on_combined_empirical", False)
        )

        if news_avail and not acc_avail:
            evidence_mode = "NEWS_ONLY"
        elif acc_avail and not news_avail:
            evidence_mode = "ACCOUNT_ONLY"
        else:
            evidence_mode = "COMBINED"

        if use_combined_policy:
            decision, lr_conf, lr_probs, pol_reasons, eff_state = self._combined_policy_decision(
                fake_news_output, bot_output, lr_result,
                fake_pred, fake_conf, bot_pred, bot_conf,
            )
            raw_prediction = decision
            decision_basis = "explicit_policy_on_calibrated_outputs"
            probability_basis = eff_state["probability_basis"]
            guardrail_applied = bool(eff_state["pol_guardrail"])
            chk_fake_pred = eff_state["fake_pred"]
            chk_fake_tier = eff_state["fake_tier"]
            chk_bot_pred = eff_state["bot_pred"]
            chk_bot_tier = eff_state["bot_tier"]
            account_assessment = classify_account_assessment(chk_bot_pred, chk_bot_tier)
            reasons.extend(pol_reasons)
        else:
            probability_basis = "raw_agent_features"
            chk_fake_pred, chk_fake_tier = fake_pred, fake_tier
            chk_bot_pred, chk_bot_tier = bot_pred, bot_tier
            reasons.append(
                f"Logistic Regression Meta-Classifier predicted '{decision}' "
                f"(confidence={lr_conf:.4f}, probabilities={lr_probs})."
            )

        # ---------------- Guardrails ----------------
        if evidence_mode == "NEWS_ONLY":
            if decision == "RESTRICT":
                decision, guardrail_applied = "REVIEW", True
                reasons.append("Safety guardrail override: single-signal news evidence can never "
                               "trigger automatic restriction; routing to human review.")
            if decision == "APPROVE" and chk_fake_pred == "fake":
                decision, guardrail_applied = "REVIEW", True
                reasons.append("Safety guardrail override: news is classified 'fake'; routing to review.")
            if self.policy.review_on_uncertainty and decision == "APPROVE" and chk_fake_tier != "HIGH":
                decision, guardrail_applied = "REVIEW", True
                reasons.append(f"Safety guardrail override: news prediction has {chk_fake_tier.lower()} "
                               f"confidence ({fake_conf:.4f}); routing uncertain content to review.")

        elif evidence_mode == "ACCOUNT_ONLY":
            if decision == "RESTRICT":
                decision, guardrail_applied = "REVIEW", True
                reasons.append("Safety guardrail override: single-signal account evidence can never "
                               "trigger automatic restriction; routing to human review.")
            elif decision == "APPROVE":
                decision, guardrail_applied = "REVIEW", True
                reasons.append("Safety guardrail override: a human-classified account does not verify "
                               "unseen content safety; account-only evidence routes to human review.")

        else:  # COMBINED (all guardrails use the exact same probability basis)
            if use_combined_policy and eff_state["polarity_disagreement"] and decision != "REVIEW":
                decision, guardrail_applied = "REVIEW", True
                reasons.append("Safety guardrail override: raw and calibrated polarity disagree; routing to review.")
            if decision == "APPROVE" and (chk_fake_pred == "fake" or chk_bot_pred == "bot"):
                decision, guardrail_applied = "REVIEW", True
                reasons.append("Safety guardrail override: APPROVE blocked because at least one agent "
                               "detected a threat signal; routing to review.")
            if decision == "RESTRICT" and chk_fake_pred == "real":
                decision, guardrail_applied = "REVIEW", True
                reasons.append("Safety guardrail override: content classified real; bot alone never restricts.")
            elif (decision == "RESTRICT" and self.policy.restrict_requires_both_high
                  and chk_bot_pred == "human"):
                decision, guardrail_applied = "REVIEW", True
                reasons.append("Safety guardrail override: account classified human; routing potential "
                               "misinformation to human review instead of restriction.")
            if (self.policy.review_on_uncertainty and decision in ("APPROVE", "RESTRICT")
                    and (chk_fake_tier != "HIGH" or chk_bot_tier != "HIGH")):
                decision, guardrail_applied = "REVIEW", True
                reasons.append("Safety guardrail override: at least one active signal has medium or low "
                               "confidence; routing uncertain case to human review.")

        if decision != "REVIEW" and lr_conf < self.meta_confidence_threshold:
            decision, guardrail_applied = "REVIEW", True
            reasons.append(f"Safety guardrail override: meta-decision confidence ({lr_conf:.4f}) "
                           f"is below threshold ({self.meta_confidence_threshold:.2f}); routing to review.")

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
            "meta_classifier": {
                "model": "LogisticRegression",
                "raw_prediction": raw_prediction,
                "confidence": lr_conf,
                "probabilities": lr_probs,
                "guardrail_applied": guardrail_applied,
                "decision_basis": decision_basis,
                "probability_basis": probability_basis,
                "learned_classes": lr_result.get("learned_classes"),
                "calibration": lr_result.get("calibration"),
            },
            "input_predictions": {
                "fake_news": copy.deepcopy(fake_news_output) if news_avail else None,
                "bot_detection": copy.deepcopy(bot_output) if acc_avail else None,
            },
        }

    def analyze(self, text: str | None = None, account_data: dict | None = None) -> dict:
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

        return self.evaluate(fn_output, bot_output)
