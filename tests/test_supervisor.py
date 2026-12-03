"""
tests/test_supervisor.py
------------------------
Unit and integration tests for Agent 3 (Supervisor & Decision Engine).

Unit tests use mocked agent outputs and require no training datasets.
Integration tests invoke the real Agent 1 (FakeNewsDetector) and
Agent 2 (BotDetector) models end-to-end.

Run with:
  pytest tests/test_supervisor.py -v
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest

from src.moderation import (
    DEFAULT_REAL_EVIDENCE_META_MODEL_PATH,
    HIGH_CONFIDENCE,
    MEDIUM_CONFIDENCE,
    MetaSupervisorAgent,
    ReviewQueue,
    SupervisorAgent,
    SupervisorPolicy,
    VALID_DECISIONS,
    VALID_RISK_LEVELS,
    evaluate_threat,
)


# ---------------------------------------------------------------------------
# Helpers for building mocked Agent 1 & Agent 2 outputs
# ---------------------------------------------------------------------------

def make_fake_news_output(prediction: str, confidence: float) -> dict:
    p_fake = confidence if prediction == "fake" else round(1.0 - confidence, 4)
    p_real = confidence if prediction == "real" else round(1.0 - confidence, 4)
    return {
        "agent": "fake_news",
        "prediction": prediction,
        "confidence": confidence,
        "scores": {"fake": p_fake, "real": p_real},
        "raw_class": 0 if prediction == "fake" else 1,
    }


def make_bot_output(prediction: str, confidence: float) -> dict:
    p_bot = confidence if prediction == "bot" else round(1.0 - confidence, 4)
    p_human = confidence if prediction == "human" else round(1.0 - confidence, 4)
    return {
        "agent": "bot_detection",
        "prediction": prediction,
        "confidence": confidence,
        "scores": {"human": p_human, "bot": p_bot},
        "raw_class": 1 if prediction == "bot" else 0,
        "bot_score": p_bot,
        "bot_class": 1 if prediction == "bot" else 0,
        "bot_label": prediction.upper(),
    }


SUPERVISOR_KEYS = {
    "agent",
    "decision",
    "risk_level",
    "risk_score",
    "reasons",
    "human_review_required",
    "input_predictions",
}


def assert_supervisor_schema(result: dict) -> None:
    assert isinstance(result, dict)
    assert SUPERVISOR_KEYS.issubset(result.keys())
    assert result["agent"] == "supervisor"
    assert result["decision"] in VALID_DECISIONS
    assert result["risk_level"] in VALID_RISK_LEVELS
    assert isinstance(result["risk_score"], float)
    assert 0.0 <= result["risk_score"] <= 100.0
    assert isinstance(result["reasons"], list) and len(result["reasons"]) >= 3
    assert all(isinstance(r, str) and r for r in result["reasons"])
    assert isinstance(result["human_review_required"], bool)
    assert set(result["input_predictions"].keys()) == {"fake_news", "bot_detection"}


# ===========================================================================
# 1. Core Decision Policy Unit Tests (Cases 1-4 + Uncertainty)
# ===========================================================================

class TestSupervisorDecisionPolicy:

    def test_1_real_human_high_confidence_approves(self):
        supervisor = SupervisorAgent()
        fn_out = make_fake_news_output("real", 0.94)
        bot_out = make_bot_output("human", 0.91)

        res = supervisor.evaluate(fn_out, bot_out)
        assert_supervisor_schema(res)
        assert res["decision"] == "APPROVE"
        assert res["risk_level"] == "LOW"
        assert res["human_review_required"] is False

    def test_2_fake_human_high_confidence_reviews(self):
        supervisor = SupervisorAgent()
        fn_out = make_fake_news_output("fake", 0.95)
        bot_out = make_bot_output("human", 0.92)

        res = supervisor.evaluate(fn_out, bot_out)
        assert_supervisor_schema(res)
        assert res["decision"] == "REVIEW"
        assert res["human_review_required"] is True

    def test_3_real_bot_high_confidence_reviews(self):
        supervisor = SupervisorAgent()
        fn_out = make_fake_news_output("real", 0.93)
        bot_out = make_bot_output("bot", 0.96)

        res = supervisor.evaluate(fn_out, bot_out)
        assert_supervisor_schema(res)
        assert res["decision"] == "REVIEW"
        assert res["human_review_required"] is True

    def test_4_fake_bot_high_confidence_restricts(self):
        supervisor = SupervisorAgent()
        fn_out = make_fake_news_output("fake", 0.96)
        bot_out = make_bot_output("bot", 0.94)

        res = supervisor.evaluate(fn_out, bot_out)
        assert_supervisor_schema(res)
        assert res["decision"] == "RESTRICT"
        assert res["risk_level"] == "HIGH"
        assert res["human_review_required"] is True

    def test_5_fake_low_confidence_routes_to_review(self):
        supervisor = SupervisorAgent()
        # Even with high-confidence bot, low-confidence fake prediction must REVIEW.
        fn_out = make_fake_news_output("fake", 0.54)
        bot_out = make_bot_output("bot", 0.95)

        res = supervisor.evaluate(fn_out, bot_out)
        assert_supervisor_schema(res)
        assert res["decision"] == "REVIEW"
        assert res["human_review_required"] is True

    def test_6_bot_low_confidence_routes_to_review(self):
        supervisor = SupervisorAgent()
        # Even with high-confidence fake, low-confidence bot prediction must REVIEW.
        fn_out = make_fake_news_output("fake", 0.95)
        bot_out = make_bot_output("bot", 0.52)

        res = supervisor.evaluate(fn_out, bot_out)
        assert_supervisor_schema(res)
        assert res["decision"] == "REVIEW"
        assert res["human_review_required"] is True

    @pytest.mark.parametrize("conf", [0.60, 0.72, 0.8499, 0.50])
    def test_uncertain_benign_predictions_never_auto_approve(self, conf):
        supervisor = SupervisorAgent()
        fn_out = make_fake_news_output("real", conf)
        bot_out = make_bot_output("human", 0.95)

        res = supervisor.evaluate(fn_out, bot_out)
        assert res["decision"] == "REVIEW"
        assert res["human_review_required"] is True

    @pytest.mark.parametrize("bot_conf", [0.85, 0.95, 0.9999, 1.0])
    def test_bot_alone_never_triggers_restrict(self, bot_conf):
        supervisor = SupervisorAgent()
        fn_out = make_fake_news_output("real", 0.95)
        bot_out = make_bot_output("bot", bot_conf)

        res = supervisor.evaluate(fn_out, bot_out)
        assert res["decision"] != "RESTRICT"
        assert res["decision"] == "REVIEW"


# ===========================================================================
# 2. Input Validation & Error Handling Tests (Cases 7-9)
# ===========================================================================

class TestSupervisorValidation:

    def test_7_missing_confidence_raises(self):
        supervisor = SupervisorAgent()
        bad_fn = {"agent": "fake_news", "prediction": "real", "scores": {"fake": 0.1, "real": 0.9}}
        bot_out = make_bot_output("human", 0.90)

        with pytest.raises(ValueError, match="Missing 'confidence'"):
            supervisor.evaluate(bad_fn, bot_out)

        fn_out = make_fake_news_output("real", 0.90)
        bad_bot = {"agent": "bot_detection", "prediction": "human", "confidence": None}
        with pytest.raises(ValueError, match="Missing 'confidence'"):
            supervisor.evaluate(fn_out, bad_bot)

    def test_8_invalid_prediction_labels_raise(self):
        supervisor = SupervisorAgent()
        bad_fn = make_fake_news_output("real", 0.90)
        bad_fn["prediction"] = "satire"
        bot_out = make_bot_output("human", 0.90)

        with pytest.raises(ValueError, match="Invalid fake_news prediction label"):
            supervisor.evaluate(bad_fn, bot_out)

        fn_out = make_fake_news_output("real", 0.90)
        bad_bot = make_bot_output("human", 0.90)
        bad_bot["prediction"] = "cyborg"
        with pytest.raises(ValueError, match="Invalid bot_detection prediction label"):
            supervisor.evaluate(fn_out, bad_bot)

    def test_9_missing_agent_outputs_raise(self):
        supervisor = SupervisorAgent()
        fn_out = make_fake_news_output("real", 0.90)
        bot_out = make_bot_output("human", 0.90)

        with pytest.raises(ValueError, match="Missing fake_news agent output"):
            supervisor.evaluate(None, bot_out)

        with pytest.raises(ValueError, match="Missing bot_detection agent output"):
            supervisor.evaluate(fn_out, None)

        with pytest.raises(TypeError, match="must be a dict"):
            supervisor.evaluate("real", bot_out)

    @pytest.mark.parametrize("bad_conf", [-0.1, 1.05, float("nan"), float("inf"), True, "0.9"])
    def test_out_of_range_or_invalid_confidence_raises(self, bad_conf):
        supervisor = SupervisorAgent()
        fn_out = {"prediction": "real", "confidence": bad_conf}
        bot_out = make_bot_output("human", 0.90)
        with pytest.raises(ValueError, match="confidence"):
            supervisor.evaluate(fn_out, bot_out)


# ===========================================================================
# 3. Invariants, Risk Bounds, Preservation & Determinism
# ===========================================================================

class TestSupervisorInvariants:

    def test_inputs_preserved_without_mutation(self):
        supervisor = SupervisorAgent()
        fn_out = make_fake_news_output("fake", 0.92)
        bot_out = make_bot_output("human", 0.88)

        res = supervisor.evaluate(fn_out, bot_out)
        assert res["input_predictions"]["fake_news"] == fn_out
        assert res["input_predictions"]["bot_detection"] == bot_out

        # Mutating returned input_predictions must not affect caller dicts.
        res["input_predictions"]["fake_news"]["prediction"] = "tampered"
        assert fn_out["prediction"] == "fake"

    @pytest.mark.parametrize(
        "fn_pred,fn_conf,bot_pred,bot_conf",
        [
            ("real", 1.0, "human", 1.0),
            ("fake", 1.0, "bot", 1.0),
            ("real", 0.0, "human", 0.0),
            ("fake", 0.5, "human", 0.5),
            ("real", 0.85, "bot", 0.85),
        ],
    )
    def test_risk_score_always_between_0_and_100(self, fn_pred, fn_conf, bot_pred, bot_conf):
        res = evaluate_threat(
            make_fake_news_output(fn_pred, fn_conf),
            make_bot_output(bot_pred, bot_conf),
        )
        assert 0.0 <= res["risk_score"] <= 100.0

    def test_deterministic_outputs_for_identical_inputs(self):
        supervisor = SupervisorAgent()
        fn_out = make_fake_news_output("fake", 0.87)
        bot_out = make_bot_output("bot", 0.91)

        first = supervisor.evaluate(fn_out, bot_out)
        second = supervisor.evaluate(fn_out, bot_out)
        assert first == second

    def test_configurable_thresholds_and_policy(self):
        assert HIGH_CONFIDENCE == 0.85
        assert MEDIUM_CONFIDENCE == 0.60

        strict_policy = SupervisorPolicy(high_confidence=0.95, medium_confidence=0.70)
        supervisor = SupervisorAgent(policy=strict_policy)
        # 0.90 is HIGH under default policy, but MEDIUM under strict_policy -> REVIEW.
        res = supervisor.evaluate(
            make_fake_news_output("real", 0.90),
            make_bot_output("human", 0.90),
        )
        assert res["decision"] == "REVIEW"
        assert res["human_review_required"] is True

    def test_invalid_policy_raises(self):
        with pytest.raises(ValueError):
            SupervisorPolicy(high_confidence=0.50, medium_confidence=0.60)
        with pytest.raises(ValueError):
            SupervisorPolicy(fake_news_weight=-1.0)


# ===========================================================================
# 4. Human Review Workflow Tests (Case 10)
# ===========================================================================

class TestHumanReviewWorkflow:

    def test_10_human_review_lifecycle_preserves_ai_decision(self):
        supervisor = SupervisorAgent()
        queue = ReviewQueue()

        # Approve case is NOT enqueued.
        approve_res = supervisor.evaluate(
            make_fake_news_output("real", 0.95),
            make_bot_output("human", 0.95),
        )
        assert queue.submit(approve_res) is None
        assert len(queue.get_pending()) == 0

        # Review case IS enqueued.
        review_res = supervisor.evaluate(
            make_fake_news_output("fake", 0.91),
            make_bot_output("human", 0.89),
        )
        case = queue.submit(review_res, case_id="case-001")
        assert case is not None
        assert case.status == "PENDING"
        assert case.ai_decision == "REVIEW"
        assert case.human_decision is None
        assert len(case.review_reasons) >= 3
        assert len(queue.get_pending()) == 1

        # Authorized reviewer overrides to REJECT while preserving AI decision.
        resolved = queue.resolve(
            "case-001",
            human_decision="REJECT",
            reviewer_id="mod_alice",
            notes="Verified fabricated claim.",
        )
        assert resolved.status == "RESOLVED"
        assert resolved.ai_decision == "REVIEW"
        assert resolved.human_decision == "REJECT"
        assert resolved.reviewer_id == "mod_alice"
        assert resolved.reviewed_at is not None
        assert len(queue.get_pending()) == 0
        assert len(queue.get_resolved()) == 1

    @pytest.mark.parametrize("human_decision", ["APPROVE", "REJECT", "RESTRICT"])
    def test_valid_human_dispositions(self, human_decision):
        supervisor = SupervisorAgent()
        queue = ReviewQueue()
        res = supervisor.evaluate(
            make_fake_news_output("fake", 0.90),
            make_bot_output("bot", 0.90),
        )
        case = queue.submit(res)
        resolved = queue.resolve(case.case_id, human_decision=human_decision, reviewer_id="mod_bob")
        assert resolved.ai_decision == "RESTRICT"
        assert resolved.human_decision == human_decision

    def test_review_validation_errors(self):
        supervisor = SupervisorAgent()
        queue = ReviewQueue()
        res = supervisor.evaluate(
            make_fake_news_output("fake", 0.90),
            make_bot_output("human", 0.90),
        )
        case = queue.submit(res, case_id="case-err")

        with pytest.raises(ValueError, match="Invalid human_decision"):
            queue.resolve("case-err", human_decision="BAN_FOREVER", reviewer_id="mod_1")

        with pytest.raises(ValueError, match="reviewer_id"):
            queue.resolve("case-err", human_decision="APPROVE", reviewer_id="   ")

        with pytest.raises(KeyError):
            queue.resolve("missing-case", human_decision="APPROVE", reviewer_id="mod_1")


# ===========================================================================
# 5. Live Integration Tests with Real Agent 1 & Agent 2
# ===========================================================================

class TestSupervisorLiveIntegration:

    @pytest.fixture(scope="class")
    @classmethod
    def supervisor(cls):
        return SupervisorAgent()

    def test_live_end_to_end_real_and_human_sample(self, supervisor):
        text = (
            "The central bank kept interest rates unchanged on Thursday while "
            "citing steady employment growth and moderating inflation."
        )
        human_account = {
            "followers_count": 640,
            "friends_count": 410,
            "statuses_count": 1850,
            "favourites_count": 1200,
            "average_tweets_per_day": 1.8,
            "account_age_days": 2400,
            "default_profile": False,
            "default_profile_image": False,
            "geo_enabled": True,
            "verified": False,
            "created_at": "2018-05-14 14:22:10",
            "description": "Data journalist covering climate and urban transit.",
            "screen_name": "claire_transit",
        }
        res = supervisor.analyze(text, human_account)
        assert_supervisor_schema(res)
        assert res["input_predictions"]["fake_news"]["prediction"] == "real"
        assert res["input_predictions"]["bot_detection"]["prediction"] == "human"

    def test_live_end_to_end_fake_and_bot_sample(self, supervisor):
        text = (
            "BREAKING: Secret government microchip inside tap water exposed!! "
            "Share before they delete this! Mainstream media refuses to report!"
        )
        bot_account = {
            "followers_count": 15,
            "friends_count": 4800,
            "statuses_count": 45000,
            "favourites_count": 1,
            "average_tweets_per_day": 180.0,
            "account_age_days": 250,
            "default_profile": True,
            "default_profile_image": True,
            "geo_enabled": False,
            "verified": False,
            "created_at": "2023-11-02 03:15:00",
            "description": "",
            "screen_name": "news_bot_9948271",
        }
        res = supervisor.analyze(text, bot_account)
        assert_supervisor_schema(res)
        assert res["input_predictions"]["fake_news"]["prediction"] == "fake"
        assert res["input_predictions"]["bot_detection"]["prediction"] == "bot"
        assert res["decision"] == "RESTRICT"
        assert res["human_review_required"] is True

        queue = ReviewQueue()
        case = queue.submit(res)
        assert case is not None
        assert case.ai_decision == "RESTRICT"


# ===========================================================================
# 6. Separate-Evidence Mode Tests (NEWS_ONLY, ACCOUNT_ONLY, COMBINED, NONE)
# ===========================================================================

class TestSeparateEvidenceModes:

    @pytest.mark.parametrize("fn_pred,fn_conf,expected", [
        ("real", 0.95, "APPROVE"),
        ("real", 0.72, "REVIEW"),
        ("fake", 0.96, "REVIEW"),
        ("fake", 0.62, "REVIEW"),
    ])
    def test_rule_and_meta_news_only_modes(self, fn_pred, fn_conf, expected):
        fn_out = make_fake_news_output(fn_pred, fn_conf)

        rule_res = SupervisorAgent().evaluate_evidence(fn_out, None)
        assert rule_res["evidence_mode"] == "NEWS_ONLY"
        assert rule_res["decision"] == expected
        assert rule_res["decision"] != "RESTRICT"
        assert rule_res["evidence"]["news_evidence_available"] == 1
        assert rule_res["evidence"]["account_evidence_available"] == 0
        assert rule_res["evidence"]["bot_probability"] is None
        assert rule_res["input_predictions"]["bot_detection"] is None

        meta_sup = MetaSupervisorAgent(model_path=DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)
        meta_res = meta_sup.evaluate(fn_out, None)
        assert meta_res["evidence_mode"] == "NEWS_ONLY"
        assert meta_res["decision"] == expected
        assert meta_res["decision"] != "RESTRICT"

    @pytest.mark.parametrize("bot_pred,bot_conf,exp_assess", [
        ("human", 0.97, "LIKELY_HUMAN"),
        ("bot", 0.96, "SUSPICIOUS_BOT"),
        ("human", 0.70, "UNCERTAIN_ACCOUNT"),
        ("bot", 0.65, "UNCERTAIN_ACCOUNT"),
    ])
    def test_rule_and_meta_account_only_never_auto_approve_or_restrict(
        self, bot_pred, bot_conf, exp_assess
    ):
        bot_out = make_bot_output(bot_pred, bot_conf)

        rule_res = SupervisorAgent().evaluate_evidence(None, bot_out)
        assert rule_res["evidence_mode"] == "ACCOUNT_ONLY"
        assert rule_res["decision"] == "REVIEW"
        assert rule_res["human_review_required"] is True
        assert rule_res["account_assessment"] == exp_assess
        assert rule_res["evidence"]["news_evidence_available"] == 0
        assert rule_res["evidence"]["account_evidence_available"] == 1
        assert rule_res["evidence"]["fake_probability"] is None
        assert rule_res["input_predictions"]["fake_news"] is None

        meta_sup = MetaSupervisorAgent(model_path=DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)
        meta_res = meta_sup.evaluate(None, bot_out)
        assert meta_res["evidence_mode"] == "ACCOUNT_ONLY"
        assert meta_res["decision"] == "REVIEW"
        assert meta_res["human_review_required"] is True
        assert meta_res["account_assessment"] == exp_assess

    def test_combined_and_none_modes_on_real_evidence_meta_supervisor(self):
        meta_sup = MetaSupervisorAgent(model_path=DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)

        # Insufficient evidence -> REVIEW
        none_res = meta_sup.evaluate(None, None)
        assert none_res["evidence_mode"] == "NONE"
        assert none_res["decision"] == "REVIEW"
        assert none_res["human_review_required"] is True

        # Combined REAL+HUMAN high conf -> APPROVE
        res_hr = meta_sup.evaluate(
            make_fake_news_output("real", 0.99),
            make_bot_output("human", 0.99),
        )
        assert res_hr["evidence_mode"] == "COMBINED"
        assert res_hr["decision"] == "APPROVE"
        assert res_hr["meta_classifier"]["decision_basis"] == "explicit_policy_on_calibrated_outputs"

        # Combined REAL+BOT -> REVIEW; FAKE+HUMAN -> REVIEW
        assert meta_sup.evaluate(
            make_fake_news_output("real", 0.99), make_bot_output("bot", 0.99)
        )["decision"] == "REVIEW"
        assert meta_sup.evaluate(
            make_fake_news_output("fake", 0.99), make_bot_output("human", 0.99)
        )["decision"] == "REVIEW"

        # Combined FAKE+BOT high conf -> RESTRICT (pending human review)
        res_bf = meta_sup.evaluate(
            make_fake_news_output("fake", 0.99),
            make_bot_output("bot", 0.99),
        )
        assert res_bf["decision"] == "RESTRICT"
        assert res_bf["human_review_required"] is True


# ===========================================================================
# 7. Combined-Mode Calibration, Consistency & Guardrail 3/4 Tests
# ===========================================================================

class TestCombinedCalibrationAndGuardrails:

    def test_raw_vs_calibrated_polarity_disagreement_routes_to_review(self):
        """
        Raw p_bot=0.55 predicts 'bot', while AccountCalibrationLogReg calibrates it
        below 0.50 ('human'). Combined mode must route this disagreement to REVIEW
        with guardrail_applied=True rather than auto-APPROVE or auto-RESTRICT.
        """
        meta_sup = MetaSupervisorAgent(model_path=DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)
        fn_fake = make_fake_news_output("fake", 0.96)
        bd_borderline_bot = make_bot_output("bot", 0.55)
        res = meta_sup.evaluate(fn_fake, bd_borderline_bot)

        cal_acc = res["meta_classifier"]["calibration"]["account"]
        assert cal_acc["calibrated_is_threat"] is False  # calibrated 'human' vs raw 'bot'
        assert res["decision"] == "REVIEW"
        assert res["human_review_required"] is True
        assert res["meta_classifier"]["guardrail_applied"] is True
        assert res["meta_classifier"]["confidence"] > 0.50
        assert any("polarity" in r.lower() for r in res["reasons"])

    @pytest.mark.parametrize("p_fake", [0.49, 0.51, 0.84, 0.86])
    def test_fake_probability_boundaries_around_050_and_085(self, p_fake):
        meta_sup = MetaSupervisorAgent(model_path=DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)
        fn = {
            "agent": "fake_news",
            "prediction": "fake" if p_fake >= 0.5 else "real",
            "confidence": max(p_fake, 1.0 - p_fake),
            "scores": {"fake": p_fake, "real": 1.0 - p_fake},
            "raw_class": 0 if p_fake >= 0.5 else 1,
        }
        # Paired with confident bot and confident human -> uncertain/conflicting near 0.50 or 0.85
        for bd in (make_bot_output("bot", 0.99), make_bot_output("human", 0.99)):
            res = meta_sup.evaluate(fn, bd)
            cal_f = res["meta_classifier"]["calibration"]["news"]["calibrated_confidence"]
            if cal_f < 0.85:
                assert res["decision"] == "REVIEW"
                assert res["meta_classifier"]["confidence"] >= 0.50
                assert abs(sum(res["meta_classifier"]["probabilities"].values()) - 1.0) <= 1e-3

    @pytest.mark.parametrize("p_bot", [0.49, 0.51, 0.84, 0.86])
    def test_bot_probability_boundaries_around_050_and_085(self, p_bot):
        """
        Notice p_bot=0.86 raw calibrates below 0.85 under AccountCalibrationLogReg:
        Combined policy AND Guardrail 3 must consistently treat calibrated confidence
        < 0.85 as MEDIUM -> REVIEW, with honest REVIEW confidence >= 0.50.
        """
        meta_sup = MetaSupervisorAgent(model_path=DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)
        bd = {
            "agent": "bot_detection",
            "prediction": "bot" if p_bot >= 0.5 else "human",
            "confidence": max(p_bot, 1.0 - p_bot),
            "scores": {"bot": p_bot, "human": 1.0 - p_bot},
            "raw_class": 1 if p_bot >= 0.5 else 0,
        }
        res_fake = meta_sup.evaluate(make_fake_news_output("fake", 0.98), bd)
        assert res_fake["decision"] == "REVIEW"
        assert res_fake["meta_classifier"]["probability_basis"] == "calibrated"
        assert res_fake["meta_classifier"]["confidence"] >= 0.50
        assert res_fake["meta_classifier"]["probabilities"]["REVIEW"] == res_fake["meta_classifier"]["confidence"]

    def test_high_conf_fake_bot_conflicting_and_uncertain_consistent(self):
        meta_sup = MetaSupervisorAgent(model_path=DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)

        # High fake + high bot -> RESTRICT (pending HRQ)
        res_restrict = meta_sup.evaluate(
            make_fake_news_output("fake", 0.98),
            make_bot_output("bot", 0.98),
        )
        assert res_restrict["decision"] == "RESTRICT"
        assert res_restrict["human_review_required"] is True
        assert res_restrict["meta_classifier"]["confidence"] >= 0.60

        # Conflicting signals -> REVIEW
        for fn, bd in [
            (make_fake_news_output("fake", 0.98), make_bot_output("human", 0.98)),
            (make_fake_news_output("real", 0.98), make_bot_output("bot", 0.98)),
        ]:
            res = meta_sup.evaluate(fn, bd)
            assert res["decision"] == "REVIEW"
            assert res["meta_classifier"]["confidence"] >= 0.50

        # Uncertain both -> REVIEW
        res_unc = meta_sup.evaluate(
            make_fake_news_output("real", 0.65),
            make_bot_output("human", 0.65),
        )
        assert res_unc["decision"] == "REVIEW"
        assert res_unc["meta_classifier"]["confidence"] >= 0.50

    def test_guardrail_3_and_guardrail_4_active_in_combined_mode(self):
        """
        Verify Guardrail 4 is NOT bypassed in COMBINED mode: when calibrated joint
        confidence is below meta_confidence_threshold, Guardrail 4 must override
        APPROVE / RESTRICT back to REVIEW. Also verify Guardrail 3 checks the same
        calibrated basis when review_on_uncertainty=True.
        """
        # With high meta_confidence_threshold=0.90, high-conf calibrated outputs
        # near ~0.87 (joint ~0.78 < 0.90) pass policy threshold 0.85 but trigger Guardrail 4.
        strict_sup = MetaSupervisorAgent(
            model_path=DEFAULT_REAL_EVIDENCE_META_MODEL_PATH,
            meta_confidence_threshold=0.90,
        )
        res_g4 = strict_sup.evaluate(
            make_fake_news_output("fake", 0.88),
            make_bot_output("bot", 0.96),
        )
        assert res_g4["meta_classifier"]["raw_prediction"] == "RESTRICT"
        assert res_g4["decision"] == "REVIEW"
        assert res_g4["meta_classifier"]["guardrail_applied"] is True
        assert any("meta-decision confidence" in r.lower() for r in res_g4["reasons"])

        res_g4_app = strict_sup.evaluate(
            make_fake_news_output("real", 0.90),
            make_bot_output("human", 0.92),
        )
        assert res_g4_app["meta_classifier"]["raw_prediction"] == "APPROVE"
        assert res_g4_app["decision"] == "REVIEW"
        assert res_g4_app["meta_classifier"]["guardrail_applied"] is True

        # Guardrail 3 consistency: raw p_fake=0.86 -> calibrated 0.8520 (HIGH >= 0.85),
        # while raw p_fake=0.84 -> calibrated 0.8304 (MEDIUM < 0.85).
        default_sup = MetaSupervisorAgent(model_path=DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)
        res_cal_high = default_sup.evaluate(
            make_fake_news_output("fake", 0.86),
            make_bot_output("bot", 0.98),
        )
        assert res_cal_high["meta_classifier"]["calibration"]["news"]["calibrated_confidence"] >= 0.85
        assert res_cal_high["meta_classifier"]["calibration"]["account"]["calibrated_confidence"] >= 0.85
        assert res_cal_high["decision"] == "RESTRICT"
        assert res_cal_high["meta_classifier"]["guardrail_applied"] is False

        res_cal_med = default_sup.evaluate(
            make_fake_news_output("fake", 0.84),
            make_bot_output("bot", 0.98),
        )
        assert res_cal_med["meta_classifier"]["calibration"]["news"]["calibrated_confidence"] < 0.85
        assert res_cal_med["decision"] == "REVIEW"
        assert res_cal_med["meta_classifier"]["confidence"] >= 0.50

