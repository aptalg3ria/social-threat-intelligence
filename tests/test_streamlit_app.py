"""
tests/test_streamlit_app.py
---------------------------
Programmatic UI & End-to-End Streamlit AppTest suite for app/streamlit_app.py.

Verifies:
  1. All 5 pages render without exceptions.
  2. Overview Dashboard starts at zero (no fabricated historical stats).
  3. Empty/incomplete Analyze Post inputs show user-friendly validation errors
     without inventing missing metadata or crashing.
  4. Preset fill + Analyze Post runs live SocialThreatPipeline across Agents 1, 2, 3.
  5. REVIEW decisions enter Human Review Queue and preserve both agent outputs.
  6. Human reviewer resolution calls resolve() and preserves ai_decision.
  7. Overview Dashboard counters and Analysis Results reflect session state.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import pytest
from streamlit.testing.v1 import AppTest


APP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app", "streamlit_app.py"))


def _new_app() -> AppTest:
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception
    return at


def _navigate(at: AppTest, page_name: str) -> None:
    nav = next(r for r in at.sidebar.radio if r.key == "active_page")
    nav.set_value(page_name).run()
    assert not at.exception


class TestStreamlitDashboard:

    def test_all_pages_load_with_zero_initial_stats(self):
        at = _new_app()
        # Page 1: Overview Dashboard starts at zero
        metrics = {m.label: m.value for m in at.metric}
        assert metrics["Total Analyzed"] == "0"
        assert metrics["Approved"] == "0"
        assert metrics["Review Required"] == "0"
        assert metrics["Restricted"] == "0"
        assert metrics["Bot Detections"] == "0"
        assert metrics["Fake News"] == "0"

        for page in (
            "Analyze a Post",
            "Analysis Results",
            "Human Review Queue",
            "System Information",
            "Overview Dashboard",
        ):
            _navigate(at, page)
            assert not at.exception

    def test_analyze_post_rejects_incomplete_metadata_safely(self):
        at = _new_app()
        _navigate(at, "Analyze a Post")

        submit_btn = next(b for b in at.button if b.label == "Analyze Post")
        submit_btn.click().run()

        assert not at.exception
        assert len(at.error) >= 1
        assert len(at.session_state["analysis_history"]) == 0

    def test_full_e2e_analysis_review_queue_resolution_and_session_state(self):
        at = _new_app()
        _navigate(at, "Analyze a Post")

        # 1) Submit Human + Real News preset -> APPROVE (not queued)
        btn_hr = next(b for b in at.button if b.label == "Human + Real News")
        btn_hr.click().run()
        submit_btn = next(b for b in at.button if b.label == "Analyze Post")
        submit_btn.click().run()
        assert not at.exception
        assert len(at.session_state["analysis_history"]) == 1
        assert at.session_state["latest_result"]["moderation"]["decision"] == "APPROVE"
        assert at.session_state["latest_result"]["review_queue"]["queued"] is False

        # 2) Submit Bot + Real News preset -> REVIEW (queued)
        btn_br = next(b for b in at.button if b.label == "Bot + Real News")
        btn_br.click().run()
        submit_btn = next(b for b in at.button if b.label == "Analyze Post")
        submit_btn.click().run()
        assert not at.exception
        assert len(at.session_state["analysis_history"]) == 2
        latest_br = at.session_state["latest_result"]
        assert latest_br["fake_news"]["prediction"] == "real"
        assert latest_br["bot_detection"]["prediction"] == "bot"
        assert latest_br["moderation"]["decision"] == "REVIEW"
        assert latest_br["review_queue"]["queued"] is True

        queue = at.session_state["review_queue"]
        assert len(queue.get_pending()) == 1
        pending_case = queue.get_pending()[0]
        assert pending_case.ai_decision == "REVIEW"
        assert pending_case.input_predictions["fake_news"]["prediction"] == "real"
        assert pending_case.input_predictions["bot_detection"]["prediction"] == "bot"

        # 3) Navigate to Analysis Results page -> cards render cleanly
        _navigate(at, "Analysis Results")
        assert not at.exception
        assert len(at.metric) >= 6

        # 4) Navigate to Human Review Queue and resolve the pending REVIEW case
        _navigate(at, "Human Review Queue")
        assert not at.exception

        # Fill reviewer ID & notes and submit human decision in one form submission
        rev_input = next(ti for ti in at.text_input if "Reviewer ID" in ti.label)
        rev_input.input("moderator_alice")
        notes_input = next(ta for ta in at.text_area if "Reviewer Notes" in ta.label)
        notes_input.input("Verified factual news posted by automated news feed.")
        decision_box = next(sb for sb in at.selectbox if "Human Reviewer Decision" in sb.label)
        decision_box.select("APPROVE")

        resolve_btn = next(b for b in at.button if b.label == "Submit Human Decision")
        resolve_btn.click().run()
        assert not at.exception
        assert len(at.success) >= 1

        resolved_queue = at.session_state["review_queue"]
        assert len(resolved_queue.get_pending()) == 0
        assert len(resolved_queue.get_resolved()) == 1
        resolved_case = resolved_queue.get_resolved()[0]
        assert resolved_case.human_decision == "APPROVE"
        assert resolved_case.ai_decision == "REVIEW"  # Original AI decision preserved!
        assert resolved_case.reviewer_id == "moderator_alice"

        # 5) Overview Dashboard reflects exact updated session counts
        _navigate(at, "Overview Dashboard")
        assert not at.exception
        metrics = {m.label: m.value for m in at.metric}
        assert metrics["Total Analyzed"] == "2"
        assert metrics["Approved"] == "1"
        assert metrics["Review Required"] == "1"
        assert metrics["Restricted"] == "0"
        assert metrics["Bot Detections"] == "1"
        assert metrics["Fake News"] == "0"

        # 6) System Information renders cleanly
        _navigate(at, "System Information")
        assert not at.exception
        assert len(at.dataframe) >= 1

    def test_all_four_core_scenarios_and_no_csv_load_during_inference(self, monkeypatch):
        """
        Verify all 4 required Analyze Post scenarios in Streamlit without ever
        loading the training CSV dataset during inference:
          - Human + Real News -> APPROVE
          - Bot + Real News   -> REVIEW
          - Human + Fake News -> REVIEW
          - Bot + Fake News   -> RESTRICT
        """
        import src.data.loader as loader_mod

        def _forbid_csv(*args, **kwargs):
            raise AssertionError("Analyze Post must not load the training CSV during inference.")

        monkeypatch.setattr(loader_mod, "load_bot_dataset", _forbid_csv)

        at = _new_app()
        _navigate(at, "Analyze a Post")

        expected_scenarios = [
            ("Human + Real News", "real", "human", "APPROVE", False),
            ("Bot + Real News", "real", "bot", "REVIEW", True),
            ("Human + Fake News", "fake", "human", "REVIEW", True),
            ("Bot + Fake News", "fake", "bot", "RESTRICT", True),
        ]

        for preset_label, exp_fn, exp_bot, exp_decision, exp_queued in expected_scenarios:
            preset_btn = next(b for b in at.button if b.label == preset_label)
            preset_btn.click().run()
            submit_btn = next(b for b in at.button if b.label == "Analyze Post")
            submit_btn.click().run()

            assert not at.exception
            assert not [e.value for e in at.error if "unexpected error" in e.value.lower()]
            latest = at.session_state["latest_result"]
            assert latest["fake_news"]["prediction"] == exp_fn
            assert latest["bot_detection"]["prediction"] == exp_bot
            assert latest["moderation"]["decision"] == exp_decision
            assert latest["review_queue"]["queued"] is exp_queued

        assert len(at.session_state["analysis_history"]) == 4
        assert len(at.session_state["review_queue"].get_pending()) == 3

    def test_unexpected_pipeline_exception_logs_traceback_and_shows_friendly_error(
        self, monkeypatch, caplog
    ):
        """
        Verify that if an unexpected exception occurs inside pipeline.run(),
        logger.exception() logs the full traceback while Streamlit displays a
        friendly error message instead of leaking a raw traceback to the UI.
        """
        import logging
        from src.moderation.pipeline import SocialThreatPipeline

        def _boom(*args, **kwargs):
            raise KeyError("simulated_internal_failure")

        monkeypatch.setattr(SocialThreatPipeline, "run", _boom)

        at = _new_app()
        _navigate(at, "Analyze a Post")
        preset_btn = next(b for b in at.button if b.label == "Bot + Fake News")
        preset_btn.click().run()

        with caplog.at_level(logging.ERROR):
            submit_btn = next(b for b in at.button if b.label == "Analyze Post")
            submit_btn.click().run()

        assert not at.exception
        assert any(
            "An unexpected error occurred while running the analysis pipeline." in e.value
            for e in at.error
        )
        assert any("simulated_internal_failure" in rec.getMessage() or (rec.exc_info and "simulated_internal_failure" in str(rec.exc_info[1])) for rec in caplog.records)

    def test_news_only_and_account_only_modes_in_streamlit(self):
        """
        Verify Separate-Evidence radio modes in Streamlit UI:
          - News Only (Post Text): REAL -> APPROVE, FAKE -> REVIEW (Agent 2 skipped)
          - Account Only (Account Metadata): HUMAN -> REVIEW, BOT -> REVIEW (Agent 1 skipped)
        """
        at = _new_app()
        _navigate(at, "Analyze a Post")

        # 1) News Only with Human + Real News preset text -> APPROVE
        preset_hr = next(b for b in at.button if b.label == "Human + Real News")
        preset_hr.click().run()
        ev_radio = next(r for r in at.radio if r.key == "form_evidence_mode")
        ev_radio.set_value("News Only (Post Text)").run()
        # Account inputs must be disabled in News Only mode; post text stays enabled
        post_area = next(ta for ta in at.text_area if ta.key == "form_post_text")
        acc_screen = next(ti for ti in at.text_input if ti.key == "form_screen_name")
        acc_followers = next(ni for ni in at.number_input if ni.key == "form_followers_count")
        acc_verified = next(cb for cb in at.checkbox if cb.key == "form_verified")
        assert post_area.disabled is False
        assert acc_screen.disabled is True
        assert acc_followers.disabled is True
        assert acc_verified.disabled is True

        submit_btn = next(b for b in at.button if b.label == "Analyze Post")
        submit_btn.click().run()

        assert not at.exception
        res_news = at.session_state["latest_result"]
        assert res_news["evidence_mode"] == "NEWS_ONLY"
        assert res_news["fake_news"]["prediction"] == "real"
        assert res_news["bot_detection"] is None
        assert res_news["moderation"]["decision"] == "APPROVE"
        assert res_news["moderation"]["learned_classes"] == ["APPROVE", "REVIEW"]
        assert "RESTRICT" not in res_news["moderation"]["probabilities"]
        assert res_news["review_queue"]["queued"] is False

        # 2) Account Only with Human preset -> REVIEW (never auto-APPROVE)
        ev_radio = next(r for r in at.radio if r.key == "form_evidence_mode")
        ev_radio.set_value("Account Only (Account Metadata)").run()
        post_area = next(ta for ta in at.text_area if ta.key == "form_post_text")
        acc_screen = next(ti for ti in at.text_input if ti.key == "form_screen_name")
        assert post_area.disabled is True
        assert acc_screen.disabled is False

        submit_btn = next(b for b in at.button if b.label == "Analyze Post")
        submit_btn.click().run()

        assert not at.exception
        res_acc = at.session_state["latest_result"]
        assert res_acc["evidence_mode"] == "ACCOUNT_ONLY"
        assert res_acc["fake_news"] is None
        assert res_acc["bot_detection"]["prediction"] == "human"
        assert res_acc["moderation"]["decision"] == "REVIEW"
        assert res_acc["moderation"]["learned_classes"] == ["APPROVE", "REVIEW"]
        assert "RESTRICT" not in res_acc["moderation"]["probabilities"]
        assert res_acc["review_queue"]["queued"] is True

        # Overview, Human Review Queue, and System Information pages render cleanly
        _navigate(at, "Human Review Queue")
        assert not at.exception
        _navigate(at, "Overview Dashboard")
        assert not at.exception
        _navigate(at, "System Information")
        assert not at.exception
        sys_metrics = {m.label: m.value for m in at.metric}
        assert sys_metrics["Component C Learned Classes"] == "APPROVE, REVIEW"
        assert any("11 transformed/masked" in str(val) for df in at.dataframe for val in df.value.astype(str).to_numpy().ravel())

    def test_dashboard_policy_terminology_and_rule_override_display(self, monkeypatch):
        """
        Verify dashboard displays 'Policy Score (Heuristic)' and 'Policy Allocation Weights',
        and shows 'N/A — Rule Override' (never '100%') when a rule override forces REVIEW.
        """
        from src.detection.bot_detector import BotDetector
        from src.detection.fake_news_detector import FakeNewsDetector

        at = _new_app()
        _navigate(at, "Analyze a Post")
        preset_hr = next(b for b in at.button if b.label == "Human + Real News")
        preset_hr.click().run()
        submit_btn = next(b for b in at.button if b.label == "Analyze Post")
        submit_btn.click().run()

        assert not at.exception
        metrics = {m.label: m.value for m in at.metric}
        assert "Policy Score (Heuristic)" in metrics
        assert "Decision Confidence" not in metrics
        assert any("Policy Allocation Weights" in md.value for md in at.markdown)
        assert not any("Outcome Distribution" in md.value for md in at.markdown)

        # Simulate raw/calibrated polarity disagreement triggering Rule Override -> REVIEW
        monkeypatch.setattr(
            FakeNewsDetector,
            "predict",
            lambda self, text: {
                "agent": "fake_news",
                "prediction": "fake",
                "confidence": 0.96,
                "scores": {"fake": 0.96, "real": 0.04},
                "raw_class": 0,
            },
        )
        monkeypatch.setattr(
            BotDetector,
            "predict",
            lambda self, account_data: {
                "agent": "bot_detection",
                "prediction": "bot",
                "confidence": 0.55,
                "scores": {"bot": 0.55, "human": 0.45},
                "raw_class": 1,
                "bot_score": 0.55,
                "bot_class": 1,
                "bot_label": "BOT",
            },
        )

        preset_bf = next(b for b in at.button if b.label == "Bot + Fake News")
        preset_bf.click().run()
        submit_btn = next(b for b in at.button if b.label == "Analyze Post")
        submit_btn.click().run()

        assert not at.exception
        latest = at.session_state["latest_result"]
        assert latest["moderation"]["decision"] == "REVIEW"
        assert latest["moderation"]["guardrail_applied"] is True

        metrics_override = {m.label: m.value for m in at.metric}
        assert metrics_override["Policy Score (Heuristic)"] == "N/A — Rule Override"
        assert metrics_override["Policy Score (Heuristic)"] != "100.00%"
        assert any("Rule Override active" in info.value for info in at.info)

