"""
tests/test_meta_classifier.py
-----------------------------
Unit and integration tests for Part 3 (Logistic Regression Meta-Classifier,
Meta-Dataset schema/validation, frozen-agent extraction, guarded training
pipeline, model comparison, and MetaSupervisorAgent).

Note: Any labeled training fixtures constructed inside tests use temporary
in-memory / tmp_path data explicitly marked as 'synthetic_bootstrap' to test
pipeline mechanics without fabricating real model training or human labels.

Run with:
  pytest tests/test_meta_classifier.py -v
"""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data.evidence_meta_dataset import (
    REAL_EVIDENCE_DATASET_DEFAULT_PATH,
    compute_text_group_id,
    derive_policy_moderation_label,
    load_cleaned_agent1_news_dataframe,
    normalize_article_text,
)
from src.data.meta_dataset import (
    ANNOTATION_TEMPLATE_COLUMNS,
    create_annotation_template,
    validate_meta_features_dataset,
    validate_raw_meta_dataset,
    validate_real_evidence_meta_dataset,
)
from src.utils.helpers import resolve_project_path
from src.evaluation.compare_models import (
    compare_rule_vs_logreg,
    evaluate_meta_classifier,
)
from src.features.meta_features import build_meta_features_dataframe
from src.models.logistic_regression import (
    DEFAULT_REAL_EVIDENCE_META_MODEL_PATH,
    EVIDENCE_FEATURE_COLUMNS,
    EvidenceBasisTransformer,
    META_CLASSES,
    META_FEATURE_COLUMNS,
    MetaLogisticRegression,
    ModalityCalibrationLogReg,
    extract_evidence_features,
    extract_meta_features_from_outputs,
    validate_and_prepare_evidence_array,
)
from src.moderation import (
    MetaSupervisorAgent,
    ReviewQueue,
    SupervisorAgent,
)
from train_meta_classifier import (
    assign_meta_splits,
    train_from_csv,
    train_from_dataframe,
    train_real_evidence_agent3,
)


# ---------------------------------------------------------------------------
# Helpers for pipeline mechanics testing (explicitly synthetic_bootstrap)
# ---------------------------------------------------------------------------

def _make_meta_feature_fixture(n_per_class: int = 12, label_source: str = "synthetic_bootstrap") -> pd.DataFrame:
    """
    Build a small separable 3-class meta-feature DataFrame strictly for unit
    testing pipeline mechanics (not real evaluation data).
    """
    rng = np.random.default_rng(42)
    rows = []

    def add_row(idx: int, p_fake: float, p_bot: float, label: str, group_id: str) -> None:
        fn_conf = max(p_fake, 1.0 - p_fake)
        bot_conf = max(p_bot, 1.0 - p_bot)
        rows.append({
            "case_id": f"{label.lower()}-{idx}",
            "source_text_id": f"txt-{group_id}",
            "source_account_id": f"acc-{group_id}",
            "fake_news_prediction": "fake" if p_fake >= 0.5 else "real",
            "bot_prediction": "bot" if p_bot >= 0.5 else "human",
            "fake_probability": round(p_fake, 4),
            "bot_probability": round(p_bot, 4),
            "fake_news_confidence": round(fn_conf, 4),
            "bot_confidence": round(bot_conf, 4),
            "min_agent_confidence": round(min(fn_conf, bot_conf), 4),
            "threat_interaction": round(p_fake * p_bot, 4),
            "moderation_label": label,
            "label_source": label_source,
            "annotator_id": "unit_test_fixture",
        })

    for i in range(n_per_class):
        # APPROVE cluster: low p_fake, low p_bot
        add_row(i, float(rng.uniform(0.02, 0.12)), float(rng.uniform(0.02, 0.12)), "APPROVE", f"A{i // 2}")
        # REVIEW cluster: single threat OR uncertain
        if i % 2 == 0:
            add_row(i, float(rng.uniform(0.86, 0.96)), float(rng.uniform(0.03, 0.12)), "REVIEW", f"R{i // 2}")
        else:
            add_row(i, float(rng.uniform(0.45, 0.58)), float(rng.uniform(0.45, 0.58)), "REVIEW", f"R{i // 2}")
        # RESTRICT cluster: high p_fake, high p_bot
        add_row(i, float(rng.uniform(0.88, 0.98)), float(rng.uniform(0.88, 0.98)), "RESTRICT", f"X{i // 2}")

    return pd.DataFrame(rows)


def _fit_demo_meta_model() -> MetaLogisticRegression:
    df = _make_meta_feature_fixture(n_per_class=15, label_source="synthetic_bootstrap")
    model = MetaLogisticRegression()
    model.fit(df[list(META_FEATURE_COLUMNS)], df["moderation_label"].tolist())
    return model


# ===========================================================================
# 1. MetaLogisticRegression Unit Tests
# ===========================================================================

class TestMetaLogisticRegression:

    def test_pipeline_uses_standard_scaler_and_logistic_regression(self):
        model = MetaLogisticRegression()
        assert isinstance(model.pipeline, Pipeline)
        assert isinstance(model.pipeline.named_steps["scaler"], StandardScaler)
        assert isinstance(model.pipeline.named_steps["classifier"], LogisticRegression)

    def test_fit_predict_predict_proba_three_classes(self):
        df = _make_meta_feature_fixture(n_per_class=12)
        model = MetaLogisticRegression()
        model.fit(df[list(META_FEATURE_COLUMNS)], df["moderation_label"].tolist())
        assert model.is_fitted_ is True

        preds = model.predict(df[list(META_FEATURE_COLUMNS)])
        proba = model.predict_proba(df[list(META_FEATURE_COLUMNS)])

        assert len(preds) == len(df)
        assert set(preds).issubset(set(META_CLASSES))
        assert proba.shape == (len(df), 3)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    def test_save_and_load_roundtrip(self, tmp_path):
        model = _fit_demo_meta_model()
        save_path = str(tmp_path / "meta_logreg.joblib")
        model.save(save_path)
        assert os.path.exists(save_path)

        loaded = MetaLogisticRegression.load(save_path)
        df = _make_meta_feature_fixture(n_per_class=4)
        X = df[list(META_FEATURE_COLUMNS)]
        assert np.array_equal(model.predict(X), loaded.predict(X))
        assert np.allclose(model.predict_proba(X), loaded.predict_proba(X))

    def test_unfitted_and_invalid_inputs_raise(self):
        model = MetaLogisticRegression()
        df = _make_meta_feature_fixture(n_per_class=3)

        with pytest.raises(RuntimeError, match="must be fitted"):
            model.predict(df[list(META_FEATURE_COLUMNS)])

        with pytest.raises(ValueError, match="Missing required meta-feature columns"):
            model.fit(df[["fake_probability"]], df["moderation_label"].tolist())

        bad_arr = np.array([[0.1, 0.2, np.nan, 0.8, 0.8, 0.02]])
        with pytest.raises(ValueError, match="NaN"):
            model.fit(bad_arr, ["APPROVE"])

    def test_extract_meta_features_non_redundant(self):
        fn_out = {"prediction": "fake", "confidence": 0.92, "scores": {"fake": 0.92, "real": 0.08}}
        bot_out = {"prediction": "bot", "confidence": 0.88, "scores": {"human": 0.12, "bot": 0.88}}
        feats = extract_meta_features_from_outputs(fn_out, bot_out)

        assert tuple(feats.keys()) == META_FEATURE_COLUMNS
        assert feats["fake_probability"] == pytest.approx(0.92)
        assert feats["bot_probability"] == pytest.approx(0.88)
        assert feats["min_agent_confidence"] == pytest.approx(0.88)
        assert feats["threat_interaction"] == pytest.approx(0.92 * 0.88, abs=1e-4)


# ===========================================================================
# 2. Meta-Dataset Schema, Validation & Template Tests
# ===========================================================================

class TestMetaDatasetValidation:

    def test_annotation_template_columns_and_csv(self, tmp_path):
        out_csv = str(tmp_path / "template.csv")
        df_tpl = create_annotation_template(out_csv)
        assert os.path.exists(out_csv)
        assert tuple(df_tpl.columns) == ANNOTATION_TEMPLATE_COLUMNS
        assert df_tpl.empty

    def test_rejects_synthetic_bootstrap_by_default(self):
        df = _make_meta_feature_fixture(n_per_class=4, label_source="synthetic_bootstrap")
        with pytest.raises(ValueError, match="synthetic_bootstrap"):
            validate_meta_features_dataset(df, require_labels=True, require_human_annotated=True)

        # Explicitly opting in succeeds
        validated = validate_meta_features_dataset(
            df, require_labels=True, require_human_annotated=False, require_all_classes=True
        )
        assert len(validated) == len(df)

    def test_rejects_missing_columns_duplicates_and_bad_labels(self):
        raw_df = pd.DataFrame([
            {
                "case_id": "c1",
                "text": "Sample text",
                "followers_count": 100,
                "friends_count": 50,
                "statuses_count": 200,
                "moderation_label": "APPROVE",
                "label_source": "human_annotated",
            },
            {
                "case_id": "c1",  # duplicate
                "text": "Another text",
                "followers_count": 10,
                "friends_count": 500,
                "statuses_count": 1000,
                "moderation_label": "REVIEW",
                "label_source": "human_annotated",
            },
        ])
        with pytest.raises(ValueError, match="Duplicate 'case_id'"):
            validate_raw_meta_dataset(raw_df)

        raw_df.loc[1, "case_id"] = "c2"
        raw_df.loc[1, "moderation_label"] = "DELETE_FOREVER"
        with pytest.raises(ValueError, match="Invalid or missing moderation_label"):
            validate_raw_meta_dataset(raw_df)


# ===========================================================================
# 3. Frozen-Agent Extraction Pipeline Tests
# ===========================================================================

class TestFrozenAgentFeatureExtraction:

    def test_extracts_meta_features_using_real_frozen_agents(self):
        raw_df = pd.DataFrame([
            {
                "case_id": "live-1",
                "text": "The central bank maintained interest rates following quarterly inflation data.",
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
                "description": "Journalist covering economics.",
                "screen_name": "econ_reporter",
            },
            {
                "case_id": "live-2",
                "text": "BREAKING: Secret cure doctors hide from you!! Share before deletion!",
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
                "screen_name": "bot_9948271",
            },
        ])

        meta_df = build_meta_features_dataframe(raw_df, require_labels=False)
        assert len(meta_df) == 2
        assert meta_df.loc[0, "fake_news_prediction"] == "real"
        assert meta_df.loc[0, "bot_prediction"] == "human"
        assert meta_df.loc[1, "fake_news_prediction"] == "fake"
        assert meta_df.loc[1, "bot_prediction"] == "bot"
        for col in META_FEATURE_COLUMNS:
            assert (meta_df[col] >= 0.0).all() and (meta_df[col] <= 1.0).all()


# ===========================================================================
# 4. Guarded Training & Evaluation Tests
# ===========================================================================

class TestGuardedTrainingAndEvaluation:

    def test_refuses_missing_csv_and_refuses_synthetic_by_default(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Meta-Dataset CSV not found"):
            train_from_csv(str(tmp_path / "does_not_exist.csv"))

        synth_df = _make_meta_feature_fixture(n_per_class=8, label_source="synthetic_bootstrap")
        with pytest.raises(ValueError, match="synthetic_bootstrap"):
            train_from_dataframe(synth_df, save_artifact=False)

    def test_training_pipeline_works_when_explicitly_permitted_in_tmp_path(self, tmp_path):
        synth_df = _make_meta_feature_fixture(n_per_class=10, label_source="synthetic_bootstrap")
        out_model = str(tmp_path / "experimental_meta.joblib")

        report = train_from_dataframe(
            synth_df,
            output_model_path=out_model,
            test_size=0.25,
            allow_synthetic=True,
            save_artifact=True,
        )
        assert os.path.exists(out_model)
        assert report["n_train"] > 0 and report["n_test"] > 0
        assert 0.0 <= report["metrics"]["macro_f1"] <= 1.0
        assert "rule_based" in report["comparison"]
        assert "logistic_regression" in report["comparison"]

    def test_evaluate_and_compare_models(self):
        y_true = ["APPROVE", "REVIEW", "RESTRICT", "REVIEW"]
        rule_preds = ["APPROVE", "REVIEW", "RESTRICT", "APPROVE"]
        lr_preds = ["APPROVE", "REVIEW", "RESTRICT", "REVIEW"]
        comp = compare_rule_vs_logreg(y_true, rule_preds, lr_preds)
        assert comp["n_samples"] == 4
        assert comp["logistic_regression"]["accuracy"] == 1.0
        assert comp["rule_based"]["false_approve_rate"] == pytest.approx(1 / 3, abs=1e-3)
        eval_only = evaluate_meta_classifier(y_true, lr_preds)
        assert eval_only["macro_f1"] == 1.0


# ===========================================================================
# 5. MetaSupervisorAgent Integration & Safety Guardrails
# ===========================================================================

class TestMetaSupervisorIntegration:

    def test_requires_fitted_or_saved_model(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            MetaSupervisorAgent(model_path=str(tmp_path / "missing_meta_logreg.joblib"))

        unfitted = MetaLogisticRegression()
        with pytest.raises(ValueError, match="not fitted"):
            MetaSupervisorAgent(meta_classifier=unfitted)

    def test_safety_guardrail_bot_real_news_never_restricts(self):
        class _ForcedPredictModel:
            is_fitted_ = True

            def __init__(self, forced_label: str):
                self.forced_label = forced_label

            def predict_from_outputs(self, fn_out, bot_out):
                return {
                    "prediction": self.forced_label,
                    "confidence": 0.95,
                    "probabilities": {
                        lbl: (0.95 if lbl == self.forced_label else 0.025)
                        for lbl in META_CLASSES
                    },
                    "features": extract_meta_features_from_outputs(fn_out, bot_out),
                }

        real_bot_fn = {"agent": "fake_news", "prediction": "real", "confidence": 0.94, "scores": {"fake": 0.06, "real": 0.94}}
        real_bot_bd = {"agent": "bot_detection", "prediction": "bot", "confidence": 0.96, "scores": {"human": 0.04, "bot": 0.96}}

        # Even if LR predicts RESTRICT or APPROVE on real+bot, guardrails enforce REVIEW.
        for forced in ("RESTRICT", "APPROVE"):
            supervisor = MetaSupervisorAgent(meta_classifier=_ForcedPredictModel(forced))
            res = supervisor.evaluate(real_bot_fn, real_bot_bd)
            assert res["decision"] == "REVIEW"
            assert res["human_review_required"] is True
            assert res["meta_classifier"]["guardrail_applied"] is True

    def test_safety_guardrail_uncertain_base_prediction_routes_to_review(self):
        lr_model = _fit_demo_meta_model()
        supervisor = MetaSupervisorAgent(meta_classifier=lr_model)

        uncertain_fn = {"agent": "fake_news", "prediction": "real", "confidence": 0.58, "scores": {"fake": 0.42, "real": 0.58}}
        high_human = {"agent": "bot_detection", "prediction": "human", "confidence": 0.95, "scores": {"human": 0.95, "bot": 0.05}}

        res = supervisor.evaluate(uncertain_fn, high_human)
        assert res["decision"] == "REVIEW"
        assert res["human_review_required"] is True

    def test_end_to_end_with_frozen_agents_and_review_queue(self):
        lr_model = _fit_demo_meta_model()
        supervisor = MetaSupervisorAgent(meta_classifier=lr_model)
        queue = ReviewQueue()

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
        assert res["agent"] == "supervisor"
        assert res["decision"] == "RESTRICT"
        assert res["human_review_required"] is True
        assert res["meta_classifier"]["model"] == "LogisticRegression"

        case = queue.submit(res, case_id="meta-case-1")
        assert case is not None
        assert case.ai_decision == "RESTRICT"

        # Rule-Based baseline still works alongside MetaSupervisorAgent
        baseline = SupervisorAgent().analyze(text, bot_account)
        assert baseline["decision"] == "RESTRICT"


# ===========================================================================
# 6. Cross-Version Compatibility Test (Real-Evidence Artifact)
# ===========================================================================

class TestRealArtifactCompatibility:

    def test_cross_version_sklearn_predict_proba_fallback(self, monkeypatch):
        """
        Simulate scikit-learn minor-version mismatch (e.g. 1.9 artifact loaded on
        1.6/1.7 raising AttributeError for missing 'multi_class') and verify the
        fitted-parameter softmax fallback produces identical probabilities.
        """
        persisted = MetaLogisticRegression.load(DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)
        X = pd.DataFrame([
            extract_evidence_features(
                {"prediction": "real", "confidence": 0.96, "scores": {"fake": 0.04, "real": 0.96}},
                None,
            ),
            extract_evidence_features(
                {"prediction": "fake", "confidence": 0.94, "scores": {"fake": 0.94, "real": 0.06}},
                None,
            ),
            extract_evidence_features(
                None,
                {"prediction": "bot", "confidence": 0.95, "scores": {"bot": 0.95, "human": 0.05}},
            ),
        ], columns=list(EVIDENCE_FEATURE_COLUMNS))
        expected_proba = persisted.predict_proba(X)

        def _broken_predict_proba(_X):
            raise AttributeError("'LogisticRegression' object has no attribute 'multi_class'")

        monkeypatch.setattr(persisted.pipeline, "predict_proba", _broken_predict_proba)
        fallback_proba = persisted.predict_proba(X)
        assert np.allclose(expected_proba, fallback_proba, atol=1e-12)


# ===========================================================================
# 7. Separate-Evidence Real-Prediction Architecture Tests
# ===========================================================================

class TestRealEvidenceSeparateArchitecture:

    def test_missing_evidence_never_equals_zero_probability(self):
        # Agent 2 genuine 0.0 bot probability (confident human) vs unavailable Agent 2
        fn_real = {"agent": "fake_news", "prediction": "real", "confidence": 0.96, "scores": {"fake": 0.04, "real": 0.96}}
        bot_zero = {"agent": "bot_detection", "prediction": "human", "confidence": 1.0, "scores": {"human": 1.0, "bot": 0.0}}

        ev_zero = extract_evidence_features(fn_real, bot_zero)
        ev_missing = extract_evidence_features(fn_real, None)

        assert ev_zero["bot_probability"] == 0.0 and ev_zero["account_evidence_available"] == 1
        assert ev_missing["bot_probability"] is None and ev_missing["bot_confidence"] is None
        assert ev_missing["account_evidence_available"] == 0

        X_zero = validate_and_prepare_evidence_array(pd.DataFrame([ev_zero], columns=list(EVIDENCE_FEATURE_COLUMNS)))
        X_miss = validate_and_prepare_evidence_array(pd.DataFrame([ev_missing], columns=list(EVIDENCE_FEATURE_COLUMNS)))
        basis = EvidenceBasisTransformer().fit(X_zero)
        b_zero = basis.transform(X_zero)[0]
        b_miss = basis.transform(X_miss)[0]
        assert not np.allclose(b_zero, b_miss)

        # Reject leaking numeric 0.0 when availability mask == 0
        tampered = dict(ev_missing, bot_probability=0.0, bot_confidence=1.0)
        with pytest.raises(ValueError, match="account_evidence_available=0"):
            validate_and_prepare_evidence_array(pd.DataFrame([tampered], columns=list(EVIDENCE_FEATURE_COLUMNS)))

    def test_rejects_synthetic_records_and_fabricated_combined_pairs(self):
        base_rows = pd.DataFrame([
            {
                "case_id": "R1",
                "evidence_mode": "NEWS_ONLY",
                "fake_probability": 0.05,
                "fake_news_confidence": 0.95,
                "bot_probability": np.nan,
                "bot_confidence": np.nan,
                "news_evidence_available": 1,
                "account_evidence_available": 0,
                "base_ground_truth": "real",
                "base_binary_threat": 0,
                "source_dataset": "Data/raw/fake_news/True.csv",
                "upstream_split_provenance": "unknown",
                "relationship_provenance": "single_modality_news",
                "feature_origin": "real_agent1_model_output",
                "moderation_label": "APPROVE",
                "label_source": "policy_derived",
                "is_synthetic": False,
                "data_origin": "real_model_output",
            },
            {
                "case_id": "R2",
                "evidence_mode": "ACCOUNT_ONLY",
                "fake_probability": np.nan,
                "fake_news_confidence": np.nan,
                "bot_probability": 0.92,
                "bot_confidence": 0.92,
                "news_evidence_available": 0,
                "account_evidence_available": 1,
                "base_ground_truth": "bot",
                "base_binary_threat": 1,
                "source_dataset": "twitter_human_bots_dataset-1.csv",
                "upstream_split_provenance": "verified_heldout_test",
                "relationship_provenance": "single_modality_account",
                "feature_origin": "real_agent2_heldout_output",
                "moderation_label": "REVIEW",
                "label_source": "policy_derived",
                "is_synthetic": False,
                "data_origin": "real_model_output",
            },
        ])
        # Valid real-prediction rows pass
        validate_real_evidence_meta_dataset(base_rows, require_labels=True, require_human_annotated=False)

        # Reject synthetic rows
        bad_synth = base_rows.copy()
        bad_synth.loc[0, "is_synthetic"] = True
        with pytest.raises(ValueError, match="Synthetic predictions rejected"):
            validate_real_evidence_meta_dataset(bad_synth, require_labels=True, require_human_annotated=False)

        bad_sim_feat = base_rows.copy()
        bad_sim_feat.loc[0, "feature_origin"] = "simulated_agent1_output"
        with pytest.raises(ValueError, match="Simulated/synthetic feature_origin rejected"):
            validate_real_evidence_meta_dataset(bad_sim_feat, require_labels=True, require_human_annotated=False)

        # Reject fabricated COMBINED pairs lacking genuine_linked_observation or mixing datasets
        fabricated_pair = pd.concat([
            base_rows,
            pd.DataFrame([{
                "case_id": "FAB-1",
                "evidence_mode": "COMBINED",
                "fake_probability": 0.94,
                "fake_news_confidence": 0.94,
                "bot_probability": 0.91,
                "bot_confidence": 0.91,
                "news_evidence_available": 1,
                "account_evidence_available": 1,
                "base_ground_truth": "fake+bot",
                "base_binary_threat": 1,
                "source_dataset": "Fake.csv+twitter_human_bots_dataset-1.csv",
                "upstream_split_provenance": "unknown",
                "relationship_provenance": "randomly_paired",
                "feature_origin": "real_agent1_and_agent2_paired",
                "moderation_label": "RESTRICT",
                "label_source": "policy_derived",
                "is_synthetic": False,
                "data_origin": "real_model_output",
            }]),
        ], ignore_index=True)
        with pytest.raises(ValueError, match="Fabricated COMBINED rows rejected"):
            validate_real_evidence_meta_dataset(fabricated_pair, require_labels=True, require_human_annotated=False)

    def test_real_evidence_dataset_and_trained_artifact_invariants(self):
        csv_path = resolve_project_path(REAL_EVIDENCE_DATASET_DEFAULT_PATH)
        model_path = resolve_project_path(DEFAULT_REAL_EVIDENCE_META_MODEL_PATH)
        assert os.path.exists(csv_path), "Expected real evidence dataset CSV."
        assert os.path.exists(model_path), "Expected real evidence model joblib."

        df = pd.read_csv(csv_path)
        assert len(df) == 14428
        assert df["evidence_mode"].value_counts().to_dict() == {"NEWS_ONLY": 8812, "ACCOUNT_ONLY": 5616}
        assert set(df["label_source"].unique()) == {"policy_derived"}
        assert (df["is_synthetic"] == False).all()
        assert (df.loc[df["evidence_mode"] == "NEWS_ONLY", "upstream_split_provenance"] == "unknown").all()
        assert (df.loc[df["evidence_mode"] == "ACCOUNT_ONLY", "upstream_split_provenance"] == "verified_heldout_test").all()

        loaded = MetaLogisticRegression.load(model_path)
        assert loaded.is_fitted_ is True
        assert loaded.is_evidence_aware is True
        assert loaded.feature_names == EVIDENCE_FEATURE_COLUMNS
        assert loaded.trained_on_combined_empirical is False
        assert loaded.learned_classes_ == ("APPROVE", "REVIEW")
        assert "RESTRICT" not in loaded.learned_classes_
        assert loaded.provenance_metadata["component_c_learned_classes"] == ["APPROVE", "REVIEW"]
        assert isinstance(loaded.news_calibrator, ModalityCalibrationLogReg) and loaded.news_calibrator.is_fitted_
        assert isinstance(loaded.account_calibrator, ModalityCalibrationLogReg) and loaded.account_calibrator.is_fitted_

        # Single-signal evidence NEVER produces RESTRICT across full [0, 1] sweep,
        # and Component C predict_from_outputs never presents RESTRICT as a learned class.
        news_out_sample = {"prediction": "fake", "confidence": 0.99, "scores": {"fake": 0.99, "real": 0.01}}
        single_res = loaded.predict_from_outputs(news_out_sample, None)
        assert single_res["learned_classes"] == ["APPROVE", "REVIEW"]
        assert set(single_res["probabilities"].keys()) == {"APPROVE", "REVIEW"}
        assert "RESTRICT" not in single_res["probabilities"]

        acc_out_sample = {"prediction": "bot", "confidence": 0.99, "scores": {"bot": 0.99, "human": 0.01}}
        acc_res = loaded.predict_from_outputs(None, acc_out_sample)
        assert acc_res["learned_classes"] == ["APPROVE", "REVIEW"]
        assert set(acc_res["probabilities"].keys()) == {"APPROVE", "REVIEW"}
        assert "RESTRICT" not in acc_res["probabilities"]

        news_grid = pd.DataFrame([
            extract_evidence_features(
                {"prediction": "fake" if p >= 0.5 else "real", "confidence": max(p, 1.0 - p), "scores": {"fake": p, "real": 1.0 - p}},
                None,
            )
            for p in np.linspace(0.0, 1.0, 41)
        ])
        news_preds = loaded.predict(news_grid)
        assert "RESTRICT" not in set(news_preds)

        acc_grid = pd.DataFrame([
            extract_evidence_features(
                None,
                {"prediction": "bot" if p >= 0.5 else "human", "confidence": max(p, 1.0 - p), "scores": {"bot": p, "human": 1.0 - p}},
            )
            for p in np.linspace(0.0, 1.0, 41)
        ])
        acc_preds = loaded.predict(acc_grid)
        assert set(acc_preds) == {"REVIEW"}

        # Verify normalized text_group_id and source_record_id zero-overlap across splits
        df["meta_split"] = assign_meta_splits(df, random_state=42)
        news_df = df[df["evidence_mode"] == "NEWS_ONLY"]
        assert news_df["text_group_id"].nunique() == len(news_df) == 8812
        tr_g = set(news_df.loc[news_df["meta_split"] == "meta_train", "text_group_id"])
        va_g = set(news_df.loc[news_df["meta_split"] == "meta_val", "text_group_id"])
        te_g = set(news_df.loc[news_df["meta_split"] == "meta_test", "text_group_id"])
        assert len(tr_g & va_g) == 0
        assert len(tr_g & te_g) == 0
        assert len(va_g & te_g) == 0

        acc_df = df[df["evidence_mode"] == "ACCOUNT_ONLY"]
        assert acc_df["source_record_id"].nunique() == len(acc_df) == 5616
        tr_a = set(acc_df.loc[acc_df["meta_split"] == "meta_train", "source_record_id"])
        va_a = set(acc_df.loc[acc_df["meta_split"] == "meta_val", "source_record_id"])
        te_a = set(acc_df.loc[acc_df["meta_split"] == "meta_test", "source_record_id"])
        assert len(tr_a & va_a) == 0
        assert len(tr_a & te_a) == 0
        assert len(va_a & te_a) == 0

    def test_account_only_policy_and_disjoint_calibrator_splits(self):
        # Account-only HUMAN, BOT, and uncertain all map strictly to REVIEW
        assert derive_policy_moderation_label(
            news_evidence_available=0, account_evidence_available=1,
            bot_probability=0.01, bot_confidence=0.99,
        ) == "REVIEW"
        assert derive_policy_moderation_label(
            news_evidence_available=0, account_evidence_available=1,
            bot_probability=0.99, bot_confidence=0.99,
        ) == "REVIEW"

        # NEWS_ONLY policy label depends strictly on inference-time evidence (not GT)
        assert derive_policy_moderation_label(
            news_evidence_available=1, account_evidence_available=0,
            fake_probability=0.04, fake_news_confidence=0.96,
        ) == "APPROVE"
        assert derive_policy_moderation_label(
            news_evidence_available=1, account_evidence_available=0,
            fake_probability=0.25, fake_news_confidence=0.75,
        ) == "REVIEW"
        assert derive_policy_moderation_label(
            news_evidence_available=1, account_evidence_available=0,
            fake_probability=0.96, fake_news_confidence=0.96,
        ) == "REVIEW"

        # Verify normalized text dedup & group splitting keeps identical texts together
        assert normalize_article_text("  Hello   WORLD\n\tTest ") == "hello world test"
        cleaned_news, news_stats = load_cleaned_agent1_news_dataframe()
        assert news_stats["cleaned_total_rows"] == 38637
        assert cleaned_news["text_group_id"].nunique() == 38637

        # Verify assign_meta_splits keeps duplicate text_group_id rows in the same split
        csv_path = resolve_project_path(REAL_EVIDENCE_DATASET_DEFAULT_PATH)
        small = pd.concat([
            pd.read_csv(csv_path).query("evidence_mode == 'NEWS_ONLY'").head(60),
            pd.read_csv(csv_path).query("evidence_mode == 'ACCOUNT_ONLY'").head(60),
        ], ignore_index=True)
        dup_row = small.iloc[[0]].copy()
        dup_row["case_id"] = "DUP-TEST-1"
        small_with_dup = pd.concat([small, dup_row], ignore_index=True)
        dup_splits = assign_meta_splits(small_with_dup, random_state=42)
        same_grp = small_with_dup["text_group_id"] == small.loc[0, "text_group_id"]
        assert dup_splits[same_grp].nunique() == 1

        splits = assign_meta_splits(small, random_state=42)
        assert set(splits.unique()) == {"meta_train", "meta_val", "meta_test"}
        rep = train_real_evidence_agent3(small, save_artifact=False, random_state=42)
        assert rep["combined_training_records"] == 0
        assert rep["combined_mode_basis"] == "explicit_policy_on_calibrated_outputs"
        assert rep["component_c_learned_classes"] == ["APPROVE", "REVIEW"]

