"""
train_meta_classifier.py
------------------------
Training/evaluation entrypoint for Agent 3's Logistic Regression models.

Two modes:
  1. Legacy coupled mode (`train_from_csv` / `train_from_dataframe`): unchanged
     behaviour for datasets with the 6 coupled META_FEATURE_COLUMNS.
  2. Real-evidence mode (`train_real_evidence_agent3`, CLI `--real-evidence`):
     trains, on REAL frozen Agent 1 / Agent 2 predictions only,
       A. News calibration Logistic Regression       (ground truth: Fake/Real)
       B. Account calibration Logistic Regression    (ground truth: Bot/Human)
       C. Separate-evidence moderation Logistic Regression (`policy_derived` labels)
     Every modality is split into meta-train / meta-val / meta-test BEFORE any model is
     fitted; calibrators and the moderation model are fitted on meta-train only.

Honesty rules:
  - `policy_derived` labels are rule-generated, never human moderation ground truth.
  - Agent 1 upstream split provenance is `unknown`: news metrics are NOT an unbiased
    test of Agent 1 and are reported as `potentially_overlapping_with_agent1_training`.
  - No COMBINED training rows exist unless genuinely linked data is supplied.
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedShuffleSplit, train_test_split

from src.data.evidence_meta_dataset import normalize_article_text
from src.data.meta_dataset import (
    validate_meta_features_dataset,
    validate_raw_meta_dataset,
    validate_real_evidence_meta_dataset,
)
from src.evaluation.compare_models import compare_rule_vs_logreg, evaluate_meta_classifier
from src.features.meta_features import build_meta_features_dataframe, infer_evidence_mode
from src.models.logistic_regression import (
    DEFAULT_META_MODEL_PATH,
    DEFAULT_REAL_EVIDENCE_META_MODEL_PATH,
    EVIDENCE_FEATURE_COLUMNS,
    META_FEATURE_COLUMNS,
    MetaLogisticRegression,
    ModalityCalibrationLogReg,
)
from src.moderation.decision_engine import SupervisorAgent
from src.utils.helpers import resolve_project_path


# ---------------------------------------------------------------------------
# Legacy coupled-schema training (unchanged behaviour)
# ---------------------------------------------------------------------------

def _split_train_test(df: pd.DataFrame, test_size: float = 0.20, random_state: int = 42):
    y = df["moderation_label"].astype(str).str.strip().str.upper().to_numpy()
    if "source_text_id" in df.columns and "source_account_id" in df.columns:
        groups = (df["source_text_id"].astype(str) + "::" + df["source_account_id"].astype(str)).to_numpy()
        n_groups = len(np.unique(groups))
        n_splits = max(2, int(round(1.0 / test_size)))
        if n_groups >= n_splits and n_groups < len(df):
            sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            train_idx, test_idx = next(sgkf.split(df, y, groups))
            return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, y))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def _evaluate_split(model, split_df, rule_supervisor):
    X_split = split_df[list(META_FEATURE_COLUMNS)]
    y_true = split_df["moderation_label"].astype(str).str.strip().str.upper().tolist()
    y_pred = model.predict(X_split).tolist()
    y_proba = model.predict_proba(X_split)

    rule_preds = []
    for _, row in split_df.iterrows():
        p_fake = float(row["fake_probability"])
        p_bot = float(row["bot_probability"])
        fn_out = {
            "agent": "fake_news",
            "prediction": "fake" if p_fake >= 0.5 else "real",
            "confidence": max(p_fake, 1.0 - p_fake),
            "scores": {"fake": p_fake, "real": 1.0 - p_fake},
            "raw_class": 0 if p_fake >= 0.5 else 1,
        }
        bot_out = {
            "agent": "bot_detection",
            "prediction": "bot" if p_bot >= 0.5 else "human",
            "confidence": max(p_bot, 1.0 - p_bot),
            "scores": {"bot": p_bot, "human": 1.0 - p_bot},
            "raw_class": 1 if p_bot >= 0.5 else 0,
        }
        rule_preds.append(rule_supervisor.evaluate(fn_out, bot_out)["decision"])

    metrics = evaluate_meta_classifier(y_true, y_pred, y_proba=y_proba)
    comparison = compare_rule_vs_logreg(y_true=y_true, rule_preds=rule_preds,
                                        logreg_preds=y_pred, logreg_proba=y_proba)
    return metrics, comparison


def train_from_dataframe(
    df: pd.DataFrame,
    output_model_path: str = DEFAULT_META_MODEL_PATH,
    test_size: float = 0.20,
    val_size: float = 0.0,
    random_state: int = 42,
    allow_synthetic: bool = False,
    C: float = 1.0,
    fake_news_detector=None,
    bot_detector=None,
    save_artifact: bool = True,
) -> dict:
    """Train the legacy coupled-schema MetaLogisticRegression (6 meta-features)."""
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be in (0, 1), got {test_size}.")
    if not (0.0 <= val_size < 1.0) or (test_size + val_size) >= 1.0:
        raise ValueError(
            f"val_size and test_size must be non-negative and sum to < 1.0 "
            f"(got val_size={val_size}, test_size={test_size})."
        )

    if all(col in df.columns for col in EVIDENCE_FEATURE_COLUMNS) and not all(
        col in df.columns for col in META_FEATURE_COLUMNS
    ):
        raise ValueError(
            "Evidence-schema datasets must be trained with train_real_evidence_agent3() "
            "(or CLI --real-evidence), not the legacy coupled trainer."
        )

    has_meta_cols = all(col in df.columns for col in META_FEATURE_COLUMNS)
    require_human = not allow_synthetic

    if has_meta_cols:
        meta_df = validate_meta_features_dataset(
            df, require_labels=True, require_human_annotated=require_human, require_all_classes=True,
        )
    else:
        validate_raw_meta_dataset(df, require_labels=True, require_human_annotated=require_human)
        meta_df = build_meta_features_dataframe(
            df, fake_news_detector=fake_news_detector, bot_detector=bot_detector,
            require_labels=True, require_human_annotated=require_human,
        )
        validate_meta_features_dataset(
            meta_df, require_labels=True, require_human_annotated=require_human, require_all_classes=True,
        )

    train_val_df, test_df = _split_train_test(meta_df, test_size=test_size, random_state=random_state)
    val_df = None
    if val_size > 0.0:
        rel_val_size = val_size / (1.0 - test_size)
        train_df, val_df = _split_train_test(train_val_df, test_size=rel_val_size, random_state=random_state + 1)
    else:
        train_df = train_val_df

    X_train = train_df[list(META_FEATURE_COLUMNS)]
    y_train = train_df["moderation_label"].astype(str).str.strip().str.upper().tolist()

    model = MetaLogisticRegression(C=C, random_state=random_state)
    model.fit(X_train, y_train)

    rule_supervisor = SupervisorAgent()
    test_metrics, test_comparison = _evaluate_split(model, test_df, rule_supervisor)
    val_metrics = val_comparison = None
    if val_df is not None:
        val_metrics, val_comparison = _evaluate_split(model, val_df, rule_supervisor)

    if save_artifact:
        model.save(output_model_path)

    is_synth = bool(
        allow_synthetic
        or (meta_df["label_source"].astype(str).str.strip().str.lower() != "human_annotated").any()
        or ("is_synthetic" in meta_df.columns and meta_df["is_synthetic"].astype(bool).any())
        or ("data_origin" in meta_df.columns
            and (meta_df["data_origin"].astype(str).str.strip().str.lower() == "synthetic").any())
    )

    return {
        "n_total": len(meta_df),
        "n_train": len(train_df),
        "n_val": len(val_df) if val_df is not None else 0,
        "n_test": len(test_df),
        "is_synthetic": is_synth,
        "evaluation_scope": "SYNTHETIC" if is_synth else "HUMAN_ANNOTATED",
        "label_sources": sorted(meta_df["label_source"].astype(str).unique().tolist()),
        "data_origins": (sorted(meta_df["data_origin"].astype(str).unique().tolist())
                         if "data_origin" in meta_df.columns else []),
        "val_metrics": val_metrics,
        "val_comparison": val_comparison,
        "metrics": test_metrics,
        "comparison": test_comparison,
        "model_path": output_model_path if save_artifact else None,
    }


def train_from_csv(
    input_csv_path: str,
    output_model_path: str = DEFAULT_META_MODEL_PATH,
    test_size: float = 0.20,
    val_size: float = 0.0,
    random_state: int = 42,
    allow_synthetic: bool = False,
    C: float = 1.0,
) -> dict:
    """Load a legacy coupled-schema CSV from disk, validate strictly, and train."""
    resolved_in = resolve_project_path(input_csv_path)
    if not os.path.exists(resolved_in):
        raise FileNotFoundError(
            f"Meta-Dataset CSV not found at '{input_csv_path}'. "
            "Provide a valid labeled Meta-Dataset CSV before running training."
        )
    df = pd.read_csv(resolved_in)
    return train_from_dataframe(
        df, output_model_path=output_model_path, test_size=test_size, val_size=val_size,
        random_state=random_state, allow_synthetic=allow_synthetic, C=C, save_artifact=True,
    )


# ---------------------------------------------------------------------------
# Real-evidence training (Components A, B, C)
# ---------------------------------------------------------------------------

def _resolve_split_groups(sub: pd.DataFrame, mode: str) -> pd.Series:
    """Resolve leakage-safe group keys per evidence mode."""
    if mode == "NEWS_ONLY":
        if "text_group_id" in sub.columns and sub["text_group_id"].notna().all():
            return sub["text_group_id"].astype(str)
        if "text" in sub.columns and sub["text"].notna().all():
            return sub["text"].map(normalize_article_text)
    if "source_record_id" in sub.columns and sub["source_record_id"].notna().all():
        return sub["source_record_id"].astype(str)
    return pd.Series([f"row_{i}" for i in sub.index], index=sub.index, dtype=object)


def _safe_group_two_way_split(
    groups: np.ndarray,
    strata: np.ndarray,
    train_size: float,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Split unique group IDs with best-effort stratification, documenting fallbacks."""
    _, counts = np.unique(strata, return_counts=True)
    if len(counts) >= 2 and (counts >= 2).all():
        g_tr, g_rest = train_test_split(
            groups, train_size=train_size, random_state=random_state, stratify=strata,
        )
        return g_tr, g_rest, "stratified"
    g_tr, g_rest = train_test_split(
        groups, train_size=train_size, random_state=random_state, stratify=None,
    )
    return g_tr, g_rest, "unstratified_insufficient_group_counts"


def assign_meta_splits(
    df: pd.DataFrame,
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    random_state: int = 42,
) -> pd.Series:
    """
    Assign `meta_train` / `meta_val` / `meta_test` per evidence mode at the group level
    so identical normalized article texts (`text_group_id`) or account IDs
    (`source_record_id`) can never appear in more than one split.

    Preserves (base_ground_truth, moderation_label) stratification where possible,
    falling back gracefully to base_ground_truth or unstratified group splitting when
    exact stratification is impossible (never mixing a group across splits).
    """
    split = pd.Series("meta_train", index=df.index, dtype=object)
    val_rel = val_frac / (1.0 - train_frac)

    for mode, sub in df.groupby("evidence_mode"):
        groups = _resolve_split_groups(sub, str(mode))
        group_df = pd.DataFrame({
            "group": groups.to_numpy(),
            "joint": (sub["base_ground_truth"].astype(str) + "::" + sub["moderation_label"].astype(str)).to_numpy(),
            "base": sub["base_ground_truth"].astype(str).to_numpy(),
        }).drop_duplicates(subset=["group"], keep="first").reset_index(drop=True)

        uniq_groups = group_df["group"].to_numpy()
        strat = group_df["joint"].to_numpy()
        _, joint_counts = np.unique(strat, return_counts=True)
        if len(joint_counts) < 2 or (joint_counts < 3).any():
            strat = group_df["base"].to_numpy()

        tr_groups, rest_groups, _ = _safe_group_two_way_split(
            uniq_groups, strat, train_size=train_frac, random_state=random_state,
        )
        rest_mask = group_df["group"].isin(set(rest_groups)).to_numpy()
        rest_strat = group_df.loc[rest_mask, "joint"].to_numpy()
        _, rest_counts = np.unique(rest_strat, return_counts=True)
        if len(rest_counts) < 2 or (rest_counts < 2).any():
            rest_strat = group_df.loc[rest_mask, "base"].to_numpy()

        val_groups, test_groups, _ = _safe_group_two_way_split(
            group_df.loc[rest_mask, "group"].to_numpy(),
            rest_strat,
            train_size=val_rel,
            random_state=random_state + 1,
        )

        val_set = set(val_groups)
        test_set = set(test_groups)
        is_val = groups.isin(val_set)
        is_test = groups.isin(test_set)
        split.loc[sub.index[is_val]] = "meta_val"
        split.loc[sub.index[is_test]] = "meta_test"

    return split


def _binary_metrics(y_true: np.ndarray, p_threat: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    p = np.clip(np.asarray(p_threat, dtype=float), 1e-6, 1 - 1e-6)
    pred = (p >= 0.5).astype(int)
    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, p)), 4),
        "brier": round(float(brier_score_loss(y_true, p)), 4),
        "log_loss": round(float(log_loss(y_true, p, labels=[0, 1])), 4),
    }


def _fit_and_evaluate_calibrator(
    sub: pd.DataFrame, prob_col: str, conf_col: str, modality: str, provenance: str, random_state: int,
) -> tuple[ModalityCalibrationLogReg, dict[str, Any]]:
    tr = sub[sub["meta_split"] == "meta_train"]
    cal = ModalityCalibrationLogReg(modality=modality, random_state=random_state,
                                    upstream_split_provenance=provenance)
    cal.fit(tr[prob_col].to_numpy(), tr[conf_col].to_numpy(), tr["base_binary_threat"].to_numpy())

    report: dict[str, Any] = {"upstream_split_provenance": provenance, "n_meta_train": int(len(tr))}
    for name in ("meta_val", "meta_test"):
        ev = sub[sub["meta_split"] == name]
        y = ev["base_binary_threat"].to_numpy()
        raw = ev[prob_col].to_numpy()
        calibrated = cal.predict_threat_proba(raw, ev[conf_col].to_numpy())
        report[name] = {
            "uncalibrated_agent_output": _binary_metrics(y, raw),
            "calibrated": _binary_metrics(y, calibrated),
        }
    return cal, report


def train_real_evidence_agent3(
    df: pd.DataFrame,
    output_model_path: str = DEFAULT_REAL_EVIDENCE_META_MODEL_PATH,
    random_state: int = 42,
    C: float = 1.0,
    save_artifact: bool = True,
) -> dict[str, Any]:
    """Train Components A, B, and C on real frozen-agent predictions (no synthetic rows)."""
    df = validate_real_evidence_meta_dataset(
        df, require_labels=True, require_human_annotated=False, reject_synthetic_predictions=True,
    ).reset_index(drop=True)
    for col in ("base_ground_truth", "base_binary_threat", "evidence_mode", "upstream_split_provenance"):
        if col not in df.columns:
            raise ValueError(f"Real-evidence training requires column '{col}'.")
    if (df["label_source"].astype(str).str.lower() != "policy_derived").any():
        raise ValueError("Real-evidence training expects label_source='policy_derived' for every row.")

    df["meta_split"] = assign_meta_splits(df, random_state=random_state)

    news = df[df["evidence_mode"] == "NEWS_ONLY"]
    acc = df[df["evidence_mode"] == "ACCOUNT_ONLY"]
    if news.empty or acc.empty:
        raise ValueError("Both NEWS_ONLY and ACCOUNT_ONLY real records are required.")
    news_prov = ",".join(sorted(news["upstream_split_provenance"].astype(str).unique()))
    acc_prov = ",".join(sorted(acc["upstream_split_provenance"].astype(str).unique()))

    news_cal, news_report = _fit_and_evaluate_calibrator(
        news, "fake_probability", "fake_news_confidence", "news", news_prov, random_state)
    acc_cal, acc_report = _fit_and_evaluate_calibrator(
        acc, "bot_probability", "bot_confidence", "account", acc_prov, random_state)
    news_report["evaluation_caveat"] = (
        "Agent 1 upstream split is unknown; records may overlap Agent 1 training data. "
        "These metrics are NOT an unbiased test of Agent 1."
    )
    acc_report["evaluation_caveat"] = (
        "Verified Agent 2 held-out records; calibrator fitted on meta-train only and "
        "evaluated on disjoint meta-val / meta-test."
    )

    # Component C: separate-evidence moderation Logistic Regression (policy_derived labels)
    train_df = df[df["meta_split"] == "meta_train"]
    model = MetaLogisticRegression.create_evidence_aware(C=C, random_state=random_state)
    model.fit(train_df[list(EVIDENCE_FEATURE_COLUMNS)],
              train_df["moderation_label"].astype(str).str.upper().tolist())
    model.news_calibrator = news_cal
    model.account_calibrator = acc_cal
    model.trained_on_combined_empirical = bool(
        ((df["news_evidence_available"] == 1) & (df["account_evidence_available"] == 1)).any()
    )
    model.provenance_metadata = {
        "label_source": "policy_derived",
        "label_note": (
            "Rule-generated labels computed strictly from inference-time evidence "
            "features; NOT human moderation ground truth."
        ),
        "news_upstream_split_provenance": news_prov,
        "account_upstream_split_provenance": acc_prov,
        "component_c_learned_classes": list(model.learned_classes_),
        "n_combined_training_records": int(((df["news_evidence_available"] == 1)
                                            & (df["account_evidence_available"] == 1)).sum()),
        "combined_mode_basis": (
            "learned" if model.trained_on_combined_empirical
            else "explicit_policy_on_calibrated_outputs"
        ),
        "n_news_records": int(len(news)),
        "n_account_records": int(len(acc)),
    }

    rule = SupervisorAgent()
    moderation_report: dict[str, Any] = {}
    for split_name in ("meta_val", "meta_test"):
        ev = df[df["meta_split"] == split_name]
        y_true = ev["moderation_label"].astype(str).str.upper().tolist()
        y_pred = model.predict(ev[list(EVIDENCE_FEATURE_COLUMNS)]).tolist()
        rule_preds = []
        for _, r in ev.iterrows():
            fn_out = bot_out = None
            if int(r["news_evidence_available"]) == 1:
                pf, cf = float(r["fake_probability"]), float(r["fake_news_confidence"])
                fn_out = {"agent": "fake_news", "prediction": "fake" if pf >= 0.5 else "real",
                          "confidence": cf, "scores": {"fake": pf, "real": 1 - pf}, "raw_class": 0 if pf >= 0.5 else 1}
            if int(r["account_evidence_available"]) == 1:
                pb, cb = float(r["bot_probability"]), float(r["bot_confidence"])
                bot_out = {"agent": "bot_detection", "prediction": "bot" if pb >= 0.5 else "human",
                           "confidence": cb, "scores": {"bot": pb, "human": 1 - pb}, "raw_class": 1 if pb >= 0.5 else 0}
            rule_preds.append(rule.evaluate_evidence(fn_out, bot_out)["decision"])
        per_mode = {}
        for mode, sub in ev.groupby("evidence_mode"):
            m_idx = [list(ev.index).index(i) for i in sub.index]
            per_mode[mode] = {
                "n": int(len(sub)),
                "logreg_agreement_with_policy_label": round(
                    float(np.mean([y_true[i] == y_pred[i] for i in m_idx])), 4),
                "rule_baseline_agreement_with_policy_label": round(
                    float(np.mean([y_true[i] == rule_preds[i] for i in m_idx])), 4),
                "restrict_predictions": int(sum(y_pred[i] == "RESTRICT" for i in m_idx)),
            }
        moderation_report[split_name] = {
            "n": int(len(ev)),
            "label_counts": pd.Series(y_true).value_counts().to_dict(),
            "logreg_agreement_with_policy_label": round(float(np.mean([a == b for a, b in zip(y_true, y_pred)])), 4),
            "rule_baseline_agreement_with_policy_label": round(float(np.mean([a == b for a, b in zip(y_true, rule_preds)])), 4),
            "restrict_predictions": int(sum(p == "RESTRICT" for p in y_pred)),
            "per_evidence_mode": per_mode,
            "scope": "POLICY_DERIVED - agreement with rule-generated labels, not human moderation accuracy",
        }

    split_class_distributions: dict[str, Any] = {}
    for (mode, sp), sub in df.groupby(["evidence_mode", "meta_split"]):
        split_class_distributions.setdefault(str(mode), {})[str(sp)] = {
            "n": int(len(sub)),
            "base_ground_truth": sub["base_ground_truth"].value_counts().to_dict(),
            "moderation_label": sub["moderation_label"].value_counts().to_dict(),
        }

    if save_artifact:
        model.save(output_model_path)

    return {
        "split_counts": df.groupby(["evidence_mode", "meta_split"]).size().unstack(fill_value=0).to_dict("index"),
        "split_class_distributions": split_class_distributions,
        "label_counts": df["moderation_label"].value_counts().to_dict(),
        "component_c_learned_classes": list(model.learned_classes_),
        "news_calibration": news_report,
        "account_calibration": acc_report,
        "moderation": moderation_report,
        "combined_training_records": model.provenance_metadata["n_combined_training_records"],
        "combined_mode_basis": model.provenance_metadata["combined_mode_basis"],
        "model_path": output_model_path if save_artifact else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Agent 3 Logistic Regression models.")
    parser.add_argument("--input", required=True, help="Path to Meta-Dataset CSV.")
    parser.add_argument("--output-model", default=None)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--test-size", type=float, default=0.20)
    parser.add_argument("--val-size", type=float, default=0.0)
    parser.add_argument("--real-evidence", action="store_true",
                        help="Train Components A/B/C on real-prediction evidence CSV (policy_derived labels).")
    args = parser.parse_args()

    try:
        if args.real_evidence:
            df = pd.read_csv(resolve_project_path(args.input))
            for c in ("fake_probability", "fake_news_confidence", "bot_probability", "bot_confidence"):
                df[c] = df[c].astype(float)
            report = train_real_evidence_agent3(
                df,
                output_model_path=args.output_model or DEFAULT_REAL_EVIDENCE_META_MODEL_PATH,
                random_state=args.random_state, C=args.C,
            )
            import json
            print(json.dumps(report, indent=2, default=str))
            return 0
        report = train_from_csv(
            args.input, output_model_path=args.output_model or DEFAULT_META_MODEL_PATH,
            test_size=args.test_size, val_size=args.val_size, random_state=args.random_state,
            allow_synthetic=False, C=args.C,
        )
    except (FileNotFoundError, ValueError, TypeError) as exc:
        print(f"[train_meta_classifier] Aborted: {exc}", file=sys.stderr)
        return 1

    scope_tag = "[SYNTHETIC EVALUATION - PROOF OF CONCEPT ONLY]" if report["is_synthetic"] else "[LABELED EVALUATION]"
    print(f"[train_meta_classifier] {scope_tag} Train={report['n_train']}, Val={report['n_val']}, Test={report['n_test']}")
    print(f"  Accuracy : {report['metrics']['accuracy']:.4f}")
    print(f"  Macro F1 : {report['metrics']['macro_f1']:.4f}")
    print(f"  Saved to : {report['model_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
