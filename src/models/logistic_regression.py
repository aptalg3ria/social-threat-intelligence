"""
src/models/logistic_regression.py
---------------------------------
Agent 3 Logistic Regression Models (Separate-Evidence & Modality Calibration).

Implements the three Logistic Regression components required for Evidence-Aware
Moderation without synthetic probabilities:
  A. News Calibration Logistic Regression (`ModalityCalibrationLogReg`)
     - Calibrates frozen Agent 1 `(fake_probability, fake_news_confidence)` against
       real `Fake/Real` ground-truth labels on Meta-Train only.
  B. Account Calibration Logistic Regression (`ModalityCalibrationLogReg`)
     - Calibrates frozen Agent 2 `(bot_probability, bot_confidence)` against
       real held-out `Bot/Human` ground-truth labels on Meta-Train only.
  C. Separate-Evidence Moderation Logistic Regression (`MetaLogisticRegression`)
     - Consumes the 6-field `EVIDENCE_FEATURE_COLUMNS` schema with explicit
       availability masks (`news_evidence_available`, `account_evidence_available`),
       expanded into 11 basis features via `EvidenceBasisTransformer`, ensuring
       missing evidence is never confused with a 0.0 probability.
     - Exposes `learned_classes_` reflecting only the classes actually observed
       during training (e.g., `("APPROVE", "REVIEW")` when trained on real
       single-modality data without genuine paired `RESTRICT` records).
     - Active artifact path: `models/saved/meta_logreg_real_evidence.joblib`.
"""

from __future__ import annotations

import inspect
import logging
import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.utils.helpers import load_model, resolve_project_path, save_model


logger = logging.getLogger(__name__)

META_CLASSES: tuple[str, ...] = ("APPROVE", "REVIEW", "RESTRICT")
CLASS_TO_ID: dict[str, int] = {label: idx for idx, label in enumerate(META_CLASSES)}
ID_TO_CLASS: dict[int, str] = {idx: label for idx, label in enumerate(META_CLASSES)}

# Legacy 6-feature coupled schema (preserved for backward compatibility)
META_FEATURE_COLUMNS: tuple[str, ...] = (
    "fake_probability",
    "bot_probability",
    "fake_news_confidence",
    "bot_confidence",
    "min_agent_confidence",
    "threat_interaction",
)

# Unified 6-field Separate-Evidence schema with explicit availability masks
EVIDENCE_FEATURE_COLUMNS: tuple[str, ...] = (
    "fake_probability",
    "fake_news_confidence",
    "bot_probability",
    "bot_confidence",
    "news_evidence_available",
    "account_evidence_available",
)

DEFAULT_META_MODEL_PATH = "models/saved/meta_logreg_model.joblib"
DEFAULT_REAL_EVIDENCE_META_MODEL_PATH = "models/saved/meta_logreg_real_evidence.joblib"
DEFAULT_EVIDENCE_META_MODEL_PATH = DEFAULT_REAL_EVIDENCE_META_MODEL_PATH


def _build_sklearn_logreg(
    C: float = 1.0,
    class_weight: str | dict | None = "balanced",
    max_iter: int = 1000,
    random_state: int = 42,
) -> LogisticRegression:
    """Instantiate LogisticRegression compatibly across scikit-learn 1.6 through 1.9+."""
    sig = inspect.signature(LogisticRegression.__init__)
    lr_kwargs: dict[str, Any] = {
        "C": C,
        "solver": "lbfgs",
        "class_weight": class_weight,
        "max_iter": max_iter,
        "random_state": random_state,
    }
    penalty_param = sig.parameters.get("penalty")
    if penalty_param is not None and penalty_param.default == "deprecated":
        lr_kwargs["l1_ratio"] = 0.0
    return LogisticRegression(**lr_kwargs)


def _patch_loaded_sklearn_logreg(clf: Any) -> None:
    """Normalize cross-version LogisticRegression attributes in memory without touching disk."""
    if clf is None:
        return
    sig = inspect.signature(LogisticRegression.__init__)
    if "multi_class" in sig.parameters and not hasattr(clf, "multi_class"):
        clf.multi_class = "auto"
    penalty_param = sig.parameters.get("penalty")
    if (
        penalty_param is not None
        and penalty_param.default != "deprecated"
        and getattr(clf, "penalty", None) == "deprecated"
    ):
        clf.penalty = "l2"


def _extract_single_agent_prob_and_conf(
    output: dict[str, Any],
    agent_label: str,
    threat_key: str,
    legacy_score_key: str | None = None,
) -> tuple[float, float]:
    """Extract validated (threat_probability, confidence) from an available agent dict."""
    if not isinstance(output, dict):
        raise TypeError(f"{agent_label} must be a dict when provided, got {type(output).__name__}.")

    scores = output.get("scores") or {}
    if threat_key in scores and scores[threat_key] is not None:
        prob = float(scores[threat_key])
    elif legacy_score_key and legacy_score_key in output and output[legacy_score_key] is not None:
        prob = float(output[legacy_score_key])
    else:
        pred = str(output.get("prediction", "")).strip().lower()
        conf_raw = float(output["confidence"])
        prob = conf_raw if pred == threat_key else (1.0 - conf_raw)

    if math.isnan(prob) or math.isinf(prob):
        raise ValueError(f"{agent_label} produced NaN/Inf probability.")
    prob = float(np.clip(prob, 0.0, 1.0))

    raw_conf = output.get("confidence", max(prob, 1.0 - prob))
    conf = float(raw_conf)
    if math.isnan(conf) or math.isinf(conf):
        raise ValueError(f"{agent_label} produced NaN/Inf confidence.")
    conf = float(np.clip(max(conf, max(prob, 1.0 - prob)), 0.5, 1.0))
    return round(prob, 6), round(conf, 6)


def extract_evidence_features(
    fake_news_output: dict[str, Any] | None = None,
    bot_output: dict[str, Any] | None = None,
) -> dict[str, float | int | None]:
    """
    Build the unified 6-field Separate-Evidence dictionary from optional Agent 1
    and optional Agent 2 outputs.

    Missing evidence is represented explicitly with availability mask = 0 and
    probability/confidence = None (never confused with 0.0 probability).
    """
    if fake_news_output is not None:
        p_fake, fn_conf = _extract_single_agent_prob_and_conf(
            fake_news_output,
            agent_label="fake_news_output",
            threat_key="fake",
        )
        news_avail = 1
    else:
        p_fake = None
        fn_conf = None
        news_avail = 0

    if bot_output is not None:
        p_bot, bot_conf = _extract_single_agent_prob_and_conf(
            bot_output,
            agent_label="bot_output",
            threat_key="bot",
            legacy_score_key="bot_score",
        )
        acc_avail = 1
    else:
        p_bot = None
        bot_conf = None
        acc_avail = 0

    return {
        "fake_probability": p_fake,
        "fake_news_confidence": fn_conf,
        "bot_probability": p_bot,
        "bot_confidence": bot_conf,
        "news_evidence_available": news_avail,
        "account_evidence_available": acc_avail,
    }


def extract_meta_features_from_outputs(
    fake_news_output: dict[str, Any],
    bot_output: dict[str, Any],
) -> dict[str, float]:
    """
    Build the legacy 6 non-redundant coupled meta-features when both Agent 1 and
    Agent 2 outputs are present. Preserved intact for backward compatibility.
    """
    if not isinstance(fake_news_output, dict):
        raise TypeError("fake_news_output must be a dict.")
    if not isinstance(bot_output, dict):
        raise TypeError("bot_output must be a dict.")

    fn_scores = fake_news_output.get("scores") or {}
    if "fake" in fn_scores:
        p_fake = float(fn_scores["fake"])
    else:
        fn_pred = str(fake_news_output.get("prediction", "")).lower()
        fn_conf = float(fake_news_output["confidence"])
        p_fake = fn_conf if fn_pred == "fake" else (1.0 - fn_conf)

    bot_scores = bot_output.get("scores") or {}
    if "bot" in bot_scores:
        p_bot = float(bot_scores["bot"])
    elif "bot_score" in bot_output:
        p_bot = float(bot_output["bot_score"])
    else:
        bot_pred = str(bot_output.get("prediction", "")).lower()
        bot_conf = float(bot_output["confidence"])
        p_bot = bot_conf if bot_pred == "bot" else (1.0 - bot_conf)

    p_fake = float(np.clip(p_fake, 0.0, 1.0))
    p_bot = float(np.clip(p_bot, 0.0, 1.0))

    fn_conf = float(fake_news_output.get("confidence", max(p_fake, 1.0 - p_fake)))
    bot_conf = float(bot_output.get("confidence", max(p_bot, 1.0 - p_bot)))
    fn_conf = float(np.clip(fn_conf, 0.0, 1.0))
    bot_conf = float(np.clip(bot_conf, 0.0, 1.0))

    return {
        "fake_probability": round(p_fake, 6),
        "bot_probability": round(p_bot, 6),
        "fake_news_confidence": round(fn_conf, 6),
        "bot_confidence": round(bot_conf, 6),
        "min_agent_confidence": round(min(fn_conf, bot_conf), 6),
        "threat_interaction": round(p_fake * p_bot, 6),
    }


class ModalityCalibrationLogReg:
    """
    Binary Logistic Regression probability calibrator for a single frozen detection
    modality (Component A: News Fake/Real; Component B: Account Bot/Human).

    Maps `[clipped_logit(p), threat_probability, confidence]` -> calibrated P(threat)
    using `Pipeline([StandardScaler(), LogisticRegression()])`, fitted strictly on
    the Meta-Train split and evaluated on disjoint Meta-Val / Meta-Test splits.
    """

    def __init__(
        self,
        modality: str,
        C: float = 1.0,
        class_weight: str | dict | None = None,
        max_iter: int = 1000,
        random_state: int = 42,
        upstream_split_provenance: str = "unknown",
    ):
        self.modality = str(modality)
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.random_state = random_state
        self.upstream_split_provenance = upstream_split_provenance
        self.pipeline: Pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", _build_sklearn_logreg(C=C, class_weight=class_weight, max_iter=max_iter, random_state=random_state)),
        ])
        self.is_fitted_: bool = False

    @staticmethod
    def _build_features(probabilities: Sequence[float], confidences: Sequence[float]) -> np.ndarray:
        p = np.asarray(probabilities, dtype=np.float64)
        c = np.asarray(confidences, dtype=np.float64)
        if p.ndim != 1 or c.ndim != 1 or len(p) != len(c):
            raise ValueError("probabilities and confidences must be equal-length 1D sequences.")
        if len(p) == 0:
            raise ValueError("Calibration input arrays cannot be empty.")
        if np.isnan(p).any() or np.isinf(p).any() or np.isnan(c).any() or np.isinf(c).any():
            raise ValueError("Calibration inputs contain NaN or infinite values.")
        p_clip = np.clip(p, 1e-6, 1.0 - 1e-6)
        logit_p = np.log(p_clip / (1.0 - p_clip))
        return np.column_stack([logit_p, p, c])

    def fit(
        self,
        probabilities: Sequence[float],
        confidences: Sequence[float],
        y_true_binary: Sequence[int],
    ) -> "ModalityCalibrationLogReg":
        X = self._build_features(probabilities, confidences)
        y = np.asarray(y_true_binary, dtype=np.int64)
        if len(y) != len(X) or set(np.unique(y)) != {0, 1}:
            raise ValueError(
                f"ModalityCalibrationLogReg ({self.modality}) requires binary labels {{0, 1}} "
                f"matching X length; got unique={np.unique(y).tolist()}."
            )
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", _build_sklearn_logreg(
                C=self.C,
                class_weight=self.class_weight,
                max_iter=self.max_iter,
                random_state=self.random_state,
            )),
        ])
        self.pipeline.fit(X, y)
        self.is_fitted_ = True
        return self

    def predict_threat_proba(
        self,
        probabilities: Sequence[float],
        confidences: Sequence[float],
    ) -> np.ndarray:
        """Return calibrated P(threat=1) array in [0.0, 1.0]."""
        if not self.is_fitted_:
            raise RuntimeError(f"ModalityCalibrationLogReg ({self.modality}) is not fitted.")
        X = self._build_features(probabilities, confidences)
        try:
            proba = self.pipeline.predict_proba(X)[:, 1]
        except AttributeError:
            scaler = self.pipeline.named_steps["scaler"]
            clf = self.pipeline.named_steps["classifier"]
            X_sc = (X - np.asarray(scaler.mean_)) / np.where(np.asarray(scaler.scale_) == 0.0, 1.0, np.asarray(scaler.scale_))
            logits = (X_sc @ np.asarray(clf.coef_).T + np.asarray(clf.intercept_)).ravel()
            proba = 1.0 / (1.0 + np.exp(-np.clip(logits, -500.0, 500.0)))
        return np.clip(proba, 0.0, 1.0)

    def calibrate_single(self, threat_prob: float, confidence: float) -> dict[str, Any]:
        """Calibrate a single `(threat_prob, confidence)` pair."""
        cal_p = float(self.predict_threat_proba([threat_prob], [confidence])[0])
        cal_conf = max(cal_p, 1.0 - cal_p)
        return {
            "calibrated_threat_probability": round(cal_p, 6),
            "calibrated_benign_probability": round(1.0 - cal_p, 6),
            "calibrated_confidence": round(cal_conf, 6),
            "calibrated_is_threat": bool(cal_p >= 0.5),
            "upstream_split_provenance": self.upstream_split_provenance,
        }


def validate_and_prepare_evidence_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """
    Validate a 6-column Separate-Evidence input (DataFrame or 2D array) in order:
      [fake_probability, fake_news_confidence, bot_probability, bot_confidence,
       news_evidence_available, account_evidence_available]

    Enforces:
      - Availability masks must be 0 or 1 (never NaN/None).
      - When mask == 1, corresponding probability in [0, 1] and confidence in [0.5, 1]
        must be finite numbers (never None/NaN).
      - When mask == 0, None/NaN is required (non-null numbers when mask==0 are rejected
        so missing evidence is never conflated with 0.0 probability).
    """
    if isinstance(X, pd.DataFrame):
        missing = [col for col in EVIDENCE_FEATURE_COLUMNS if col not in X.columns]
        if missing:
            raise ValueError(f"Missing required evidence columns: {missing}")
        arr_obj = X[list(EVIDENCE_FEATURE_COLUMNS)].to_numpy(dtype=object)
    else:
        arr_obj = np.asarray(X, dtype=object)
        if arr_obj.ndim != 2 or arr_obj.shape[1] != len(EVIDENCE_FEATURE_COLUMNS):
            raise ValueError(
                f"Expected 2D evidence array with {len(EVIDENCE_FEATURE_COLUMNS)} columns "
                f"{EVIDENCE_FEATURE_COLUMNS}, got shape {arr_obj.shape}."
            )

    n_rows = arr_obj.shape[0]
    if n_rows == 0:
        raise ValueError("Evidence feature matrix X cannot be empty.")

    prepared = np.zeros((n_rows, 6), dtype=np.float64)

    for i in range(n_rows):
        pf_raw, cf_raw, pb_raw, cb_raw, mn_raw, ma_raw = arr_obj[i]

        for m_name, m_val in (
            ("news_evidence_available", mn_raw),
            ("account_evidence_available", ma_raw),
        ):
            if m_val is None or isinstance(m_val, bool):
                raise ValueError(f"Row {i}: '{m_name}' must be integer 0 or 1, got {m_val!r}.")
            try:
                mf = float(m_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Row {i}: '{m_name}' must be 0 or 1, got {m_val!r}.") from exc
            if math.isnan(mf) or mf not in (0.0, 1.0):
                raise ValueError(f"Row {i}: '{m_name}' must be 0 or 1, got {m_val!r}.")

        mn = float(mn_raw)
        ma = float(ma_raw)
        prepared[i, 4] = mn
        prepared[i, 5] = ma

        if mn == 1.0:
            if pf_raw is None or cf_raw is None:
                raise ValueError(
                    f"Row {i}: news_evidence_available=1 requires non-null "
                    "fake_probability and fake_news_confidence."
                )
            pf = float(pf_raw)
            cf = float(cf_raw)
            if math.isnan(pf) or math.isinf(pf) or not (0.0 <= pf <= 1.0):
                raise ValueError(
                    f"Row {i}: fake_probability must lie in [0.0, 1.0], got {pf_raw!r}."
                )
            if math.isnan(cf) or math.isinf(cf) or not (0.5 - 1e-6 <= cf <= 1.0):
                raise ValueError(
                    f"Row {i}: fake_news_confidence must lie in [0.5, 1.0], got {cf_raw!r}."
                )
            prepared[i, 0] = pf
            prepared[i, 1] = min(max(cf, 0.5), 1.0)
        else:
            for col_label, v in (("fake_probability", pf_raw), ("fake_news_confidence", cf_raw)):
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    raise ValueError(
                        f"Row {i}: news_evidence_available=0 requires '{col_label}' to be None/NaN, "
                        f"got {v!r} (refusing to conflate numeric values with unavailable evidence)."
                    )
            prepared[i, 0] = 0.0
            prepared[i, 1] = 0.0

        if ma == 1.0:
            if pb_raw is None or cb_raw is None:
                raise ValueError(
                    f"Row {i}: account_evidence_available=1 requires non-null "
                    "bot_probability and bot_confidence."
                )
            pb = float(pb_raw)
            cb = float(cb_raw)
            if math.isnan(pb) or math.isinf(pb) or not (0.0 <= pb <= 1.0):
                raise ValueError(
                    f"Row {i}: bot_probability must lie in [0.0, 1.0], got {pb_raw!r}."
                )
            if math.isnan(cb) or math.isinf(cb) or not (0.5 - 1e-6 <= cb <= 1.0):
                raise ValueError(
                    f"Row {i}: bot_confidence must lie in [0.5, 1.0], got {cb_raw!r}."
                )
            prepared[i, 2] = pb
            prepared[i, 3] = min(max(cb, 0.5), 1.0)
        else:
            for col_label, v in (("bot_probability", pb_raw), ("bot_confidence", cb_raw)):
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    raise ValueError(
                        f"Row {i}: account_evidence_available=0 requires '{col_label}' to be None/NaN, "
                        f"got {v!r} (refusing to conflate numeric values with unavailable evidence)."
                    )
            prepared[i, 2] = 0.0
            prepared[i, 3] = 0.0

    return prepared


class EvidenceBasisTransformer(BaseEstimator, TransformerMixin):
    """
    Deterministic basis representation for Separate-Evidence Logistic Regression.
    Ensures missing evidence (mask=0) never mimics a 0.0 probability (mask=1, conf=1.0).
    """

    BASIS_NAMES: tuple[str, ...] = (
        "m_news_only",
        "m_acc_only",
        "m_both",
        "masked_fake_prob",
        "masked_fake_conf",
        "news_benign_conf",
        "masked_bot_prob",
        "masked_bot_conf",
        "acc_benign_conf",
        "dual_threat_interaction",
        "dual_min_confidence",
    )

    def fit(self, X: np.ndarray, y: Any = None) -> "EvidenceBasisTransformer":
        self.n_features_in_ = 6
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        pf = arr[:, 0]
        cf = arr[:, 1]
        pb = arr[:, 2]
        cb = arr[:, 3]
        mn = arr[:, 4]
        ma = arr[:, 5]

        m_news_only = mn * (1.0 - ma)
        m_acc_only = (1.0 - mn) * ma
        m_both = mn * ma

        masked_pf = mn * pf
        masked_cf = mn * cf
        news_benign_conf = mn * (1.0 - pf) * cf

        masked_pb = ma * pb
        masked_cb = ma * cb
        acc_benign_conf = ma * (1.0 - pb) * cb

        dual_threat = m_both * pf * pb
        dual_min_conf = m_both * np.minimum(cf, cb)

        return np.column_stack([
            m_news_only,
            m_acc_only,
            m_both,
            masked_pf,
            masked_cf,
            news_benign_conf,
            masked_pb,
            masked_cb,
            acc_benign_conf,
            dual_threat,
            dual_min_conf,
        ])


def _normalize_labels(y: Sequence[str | int]) -> np.ndarray:
    """Convert string or integer moderation labels to integer class IDs (0, 1, 2)."""
    normalized = []
    for item in y:
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            idx = int(item)
            if idx not in ID_TO_CLASS:
                raise ValueError(f"Invalid integer label {idx}; expected 0, 1, or 2.")
            normalized.append(idx)
        elif isinstance(item, str):
            key = item.strip().upper()
            if key not in CLASS_TO_ID:
                raise ValueError(
                    f"Invalid string label {item!r}; expected one of {META_CLASSES}."
                )
            normalized.append(CLASS_TO_ID[key])
        else:
            raise ValueError(f"Unsupported label type: {type(item).__name__}.")
    return np.asarray(normalized, dtype=np.int64)


class MetaLogisticRegression:
    """
    Scikit-learn Logistic Regression moderation classifier for Agent 3.

    When trained in Separate-Evidence mode on real predictions:
      - `self.pipeline` holds Component C (Separate-Evidence Moderation Logistic Regression)
      - `self.news_calibrator` holds Component A (`ModalityCalibrationLogReg` for Agent 1)
      - `self.account_calibrator` holds Component B (`ModalityCalibrationLogReg` for Agent 2)
      - `self.trained_on_combined_empirical` records whether genuine linked COMBINED
        observations were present during training (`False` when trained strictly on
        unlinked real Agent 1 + Agent 2 datasets).
    """

    def __init__(
        self,
        C: float = 1.0,
        class_weight: str | dict | None = "balanced",
        max_iter: int = 1000,
        random_state: int = 42,
        feature_names: tuple[str, ...] = META_FEATURE_COLUMNS,
    ):
        self.C = C
        self.class_weight = class_weight
        self.max_iter = max_iter
        self.random_state = random_state
        self.feature_names = tuple(feature_names)
        self.is_evidence_aware: bool = (self.feature_names == EVIDENCE_FEATURE_COLUMNS)

        self.pipeline: Pipeline = self._build_pipeline()
        self.classes_: tuple[str, ...] = META_CLASSES
        self.learned_classes_: tuple[str, ...] = ()
        self.is_fitted_: bool = False

        # Optional companion calibrators (Components A & B) and empirical provenance metadata
        self.news_calibrator: ModalityCalibrationLogReg | None = None
        self.account_calibrator: ModalityCalibrationLogReg | None = None
        self.trained_on_combined_empirical: bool = False
        self.provenance_metadata: dict[str, Any] = {}

    @classmethod
    def create_evidence_aware(
        cls,
        C: float = 1.0,
        class_weight: str | dict | None = "balanced",
        max_iter: int = 1000,
        random_state: int = 42,
    ) -> "MetaLogisticRegression":
        """Construct an evidence-aware MetaLogisticRegression using EVIDENCE_FEATURE_COLUMNS."""
        return cls(
            C=C,
            class_weight=class_weight,
            max_iter=max_iter,
            random_state=random_state,
            feature_names=EVIDENCE_FEATURE_COLUMNS,
        )

    def _build_pipeline(self) -> Pipeline:
        clf = _build_sklearn_logreg(
            C=self.C,
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            random_state=self.random_state,
        )
        steps: list[tuple[str, Any]] = []
        if self.is_evidence_aware:
            steps.append(("basis", EvidenceBasisTransformer()))
        steps.append(("scaler", StandardScaler()))
        steps.append(("classifier", clf))
        return Pipeline(steps)

    def _validate_feature_matrix(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if self.is_evidence_aware:
            return validate_and_prepare_evidence_array(X)

        if isinstance(X, pd.DataFrame):
            missing = [col for col in self.feature_names if col not in X.columns]
            if missing:
                raise ValueError(f"Missing required meta-feature columns: {missing}")
            arr = X[list(self.feature_names)].to_numpy(dtype=np.float64)
        else:
            arr = np.asarray(X, dtype=np.float64)
            if arr.ndim != 2:
                raise ValueError(f"Expected 2D feature array, got shape {arr.shape}.")
            if arr.shape[1] != len(self.feature_names):
                raise ValueError(
                    f"Expected {len(self.feature_names)} features {self.feature_names}, "
                    f"got {arr.shape[1]}."
                )

        if arr.shape[0] == 0:
            raise ValueError("Feature matrix X cannot be empty.")
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError("Feature matrix X contains NaN or infinite values.")
        return arr

    def fit(
        self,
        X: pd.DataFrame | np.ndarray,
        y: Sequence[str | int],
    ) -> "MetaLogisticRegression":
        """Fit the LogisticRegression pipeline on >= 2 target moderation classes."""
        X_arr = self._validate_feature_matrix(X)
        y_arr = _normalize_labels(y)
        if len(y_arr) != X_arr.shape[0]:
            raise ValueError(
                f"X and y length mismatch: {X_arr.shape[0]} vs {len(y_arr)}."
            )

        unique_classes = np.unique(y_arr)
        if len(unique_classes) < 2:
            raise ValueError(
                "At least 2 distinct target classes are required to fit LogisticRegression."
            )

        if self.is_evidence_aware:
            both_mask = (X_arr[:, 4] == 1.0) & (X_arr[:, 5] == 1.0)
            self.trained_on_combined_empirical = bool(np.any(both_mask))

        self.pipeline = self._build_pipeline()
        self.pipeline.fit(X_arr, y_arr)
        clf_classes = self.pipeline.named_steps["classifier"].classes_
        self.learned_classes_ = tuple(ID_TO_CLASS[int(c)] for c in clf_classes)
        self.classes_ = self.learned_classes_
        self.is_fitted_ = True
        return self

    @staticmethod
    def _manual_pipeline_proba(pipeline: Pipeline, X_arr: np.ndarray) -> np.ndarray:
        """
        Compute exact basis + StandardScaler + logistic/softmax probabilities
        from fitted parameters as a cross-version scikit-learn fallback.
        """
        X_curr = np.asarray(X_arr, dtype=np.float64)
        basis = pipeline.named_steps.get("basis")
        if basis is not None:
            X_curr = basis.transform(X_curr)

        scaler = pipeline.named_steps["scaler"]
        clf = pipeline.named_steps["classifier"]

        X_scaled = X_curr
        if getattr(scaler, "with_mean", True) and hasattr(scaler, "mean_"):
            X_scaled = X_scaled - np.asarray(scaler.mean_, dtype=np.float64)
        if getattr(scaler, "with_std", True) and hasattr(scaler, "scale_"):
            scale = np.asarray(scaler.scale_, dtype=np.float64)
            safe_scale = np.where(scale == 0.0, 1.0, scale)
            X_scaled = X_scaled / safe_scale

        coef = np.asarray(clf.coef_, dtype=np.float64)
        intercept = np.asarray(clf.intercept_, dtype=np.float64)
        if coef.shape[0] == 1:
            logits_pos = (X_scaled @ coef.T + intercept).ravel()
            p_pos = 1.0 / (1.0 + np.exp(-np.clip(logits_pos, -500.0, 500.0)))
            return np.column_stack([1.0 - p_pos, p_pos])

        logits = X_scaled @ coef.T + intercept
        logits = logits - np.max(logits, axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """
        Return class probabilities aligned to META_CLASSES = ('APPROVE', 'REVIEW', 'RESTRICT'),
        with shape (n_samples, 3). Unobserved classes receive 0.0 probability.
        """
        if not self.is_fitted_:
            raise RuntimeError("MetaLogisticRegression must be fitted before calling predict_proba.")

        X_arr = self._validate_feature_matrix(X)
        try:
            raw_proba = self.pipeline.predict_proba(X_arr)
        except AttributeError:
            logger.warning(
                "Cross-version scikit-learn attribute mismatch during MetaLogisticRegression.predict_proba; "
                "using fitted parameter softmax fallback.",
                exc_info=True,
            )
            raw_proba = self._manual_pipeline_proba(self.pipeline, X_arr)

        clf_classes = self.pipeline.named_steps["classifier"].classes_

        if len(clf_classes) == len(META_CLASSES) and np.array_equal(clf_classes, np.array([0, 1, 2])):
            return raw_proba

        aligned = np.zeros((X_arr.shape[0], len(META_CLASSES)), dtype=np.float64)
        for col_idx, cls_id in enumerate(clf_classes):
            aligned[:, int(cls_id)] = raw_proba[:, col_idx]
        return aligned

    def predict(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return predicted moderation decision strings ('APPROVE', 'REVIEW', 'RESTRICT')."""
        proba = self.predict_proba(X)
        indices = np.argmax(proba, axis=1)
        return np.asarray([ID_TO_CLASS[int(idx)] for idx in indices], dtype=object)

    def calibrate_outputs(
        self,
        fake_news_output: dict[str, Any] | None = None,
        bot_output: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Apply fitted Component A (News Calibrator) and/or Component B (Account
        Calibrator) to available base-agent outputs. Returns None for unavailable
        modalities or if no calibrator is attached.
        """
        ev = extract_evidence_features(fake_news_output, bot_output)
        news_cal = None
        if ev["news_evidence_available"] == 1 and self.news_calibrator is not None and self.news_calibrator.is_fitted_:
            news_cal = self.news_calibrator.calibrate_single(
                float(ev["fake_probability"]),
                float(ev["fake_news_confidence"]),
            )

        acc_cal = None
        if ev["account_evidence_available"] == 1 and self.account_calibrator is not None and self.account_calibrator.is_fitted_:
            acc_cal = self.account_calibrator.calibrate_single(
                float(ev["bot_probability"]),
                float(ev["bot_confidence"]),
            )

        return {
            "news": news_cal,
            "account": acc_cal,
        }

    def predict_from_outputs(
        self,
        fake_news_output: dict[str, Any] | None = None,
        bot_output: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """
        Single-case prediction from Agent 1 & Agent 2 output dicts.
        Supports NEWS_ONLY, ACCOUNT_ONLY, and COMBINED when `self.is_evidence_aware` is True.
        """
        if self.is_evidence_aware:
            features = extract_evidence_features(fake_news_output, bot_output)
            X_df = pd.DataFrame([features], columns=list(EVIDENCE_FEATURE_COLUMNS))
            calibration = self.calibrate_outputs(fake_news_output, bot_output)
        else:
            if fake_news_output is None or bot_output is None:
                raise ValueError(
                    "This legacy coupled MetaLogisticRegression model requires both "
                    "fake_news_output and bot_output."
                )
            features = extract_meta_features_from_outputs(fake_news_output, bot_output)
            X_df = pd.DataFrame([features], columns=list(self.feature_names))
            calibration = {"news": None, "account": None}

        proba = self.predict_proba(X_df)[0]
        pred_idx = int(np.argmax(proba))
        prediction = ID_TO_CLASS[pred_idx]
        active_classes = (
            self.learned_classes_
            if (self.is_evidence_aware and self.learned_classes_)
            else META_CLASSES
        )
        return {
            "prediction": prediction,
            "confidence": round(float(proba[pred_idx]), 4),
            "probabilities": {
                label: round(float(proba[CLASS_TO_ID[label]]), 4)
                for label in active_classes
            },
            "learned_classes": list(self.learned_classes_ or self.classes_),
            "features": features,
            "calibration": calibration,
            "trained_on_combined_empirical": self.trained_on_combined_empirical,
        }

    def save(self, path: str = DEFAULT_META_MODEL_PATH) -> None:
        """Persist fitted moderation pipeline, calibrators, and provenance metadata."""
        if not self.is_fitted_:
            raise RuntimeError("Cannot save an unfitted MetaLogisticRegression model.")
        learned = tuple(self.learned_classes_ or self.classes_)
        payload = {
            "pipeline": self.pipeline,
            "feature_names": self.feature_names,
            "schema_mode": "evidence_aware" if self.is_evidence_aware else "legacy_coupled",
            "classes": learned,
            "learned_classes": learned,
            "params": {
                "C": self.C,
                "class_weight": self.class_weight,
                "max_iter": self.max_iter,
                "random_state": self.random_state,
            },
            "news_calibrator": self.news_calibrator,
            "account_calibrator": self.account_calibrator,
            "trained_on_combined_empirical": self.trained_on_combined_empirical,
            "provenance_metadata": dict(self.provenance_metadata),
            "sklearn_version": sklearn.__version__,
        }
        save_model(payload, path)

    @classmethod
    def load(cls, path: str = DEFAULT_META_MODEL_PATH) -> "MetaLogisticRegression":
        """Load a saved MetaLogisticRegression bundle with cross-version compatibility."""
        resolved_path = resolve_project_path(path)
        payload = load_model(resolved_path)
        if not isinstance(payload, dict) or "pipeline" not in payload:
            raise ValueError(f"Invalid MetaLogisticRegression artifact at '{path}'.")

        params = payload.get("params", {})
        feature_names = tuple(payload.get("feature_names", META_FEATURE_COLUMNS))
        instance = cls(
            C=params.get("C", 1.0),
            class_weight=params.get("class_weight", "balanced"),
            max_iter=params.get("max_iter", 1000),
            random_state=params.get("random_state", 42),
            feature_names=feature_names,
        )
        instance.pipeline = payload["pipeline"]
        clf = instance.pipeline.named_steps.get("classifier")
        _patch_loaded_sklearn_logreg(clf)

        instance.news_calibrator = payload.get("news_calibrator")
        if instance.news_calibrator is not None and hasattr(instance.news_calibrator, "pipeline"):
            _patch_loaded_sklearn_logreg(
                instance.news_calibrator.pipeline.named_steps.get("classifier")
            )

        instance.account_calibrator = payload.get("account_calibrator")
        if instance.account_calibrator is not None and hasattr(instance.account_calibrator, "pipeline"):
            _patch_loaded_sklearn_logreg(
                instance.account_calibrator.pipeline.named_steps.get("classifier")
            )

        instance.trained_on_combined_empirical = bool(
            payload.get("trained_on_combined_empirical", not instance.is_evidence_aware)
        )
        instance.provenance_metadata = dict(payload.get("provenance_metadata") or {})
        raw_learned = payload.get("learned_classes")
        if raw_learned:
            learned = tuple(str(c) for c in raw_learned)
        elif clf is not None and hasattr(clf, "classes_"):
            learned = tuple(ID_TO_CLASS[int(c)] for c in clf.classes_)
        else:
            learned = tuple(payload.get("classes", META_CLASSES))
        instance.learned_classes_ = learned
        instance.classes_ = learned
        instance.is_fitted_ = True
        return instance


def create_logistic_regression_model(**kwargs) -> MetaLogisticRegression:
    """Factory helper matching src/models/ module conventions."""
    return MetaLogisticRegression(**kwargs)
