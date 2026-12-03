# Social Threat Intelligence

**Multi-Agent Machine Learning System for Fake News Detection, Bot Detection, and Evidence-Aware Content Moderation**

---

## 1. Project Overview

**Social Threat Intelligence** is a modular multi-agent moderation platform that evaluates social media posts and user account metadata without conflating account automation with content falsehood, and without confusing missing evidence with a `0.0` probability.

The platform connects two frozen base detection agents with an evidence-aware integration and moderation layer (`Agent 3`) plus an auditable Human Review Queue:

- **Agent 1 — Fake News Detection:** Analyzes post text using **Multinomial Naive Bayes + TF-IDF** (`FakeNewsDetector`).
- **Agent 2 — Bot Detection:** Analyzes account metadata using a **PyTorch GRU/RNN** over 15 engineered account/temporal features (`BotDetector`).
- **Agent 3 — Decision & Integration:** Integrates optional Agent 1 and/or Agent 2 outputs using univariate Logistic Regression probability calibrators (**Components A & B**), a Separate-Evidence Moderation Logistic Regression (**Component C**), an explicit **Combined Policy** over calibrated outputs, safety guardrails, and a **Human Review Queue** (`MetaSupervisorAgent`, `SocialThreatPipeline`, `SupervisorAgent`, `ReviewQueue`).

---

## 2. Project Objectives

- Detect potentially false or misleading news content from text (`fake` vs `real`).
- Detect automated/bot social media accounts from raw account metadata (`bot` vs `human`).
- Handle **News Only**, **Account Only**, and **Combined** evidence explicitly through availability masks (`news_evidence_available`, `account_evidence_available`), never substituting `0.0` for missing modalities.
- Separate account automation assessment (`LIKELY_HUMAN`, `SUSPICIOUS_BOT`, `UNCERTAIN_ACCOUNT`) from content moderation (`APPROVE`, `REVIEW`, `RESTRICT`) so account-only evidence never auto-approves or auto-restricts content.
- Escalate uncertain, conflicting, single-threat, or polarity-disagreeing cases to human reviewers while keeping original AI decisions separate from human dispositions.
- Provide an interactive **Streamlit** dashboard grounded strictly in real frozen-agent predictions and transparent policy-derived terminology.

---

## 3. Three-Agent Architecture

### Agent 1 — Fake News Detection (Frozen)
- **Model:** Multinomial Naive Bayes (`models/saved/fake_news_model.joblib`) + TF-IDF Vectorizer (`models/vectorizers/tfidf_vectorizer.joblib`).
- **Interface:** [`src/detection/fake_news_detector.py`](src/detection/fake_news_detector.py) (`FakeNewsDetector`), using `clean_text()` from [`src/data/preprocessing.py`](src/data/preprocessing.py) to strip URLs and `@mentions` before TF-IDF transformation.
- **Outputs:** `prediction` (`"fake"` / `"real"`), `confidence`, `scores` (`{"fake", "real"}`), `raw_class` (`0=fake, 1=real`).

### Agent 2 — Bot Detection (Frozen)
- **Model:** PyTorch GRU/RNN (`models/saved/bot_rnn_model.pth`, `BotRNN` in [`src/models/rnn.py`](src/models/rnn.py)) paired with `StandardScaler` (`models/vectorizers/bot_scaler.joblib`) and sequence metadata (`models/vectorizers/bot_input_meta.joblib`, `seq_len=5`, `input_size=3`).
- **Features:** 15 engineered features (`ACCOUNT_FEATURES`) computed strictly from 13 raw account fields (`followers_count`, `friends_count`, `statuses_count`, `favourites_count`, `average_tweets_per_day`, `account_age_days`, `default_profile`, `default_profile_image`, `geo_enabled`, `verified`, `created_at`, `description`, `screen_name`). Incomplete or missing fields raise validation errors rather than being silently zero-imputed.
- **Outputs:** `prediction` (`"bot"` / `"human"`), `confidence`, `scores` (`{"human", "bot"}`), `raw_class` (`0=human, 1=bot`).

### Agent 3 — Decision & Integration
Implemented in [`src/models/logistic_regression.py`](src/models/logistic_regression.py), [`src/moderation/meta_supervisor.py`](src/moderation/meta_supervisor.py), [`src/moderation/decision_engine.py`](src/moderation/decision_engine.py), [`src/moderation/pipeline.py`](src/moderation/pipeline.py), and [`src/moderation/human_review.py`](src/moderation/human_review.py):

1. **Component A — News Calibration Logistic Regression (`ModalityCalibrationLogReg`):** Calibrates frozen Agent 1 `(logit(p_fake), p_fake, fake_news_confidence)` on real news `meta_train` records.
2. **Component B — Account Calibration Logistic Regression (`ModalityCalibrationLogReg`):** Calibrates frozen Agent 2 `(logit(p_bot), p_bot, bot_confidence)` on verified held-out `ACCOUNT_ONLY` `meta_train` records.
3. **Component C — Separate-Evidence Moderation Logistic Regression (`MetaLogisticRegression`):** Consumes the 6 unified evidence inputs (`fake_probability`, `fake_news_confidence`, `bot_probability`, `bot_confidence`, `news_evidence_available`, `account_evidence_available`) expanded via `EvidenceBasisTransformer` into **11 masked basis features** (`m_news_only`, `m_acc_only`, `m_both`, `masked_fake_prob`, `masked_fake_conf`, `news_benign_conf`, `masked_bot_prob`, `masked_bot_conf`, `acc_benign_conf`, `dual_threat_interaction`, `dual_min_confidence`). **Learned classes: `APPROVE` and `REVIEW` only.**
4. **Explicit Combined Policy & Safety Guardrails (`MetaSupervisorAgent`):** Because no linked paired news–account training rows exist (`trained_on_combined_empirical = False`), `COMBINED` mode evaluates an explicit policy over calibrated Agent 1 & Agent 2 outputs followed by consistent guardrails.
5. **Rule-Based Baseline (`SupervisorAgent`):** Preserved standalone deterministic supervisor supporting both paired and separate-evidence modes.

---

## 4. Architecture Diagram

```mermaid
flowchart TD
    IN["User Submission (Optional Post Text and/or 13 Raw Account Fields)"] --> VAL["Strict Input Validation (pipeline.py)"]

    VAL -->|"Text provided"| A1["Agent 1: Frozen MultinomialNB + TF-IDF"]
    VAL -->|"Text omitted"| M1["news_evidence_available = 0"]

    VAL -->|"Account provided"| A2["Agent 2: Frozen PyTorch GRU/RNN + StandardScaler"]
    VAL -->|"Account omitted"| M2["account_evidence_available = 0"]

    A1 --> CALA["Component A: News Calibration LR"]
    A2 --> CALB["Component B: Account Calibration LR"]
    A1 --> EV["6-Field Evidence Schema + Availability Masks"]
    A2 --> EV
    M1 --> EV
    M2 --> EV

    EV -->|"NEWS_ONLY or ACCOUNT_ONLY"| COMPC["Component C: Separate-Evidence LR (11 Basis Features; APPROVE / REVIEW only)"]
    CALA -->|"COMBINED"| POL["Explicit Combined Policy (Calibrated Outputs)"]
    CALB -->|"COMBINED"| POL

    COMPC --> GUARD["Consistent Safety Guardrails (Guardrails 1-4 + Polarity Check)"]
    POL --> GUARD

    GUARD --> APPROVE["APPROVE"]
    GUARD --> REVIEW["REVIEW -> Human Review Queue"]
    GUARD --> RESTRICT["RESTRICT (Pending Human Review) -> Human Review Queue"]
```

---

## 5. Three Operating Modes

| Mode | Availability Masks | Active Decision Mechanism | Allowed Outcomes |
|---|---|---|---|
| **`NEWS_ONLY`** | `news_evidence_available=1`, `account_evidence_available=0` | Component C (Separate-Evidence LR) + Guardrails | `APPROVE` (high-confidence `real`), `REVIEW` (`fake` or uncertain). Never `RESTRICT`. |
| **`ACCOUNT_ONLY`** | `news_evidence_available=0`, `account_evidence_available=1` | Component C + Guardrails + `classify_account_assessment()` | Always `REVIEW`, paired with account assessment (`LIKELY_HUMAN`, `SUSPICIOUS_BOT`, `UNCERTAIN_ACCOUNT`). Never auto-`APPROVE` or `RESTRICT`. |
| **`COMBINED`** | `news_evidence_available=1`, `account_evidence_available=1` | Explicit policy on Component A & B calibrated outputs (`explicit_policy_on_calibrated_outputs`) + Guardrails | `APPROVE` (high-conf `real` + `human`), `RESTRICT` (high-conf `fake` + `bot`, queued for review), `REVIEW` (single threat, uncertainty `< 0.85`, polarity disagreement, or low meta confidence). |

If neither modality is provided (`NONE`), `SocialThreatPipeline.run()` raises a validation error, and `MetaSupervisorAgent.evaluate(None, None)` routes to `REVIEW` via the insufficient-evidence guardrail.

---

## 6. Real Datasets and Data Sources

- **Agent 1 Raw News Dataset (`Data/raw/fake_news/` — local, gitignored):**
  - `Data/raw/fake_news/Fake.csv` (`23,481` raw rows)
  - `Data/raw/fake_news/True.csv` (`21,417` raw rows)
  - Total raw: `44,898` rows (`44,267` non-empty text rows; `5,630` normalized duplicate article texts removed → **`38,637` unique normalized articles**: `17,448` fake, `21,189` real; `0` cross-class text overlap).
- **Agent 2 Account Dataset (`twitter_human_bots_dataset-1.csv` — tracked in repo):**
  - `37,438` preprocessed rows. Agent 2's frozen `train_test_split(..., test_size=0.15, random_state=42, stratify=y_raw)` yields **`5,616` verified held-out test records** (the remaining `31,822` train/val rows are strictly excluded).
- **Agent 3 Real-Prediction Meta-Dataset (`Data/processed/meta_dataset_real_evidence.csv` — local generated artifact, gitignored):**
  - **`14,428` total rows**: `8,812` `NEWS_ONLY` (stratified deterministic sample from the `38,637` unique normalized news articles, `sample_seed=101`) + `5,616` `ACCOUNT_ONLY` (all verified held-out Agent 2 test records) + **`0` `COMBINED` rows**.

---

## 7. Dataset Preparation and Prediction-Generation Workflow

[`src/data/evidence_meta_dataset.py`](src/data/evidence_meta_dataset.py) generates `Data/processed/meta_dataset_real_evidence.csv` using **zero synthetic data and zero fabricated pairings**:

1. **Normalized Text Deduplication:** `normalize_article_text()` strips edges, collapses whitespace, and applies Unicode `.casefold()`, computing a SHA-256 `text_group_id`. Duplicate texts across metadata rows are dropped before sampling.
2. **Frozen Agent 1 Extraction (`NEWS_ONLY`):** Runs frozen `FakeNewsDetector` on `8,812` unique normalized articles, recording `upstream_split_provenance="unknown"` and preserving `source_record_id`, `text_group_id`, and `base_ground_truth` separately.
3. **Frozen Agent 2 Extraction (`ACCOUNT_ONLY`):** Runs frozen `BotDetector` exclusively on the `5,616` held-out test indices, recording `upstream_split_provenance="verified_heldout_test"`.
4. **Policy-Derived Label Assignment (`derive_policy_moderation_label()`):** Computes `moderation_label` (`label_source="policy_derived"`) strictly from inference-time probabilities and confidences—base-model ground truth is never used to assign `moderation_label`.

Command to regenerate the real-evidence meta-dataset (requires `Data/raw/fake_news/Fake.csv` and `True.csv` locally):

```bash
python -m src.data.evidence_meta_dataset
```

---

## 8. Agent 3 Training Methodology and Split Integrity

[`train_meta_classifier.py`](train_meta_classifier.py) (`--real-evidence`) performs group-based `70% / 15% / 15%` splitting **before** fitting any calibrator or classifier:

- **Group-based split (`assign_meta_splits()`):** Splits by `text_group_id` for `NEWS_ONLY` and `source_record_id` for `ACCOUNT_ONLY`. Verified **zero overlap (`0`)** of `text_group_id` and `source_record_id` across `meta_train`, `meta_val`, and `meta_test`.
- **Actual Split Class Distributions:**
  - **`NEWS_ONLY` (`8,812`):** `meta_train = 6,168` (`2,863` APPROVE / `3,305` REVIEW; `3,383` real / `2,785` fake), `meta_val = 1,321` (`613` APPROVE / `708` REVIEW), `meta_test = 1,323` (`614` APPROVE / `709` REVIEW).
  - **`ACCOUNT_ONLY` (`5,616`):** `meta_train = 3,931` (`3,931` REVIEW; `2,626` human / `1,305` bot), `meta_val = 842` (`842` REVIEW), `meta_test = 843` (`843` REVIEW).
- **Calibration Results (fitted on `meta_train` only):**
  - **Component A (News Calibrator, `upstream_split_provenance="unknown"`):** `meta_val` log-loss `0.1411 -> 0.1384`, Brier `0.0384 -> 0.0376`; `meta_test` log-loss `0.1418 -> 0.1403`, Brier `0.0412 -> 0.0405`, ROC-AUC `0.9878`.
  - **Component B (Account Calibrator, `upstream_split_provenance="verified_heldout_test"`):** `meta_val` log-loss `0.3158 -> 0.2972`, Brier `0.0939 -> 0.0890`; `meta_test` log-loss `0.2914 -> 0.2782`, Brier `0.0883 -> 0.0834`, ROC-AUC `0.9441`.
- **Component C Training:** Fitted on all **`10,099`** `meta_train` rows (`2,863 APPROVE` + `7,236 REVIEW`; `learned_classes_ = ('APPROVE', 'REVIEW')`), achieving `0.9940` (`meta_val`) and `0.9949` (`meta_test`) agreement with policy-derived labels (`ACCOUNT_ONLY` agreement = `1.0000`, `0` `RESTRICT` predictions).

Command to retrain Agent 3 on the real-evidence CSV:

```bash
python train_meta_classifier.py --real-evidence --input Data/processed/meta_dataset_real_evidence.csv
```

---

## 9. Decision-Making Logic

1. **Single-Modality Decisions (`NEWS_ONLY`, `ACCOUNT_ONLY`):** Routed through Component C (`MetaLogisticRegression.predict_from_outputs()`), returning learned-class weights for `APPROVE` and `REVIEW` only (`RESTRICT` is excluded from Component C's probability output).
2. **Combined-Mode Decisions (`COMBINED`):** Uses calibrated threat probabilities `p_fake` and `p_bot` (from Components A and B) across `_combined_policy_decision()` and all downstream guardrails:
   - High-confidence (`>= 0.85` on both calibrated outputs) benign pair (`real` + `human`) → `APPROVE`.
   - High-confidence (`>= 0.85` on both calibrated outputs) dual-threat pair (`fake` + `bot`) → `RESTRICT` (flagged for mandatory human review).
   - Conflicting signals, uncertain calibrated confidence (`< 0.85`), or raw vs. calibrated polarity disagreement → `REVIEW`.
   - Policy allocation weights use `(1 - p_fake)(1 - p_bot)` for `APPROVE`, `p_fake * p_bot` for `RESTRICT`, and residual mass for `REVIEW` (with uncertainty damping `< 0.5` applied when same-polarity uncertainty or polarity disagreement forces `REVIEW`).
3. **Heuristic Risk Score (`[0, 100]`):** Computed by `SupervisorAgent` over available threat signals (`0.60 * p_fake + 0.40 * p_bot` when combined) for triage display (`LOW < 35`, `MEDIUM < 70`, `HIGH >= 70`).

---

## 10. Guardrails and Human-Review Behavior

`MetaSupervisorAgent` enforces safety guardrails on **the exact same probability representation** used by the active decision step:

- **News-Only Guardrails:** Never `RESTRICT`; never `APPROVE` if classified `fake` or confidence tier is not `HIGH`.
- **Account-Only Guardrails:** Always routes to `REVIEW`; never `APPROVE` or `RESTRICT` from account evidence alone.
- **Combined Guardrails (1–4 + Polarity Check):**
  - Blocks `APPROVE` if either calibrated signal predicts a threat (`fake` or `bot`).
  - Blocks `RESTRICT` unless both calibrated signals predict threat (`fake` and `bot`).
  - **Guardrail 3:** Blocks `APPROVE` or `RESTRICT` if either calibrated confidence tier is `MEDIUM` or `LOW` (`< 0.85`).
  - **Polarity Disagreement Override:** Routes to `REVIEW` (`guardrail_applied=True`) if a raw base-agent class prediction disagrees with its calibrated class polarity (`p >= 0.50` vs `< 0.50`).
  - **Guardrail 4:** Active across all modes (including `COMBINED`), overriding `APPROVE` or `RESTRICT` to `REVIEW` if policy score `lr_conf < meta_confidence_threshold` (`0.60` default).
- **Human Review Queue (`ReviewQueue`):** Enqueues every `REVIEW` and `RESTRICT` case (`human_review_required=True`), preserves `ai_decision` and full agent outputs, and records reviewer dispositions (`APPROVE`, `REJECT`, `RESTRICT`) separately upon manual resolution.

---

## 11. Streamlit Dashboard Features

Implemented in [`app/streamlit_app.py`](app/streamlit_app.py):

- **Overview Dashboard:** Session-only telemetry metrics and Altair breakdown charts (starts at zero; no fabricated history).
- **Analyze a Post:** Evidence Mode radio selector (`Combined (Post + Account)`, `News Only (Post Text)`, `Account Only (Account Metadata)`) that explicitly disables unused inputs (`disabled=not use_news` / `disabled=not use_account`), plus Quick-Fill presets and strict input validation.
- **Analysis Results:** Per-agent result cards (displaying `"Not evaluated"` for omitted modalities), `Policy Score (Heuristic)`, `Policy Allocation Weights`, evidence masks, and reasons. Whenever a safety guardrail or polarity disagreement forces `REVIEW`, the dashboard displays **`N/A — Rule Override`** rather than presenting `100%` as statistical confidence.
- **Human Review Queue:** Displays pending/resolved cases, JSON agent payloads, review reasons, and reviewer resolution form preserving `ai_decision`.
- **System Information:** Live status of Agents 1–3, `Component C Learned Classes` (`APPROVE, REVIEW`), architecture summary (Components A, B, C with 11 basis features, Explicit Combined Policy), and raw/engineered feature schemas.

---

## 12. Project Folder Structure

```text
social-threat-intelligence/
│
├── app/
│   └── streamlit_app.py                  # 5-page Streamlit dashboard
│
├── Data/
│   ├── raw/fake_news/                    # Fake.csv & True.csv (local, gitignored)
│   └── processed/
│       └── meta_dataset_real_evidence.csv # 14,428 real-prediction records (gitignored)
│
├── docs/
│   ├── meta_annotation_template.csv      # Empty human-annotation schema template
│   ├── meta_classifier_part3.md          # Agent 3 documentation
│   └── supervisor_agent.md               # Rule-based Supervisor specification
│
├── models/
│   ├── saved/
│   │   ├── fake_news_model.joblib        # Frozen Agent 1 MultinomialNB
│   │   ├── bot_rnn_model.pth             # Frozen Agent 2 PyTorch GRU/RNN
│   │   └── meta_logreg_real_evidence.joblib # Active Agent 3 (Components A, B, C)
│   └── vectorizers/
│       ├── tfidf_vectorizer.joblib       # Frozen Agent 1 TF-IDF vectorizer
│       ├── bot_scaler.joblib             # Frozen Agent 2 StandardScaler
│       └── bot_input_meta.joblib         # Frozen Agent 2 sequence metadata
│
├── notebooks/                            # Exploration, preprocessing & training notebooks
├── reports/                              # Technical notes & audit summaries
│
├── src/
│   ├── data/
│   │   ├── loader.py                     # Bot dataset path resolution & CSV loading
│   │   ├── preprocessing.py              # Text cleaning & 15 Agent 2 features
│   │   ├── meta_dataset.py               # Schema validation & anti-fabrication guards
│   │   └── evidence_meta_dataset.py      # Real-prediction Agent 3 dataset builder
│   ├── detection/
│   │   ├── fake_news_detector.py         # Agent 1 inference wrapper
│   │   └── bot_detector.py               # Agent 2 inference wrapper
│   ├── evaluation/
│   │   ├── compare_models.py             # Supervisor vs Meta-Classifier comparison metrics
│   │   └── metrics.py                    # Standard classification metrics
│   ├── features/
│   │   ├── meta_features.py              # Paired meta-feature extraction utilities
│   │   ├── temporal_features.py          # StandardScaler & GRU sequence reshaping
│   │   └── text_features.py              # Text length / URL / mention statistics
│   ├── models/
│   │   ├── naive_bayes.py                # Agent 1 model loader helper
│   │   ├── rnn.py                        # PyTorch BotRNN architecture & inference
│   │   └── logistic_regression.py        # Agent 3 Components A, B, C & basis transformer
│   ├── moderation/
│   │   ├── policy.py                     # SupervisorPolicy & confidence thresholds
│   │   ├── decision_engine.py            # Rule-based SupervisorAgent baseline
│   │   ├── meta_supervisor.py            # MetaSupervisorAgent (calibrated policy & guardrails)
│   │   ├── human_review.py               # In-memory ReviewQueue & ReviewCase
│   │   └── pipeline.py                   # Unified SocialThreatPipeline orchestrator
│   └── utils/
│       └── helpers.py                    # Path resolution & joblib/numpy pickle compatibility
│
├── tests/
│   ├── test_agents.py
│   ├── test_meta_classifier.py
│   ├── test_supervisor.py
│   ├── test_end_to_end_pipeline.py
│   ├── test_models.py
│   ├── test_preprocessing.py             # Placeholder file (0 tests)
│   └── test_streamlit_app.py
│
├── main.py                               # Quick Agent 1 CLI demo
├── train_bot_rnn.py                      # Agent 2 training script (do not re-run unless intended)
├── train_meta_classifier.py              # Agent 3 training & evaluation CLI
├── twitter_human_bots_dataset-1.csv      # Agent 2 dataset (37,438 rows)
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 13. Installation Instructions

```bash
git clone https://github.com/aptalg3ria/social-threat-intelligence.git
cd social-threat-intelligence
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 14. Dependencies and Requirements

Declared in [`requirements.txt`](requirements.txt) (Python `3.10+` recommended):

- **Core data stack:** `numpy>=1.24,<3.0`, `pandas>=1.5,<4.0`
- **Machine learning & serialization:** `scikit-learn>=1.6,<2.0`, `joblib>=1.3,<2.0`
- **Deep learning (Agent 2 GRU/RNN):** `torch>=2.0` (CPU build supported)
- **Visualization & dashboard:** `streamlit>=1.45`, `altair>=5.0`, `matplotlib>=3.6`, `seaborn>=0.12`
- **Testing:** `pytest>=7.0`

---

## 15. How to Run the Application

Launch the interactive Streamlit dashboard:

```bash
streamlit run app/streamlit_app.py
```

Or run the standalone Agent 1 sample check:

```bash
python main.py
```

---

## 16. How to Run Tests

Run all non-UI test suites (`168` tests across Agent 1, Agent 2, Agent 3 calibration/moderation, guardrails, and end-to-end pipelines) plus the Streamlit UI suite (`6` `AppTest` tests):

```bash
pytest tests/test_agents.py tests/test_meta_classifier.py tests/test_supervisor.py tests/test_end_to_end_pipeline.py tests/test_models.py -v
pytest tests/test_streamlit_app.py -v
```

*(Note: `tests/test_preprocessing.py` currently contains `0` tests.)*

---

## 17. Model Artifacts and Locations

| Component | Artifact Path | Status |
|---|---|---|
| Agent 1 Classifier | `models/saved/fake_news_model.joblib` | Frozen |
| Agent 1 Vectorizer | `models/vectorizers/tfidf_vectorizer.joblib` | Frozen |
| Agent 2 GRU/RNN | `models/saved/bot_rnn_model.pth` | Frozen |
| Agent 2 Scaler | `models/vectorizers/bot_scaler.joblib` | Frozen |
| Agent 2 Sequence Meta | `models/vectorizers/bot_input_meta.joblib` | Frozen |
| Agent 3 Real-Evidence Bundle | `models/saved/meta_logreg_real_evidence.joblib` | Active (`Components A, B, C`) |

---

## 18. Known Limitations and Scientific Considerations

- **Agent 1 Upstream Provenance Is `unknown`:** Because Agent 1's original train/test split seed was not recorded in Git history, its `8,812` sampled predictions may overlap records seen during Agent 1 training. Agent 1 and Component A metrics must **not** be reported as an independent, unbiased test evaluation.
- **Agent 2 Held-Out Split Verified:** Agent 2 predictions in `meta_dataset_real_evidence.csv` come strictly from its verified `5,616`-row held-out test split (`test_size=0.15, random_state=42, stratify=y_raw`).
- **Zero Linked News–Account Training Records (`COMBINED = 0`):** The repository contains no dataset pairing genuine real-world posts with their authoring accounts. Consequently, `0` empirical `COMBINED` rows exist for training.
- **Explicit Policy for `COMBINED` Mode:** `COMBINED` moderation decisions use an explicit rule-based policy over independently calibrated Agent 1 and Agent 2 outputs (`explicit_policy_on_calibrated_outputs`), **not** a classifier trained on paired observations.
- **Component C Learned Only `APPROVE` and `REVIEW`:** `RESTRICT` never appears in real single-modality records and is **not** a learned class in Component C. `RESTRICT` outputs originate exclusively from the explicit Combined policy (always routed to human review).
- **Policy-Derived Labels Are Not Human Ground Truth:** Every `moderation_label` in `meta_dataset_real_evidence.csv` carries `label_source="policy_derived"`. Validation/test agreement numbers measure consistency with deterministic policy rules over real agent outputs, **not** human moderator accuracy.
- **Conditional Independence Assumption in Combined Policy Weights:** The policy allocation weights `(1 - p_fake)(1 - p_bot)` and `p_fake * p_bot` assume conditional independence between news credibility and account automation, and post-decision damping scales uncertain `REVIEW` weights strictly for triage display—they are heuristic policy weights, not jointly calibrated statistical probabilities.
- **Rule Overrides Are Not `100%` Statistical Confidence:** When a guardrail or raw/calibrated polarity disagreement forces `REVIEW`, the dashboard displays `N/A — Rule Override` rather than `100%` confidence.
- **In-Memory Queue:** `ReviewQueue` stores cases in process/session memory (`st.session_state`); a persistent database backend is required for multi-worker production deployment.
