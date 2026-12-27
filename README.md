# Credit Card Fraud Detection System (FraudShield)

ML-powered transaction risk scoring using XGBoost, leakage-free preprocessing, cost-based threshold tuning, and SHAP explainability.

## Problem & Class Imbalance
Banks process millions of transactions daily. In the ULB Credit Card Fraud dataset, fraud is rare — **0.17%** of transactions — so a naive classifier predicting "legitimate" everywhere scores >99.8% accuracy while catching zero fraud. This system evaluates models using **Precision, Recall, F1, PR-AUC, ROC-AUC, and Confusion Matrices**, and tunes the decision threshold using an explicit misclassification cost.

## Data Integrity & Leakage Prevention
- **Deduplication before splitting:** Checked `284,807` raw rows (`492` fraud) and removed **1,081 exact duplicates** (`19` fraud, `1,062` legitimate), leaving **283,726 unique transactions** (`473` fraud, `0.1667%`).
- **Stratified 60 / 20 / 20 split:** Split into Train (`170,235` rows, `284` fraud), Validation (`56,745` rows, `94` fraud), and Test (`56,746` rows, `95` fraud) **before** any scaling or resampling.
- **Zero cross-split leakage:** Verified `0` duplicate feature rows across Train/Validation, Train/Test, and Validation/Test.
- **Pipeline isolation:** `StandardScaler` (on `Amount` and `Time` only) and `SMOTE` are wrapped in `imblearn.pipeline.Pipeline`, fitting strictly on training folds during 5-fold Stratified CV.

## Model Comparison

### 5-Fold Stratified Cross-Validation (Train Set, `t = 0.50`)
| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---|---|---|---|---|
| Logistic Regression (`balanced`) | 0.0531 | 0.9049 | 0.1004 | 0.7242 | 0.9805 | `[[165369, 4582], [27, 257]]` |
| XGBoost (Class Weights, `598.42`) | 0.8221 | 0.8134 | 0.8177 | 0.7960 | 0.9779 | `[[169901, 50], [53, 231]]` |
| XGBoost (SMOTE) | 0.4393 | 0.8415 | 0.5773 | 0.8022 | 0.9786 | `[[169646, 305], [45, 239]]` |

### Validation Set (`t = 0.50`)
| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Cost (`FN=100, FP=5`) | Confusion Matrix `[[TN, FP], [FN, TP]]` |
|---|---|---|---|---|---|---|---|
| Logistic Regression (`balanced`) | 0.0538 | 0.9043 | 0.1016 | 0.7868 | 0.9788 | 8370 | `[[55157, 1494], [9, 85]]` |
| **XGBoost (Class Weights)** *(selected)* | **0.8265** | **0.8617** | **0.8438** | **0.8767** | **0.9724** | **1385** | `[[56634, 17], [13, 81]]` |
| XGBoost (SMOTE) | 0.3981 | 0.8723 | 0.5467 | 0.8597 | 0.9710 | 1820 | `[[56527, 124], [12, 82]]` |

## Cost-Based Threshold Tuning (Validation)
- **Cost function:** `Total Cost = FN × 100 + FP × 5` (missed fraud = `100`, false alarm = `5`).
- **Selected model:** `XGBoost (Class Weights)` (highest Validation PR-AUC: `0.8767`).
- **Validation-tuned threshold:** **`0.65`** (reduced Validation cost from `1385` at `t = 0.50` to `1350`, improving Precision from `0.8265` to `0.8901` while holding Recall at `0.8617`; CM: `[[56641, 10], [13, 81]]`).

## Final Held-Out Test Evaluation (Run Once at `t = 0.65`)
| Metric | Value |
|---|---|
| Model | XGBoost (Class Weights) |
| Threshold | `0.65` |
| Precision | `0.9351` |
| Recall | `0.7579` |
| F1 Score | `0.8372` |
| PR-AUC | `0.7991` |
| ROC-AUC | `0.9656` |
| Total Cost (`FN=100, FP=5`) | `2325` |
| Confusion Matrix `[[TN, FP], [FN, TP]]` | `[[56646, 5], [23, 72]]` |

> **Honest generalization note:** On the held-out test set, Precision reached `0.9351` (only `5` false alarms out of `56,651` legitimate transactions), while Recall dropped to `0.7579` (`23` missed fraud cases out of `95`, down from `0.8617` on Validation), PR-AUC dropped from `0.8767` to `0.7991`, and ROC-AUC dropped from `0.9724` to `0.9656`.

## Stack
- Python, XGBoost, scikit-learn, imbalanced-learn
- SHAP for global and per-transaction waterfall explainability
- Streamlit for the interactive UI
- Dataset: [ULB Credit Card Fraud — Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

## Run Locally
```bash
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Project Files
- `train.py` — Leakage-free split, duplicate checks, 5-fold CV, validation thresholding, single test run, and report/plot generation
- `app.py` — Streamlit UI loading `models/final_model.pkl`, `models/preprocessor.pkl`, and `models/model_config.json`
- `evaluation_report.md` — Full generated evaluation report
- `models/` — Saved model, fitted preprocessor, and config/metrics JSON
