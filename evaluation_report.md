# FraudShield — Leakage-Free Evaluation Report

## 1. Data Integrity & Leakage Checks
- **Raw dataset:** `284,807` rows (`492` fraud, `0.1727%`).
- **Duplicate rows removed (before splitting):** `1,081` exact duplicates (`19` fraud, `1,062` legit).
- **Clean dataset:** `283,726` rows (`473` fraud, `0.1667%`).
- **Stratified 60/20/20 split (before any scaling or resampling):**
  - Train: `170,235` rows (`284` fraud)
  - Validation: `56,745` rows (`94` fraud)
  - Test: `56,746` rows (`95` fraud)
- **Cross-split duplicate overlap:** `{'train_vs_val': 0, 'train_vs_test': 0, 'val_vs_test': 0}` (verified 0).
- **Preprocessing & SMOTE:** `StandardScaler` on `['Amount', 'Time']` and `SMOTE` are fit inside `imblearn.pipeline.Pipeline` on training folds only.

## 2. 5-Fold Stratified Cross-Validation (Train Set, t = 0.50)
| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Confusion Matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.0531 | 0.9049 | 0.1004 | 0.7242 | 0.9805 | `[[165372, 4579], [27, 257]]` |
| XGBoost (Class Weights) | 0.8221 | 0.8134 | 0.8177 | 0.7960 | 0.9779 | `[[169901, 50], [53, 231]]` |
| XGBoost (SMOTE) | 0.4393 | 0.8415 | 0.5773 | 0.8022 | 0.9786 | `[[169646, 305], [45, 239]]` |

## 3. Validation Set Comparison (t = 0.50)
| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Cost (FN=100, FP=5) | Confusion Matrix [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.0538 | 0.9043 | 0.1016 | 0.7868 | 0.9788 | 8370 | `[[55157, 1494], [9, 85]]` |
| XGBoost (Class Weights) | 0.8265 | 0.8617 | 0.8438 | 0.8767 | 0.9724 | 1385 | `[[56634, 17], [13, 81]]` |
| XGBoost (SMOTE) | 0.3981 | 0.8723 | 0.5467 | 0.8597 | 0.9710 | 1820 | `[[56527, 124], [12, 82]]` |

## 4. Cost-Based Threshold Tuning on Validation
- **Selected Model (highest Validation PR-AUC):** `XGBoost (Class Weights)`
- **Stated Cost Function:** `Total Cost = FN * 100 + FP * 5` (missed fraud = 100, false alarm = 5).
- **Optimal Validation Threshold:** `0.65` (reduced Validation cost from `1385` at `0.50` to `1350`).
- **Validation @ 0.65:** Precision=`0.8901`, Recall=`0.8617`, F1=`0.8757`, PR-AUC=`0.8767`, ROC-AUC=`0.9724`, CM=`[[56641, 10], [13, 81]]`.

## 5. Final Held-Out Test Evaluation (Run Once)
- **Model:** `XGBoost (Class Weights)` at threshold `0.65`
- **Precision:** `0.9351`
- **Recall:** `0.7579`
- **F1:** `0.8372`
- **PR-AUC:** `0.7991`
- **ROC-AUC:** `0.9656`
- **Total Cost (FN=100, FP=5):** `2325`
- **Confusion Matrix `[[TN, FP], [FN, TP]]`:** `[[56646, 5], [23, 72]]`
