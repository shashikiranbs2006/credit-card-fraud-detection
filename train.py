import json
import os
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
COST_FN = 100.0  # Cost of a missed fraud (False Negative)
COST_FP = 5.0    # Cost of a false alarm (False Positive)

PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
SCALE_FEATURES = ["Amount", "Time"]
TRANSFORMED_FEATURE_NAMES = PCA_FEATURES + ["Amount_scaled", "Time_scaled"]


def compute_metrics(y_true, y_proba, threshold=0.5):
    """Compute classification metrics and confusion matrix at a given threshold."""
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "total_cost": float(fn * COST_FN + fp * COST_FP),
    }


def make_preprocessor():
    """Scale Amount and Time only; pass V1-V28 through unchanged."""
    return ColumnTransformer(
        transformers=[
            ("pca", "passthrough", PCA_FEATURES),
            ("scaler", StandardScaler(), SCALE_FEATURES),
        ]
    )


def build_models(scale_pos_weight):
    """Build the three candidate pipelines."""
    return {
        "Logistic Regression": ImbPipeline([
            ("prep", make_preprocessor()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE)),
        ]),
        "XGBoost (Class Weights)": ImbPipeline([
            ("prep", make_preprocessor()),
            ("clf", XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "XGBoost (SMOTE)": ImbPipeline([
            ("prep", make_preprocessor()),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", XGBClassifier(
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                eval_metric="logloss",
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
    }


def check_cross_split_duplicates(splits):
    """Return exact duplicate row counts across every pair of splits."""
    names = list(splits.keys())
    overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a_name, b_name = names[i], names[j]
            a_hashes = set(pd.util.hash_pandas_object(splits[a_name], index=False))
            b_hashes = set(pd.util.hash_pandas_object(splits[b_name], index=False))
            overlaps[f"{a_name}_vs_{b_name}"] = len(a_hashes & b_hashes)
    return overlaps


def main():
    print("1. Loading creditcard.csv...")
    df = pd.read_csv("creditcard.csv")
    raw_rows = len(df)
    raw_fraud = int((df["Class"] == 1).sum())

    dup_mask = df.duplicated(keep="first")
    n_dups = int(dup_mask.sum())
    n_dup_fraud = int((df.loc[dup_mask, "Class"] == 1).sum())
    n_dup_legit = n_dups - n_dup_fraud

    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    clean_rows = len(df)
    clean_fraud = int((df["Class"] == 1).sum())
    print(f"   Raw: {raw_rows} rows ({raw_fraud} fraud). Removed {n_dups} duplicates ({n_dup_fraud} fraud, {n_dup_legit} legit).")
    print(f"   Clean: {clean_rows} rows ({clean_fraud} fraud, {clean_fraud/clean_rows*100:.4f}%).")

    X = df[PCA_FEATURES + SCALE_FEATURES]
    y = df["Class"]

    # 2. Stratified 60 / 20 / 20 split BEFORE any preprocessing
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=RANDOM_STATE, stratify=y_train_val
    )

    overlaps = check_cross_split_duplicates({"train": X_train, "val": X_val, "test": X_test})
    print(f"   Cross-split duplicate feature rows: {overlaps}")
    assert all(v == 0 for v in overlaps.values()), f"Duplicate rows leaked across splits: {overlaps}"

    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())
    print(f"   Train: {len(X_train)} ({int(y_train.sum())} fraud), Val: {len(X_val)} ({int(y_val.sum())} fraud), Test: {len(X_test)} ({int(y_test.sum())} fraud)")
    print(f"   scale_pos_weight on train: {scale_pos_weight:.2f}")

    # 3. 5-fold Stratified Cross-Validation on Train using imblearn Pipeline
    print("\n2. Running 5-fold Stratified CV on training set...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    base_models = build_models(scale_pos_weight)
    cv_results = {}

    for name, pipe in base_models.items():
        oof_proba = np.zeros(len(X_train))
        for tr_idx, va_idx in skf.split(X_train, y_train):
            fold_pipe = clone(pipe)
            fold_pipe.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            oof_proba[va_idx] = fold_pipe.predict_proba(X_train.iloc[va_idx])[:, 1]
        cv_results[name] = compute_metrics(y_train.values, oof_proba, threshold=0.5)
        m = cv_results[name]
        print(f"   [CV] {name:25s} | P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f}")

    # 4. Fit on full Train and evaluate on Validation
    print("\n3. Fitting on full Train and evaluating on Validation...")
    fitted_models = {}
    val_probas = {}
    val_results = {}

    for name, pipe in build_models(scale_pos_weight).items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_val)[:, 1]
        fitted_models[name] = pipe
        val_probas[name] = proba
        val_results[name] = compute_metrics(y_val.values, proba, threshold=0.5)
        m = val_results[name]
        print(f"   [Val @0.50] {name:25s} | P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} Cost={m['total_cost']:.0f}")

    # Select best model on validation PR-AUC
    best_model_name = max(val_results, key=lambda k: val_results[k]["pr_auc"])
    best_pipe = fitted_models[best_model_name]
    best_val_proba = val_probas[best_model_name]
    print(f"\n   Selected model (by Validation PR-AUC): {best_model_name}")

    # 5. Tune threshold on Validation using stated cost function
    thresholds = np.round(np.arange(0.01, 1.00, 0.01), 2)
    best_threshold = 0.50
    best_cost = float("inf")
    for t in thresholds:
        m = compute_metrics(y_val.values, best_val_proba, threshold=t)
        if m["total_cost"] < best_cost:
            best_cost = m["total_cost"]
            best_threshold = float(t)

    val_tuned_metrics = compute_metrics(y_val.values, best_val_proba, threshold=best_threshold)
    print(f"   Validation-tuned threshold: {best_threshold:.2f} (Val Cost={val_tuned_metrics['total_cost']:.0f} vs {val_results[best_model_name]['total_cost']:.0f} @0.50)")
    print(f"   [Val @{best_threshold:.2f}] P={val_tuned_metrics['precision']:.4f} R={val_tuned_metrics['recall']:.4f} F1={val_tuned_metrics['f1']:.4f} CM={val_tuned_metrics['confusion_matrix']}")

    # 6. Run Test ONCE at the end
    print("\n4. Running held-out Test evaluation ONCE...")
    test_proba = best_pipe.predict_proba(X_test)[:, 1]
    test_metrics = compute_metrics(y_test.values, test_proba, threshold=best_threshold)
    print(f"   [Test @{best_threshold:.2f}] {best_model_name} | P={test_metrics['precision']:.4f} R={test_metrics['recall']:.4f} F1={test_metrics['f1']:.4f} PR-AUC={test_metrics['pr_auc']:.4f} ROC-AUC={test_metrics['roc_auc']:.4f} Cost={test_metrics['total_cost']:.0f}")
    print(f"   Confusion Matrix: {test_metrics['confusion_matrix']}")

    # 7. Save artifacts (fitted preprocessor, final classifier, config)
    os.makedirs("models", exist_ok=True)
    preprocessor = best_pipe.named_steps["prep"]
    classifier = best_pipe.named_steps["clf"]

    with open("models/preprocessor.pkl", "wb") as f:
        pickle.dump(preprocessor, f)
    with open("models/final_model.pkl", "wb") as f:
        pickle.dump(classifier, f)
    with open("models/xgboost_model.pkl", "wb") as f:
        pickle.dump(classifier, f)

    config = {
        "model_name": best_model_name,
        "threshold": best_threshold,
        "cost_fn": COST_FN,
        "cost_fp": COST_FP,
        "feature_names": TRANSFORMED_FEATURE_NAMES,
        "dataset": {
            "raw_rows": raw_rows,
            "raw_fraud": raw_fraud,
            "duplicates_removed": n_dups,
            "duplicates_fraud": n_dup_fraud,
            "duplicates_legit": n_dup_legit,
            "clean_rows": clean_rows,
            "clean_fraud": clean_fraud,
            "fraud_rate_pct": round(clean_fraud / clean_rows * 100, 4),
            "train_rows": len(X_train),
            "train_fraud": int(y_train.sum()),
            "val_rows": len(X_val),
            "val_fraud": int(y_val.sum()),
            "test_rows": len(X_test),
            "test_fraud": int(y_test.sum()),
            "cross_split_overlaps": overlaps,
        },
        "cv_results": cv_results,
        "val_results_default_050": val_results,
        "val_selected_tuned": val_tuned_metrics,
        "test_results_final": test_metrics,
    }
    with open("models/model_config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    # 8. Generate updated plots
    print("\n5. Generating evaluation plots...")
    # Confusion matrices on Validation (3 models) + Final Test
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    cmaps = ["Blues", "Greens", "Oranges"]
    for ax, (name, m), cmap in zip(axes, val_results.items(), cmaps):
        t_used = best_threshold if name == best_model_name else 0.50
        m_plot = val_tuned_metrics if name == best_model_name else m
        cm = np.array(m_plot["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap=cmap, ax=ax,
                    xticklabels=["Legit", "Fraud"], yticklabels=["Legit", "Fraud"])
        ax.set_title(f"{name} (Val t={t_used:.2f})", fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
    plt.suptitle("Validation Confusion Matrices — Model Comparison", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("plot_confusion_matrices.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ROC curves on Validation
    fig, ax = plt.subplots(figsize=(8, 6))
    for (name, proba), color in zip(val_probas.items(), ["#2196F3", "#4CAF50", "#F44336"]):
        fpr, tpr, _ = roc_curve(y_val, proba)
        auc = roc_auc_score(y_val, proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {auc:.4f})", color=color, linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Classifier")
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("Validation ROC Curve — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("plot_roc_curves.png", dpi=150)
    plt.close()

    # SHAP on Test set for final model explanation
    X_test_transformed = pd.DataFrame(preprocessor.transform(X_test), columns=TRANSFORMED_FEATURE_NAMES)
    explainer = shap.TreeExplainer(classifier)
    shap_values = explainer.shap_values(X_test_transformed)

    plt.figure()
    shap.summary_plot(shap_values, X_test_transformed, plot_type="bar", show=False)
    plt.title("SHAP — Global Feature Importance (Final Model)", fontweight="bold")
    plt.tight_layout()
    plt.savefig("plot_shap_global.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(shap_values, X_test_transformed, show=False)
    plt.title("SHAP — Feature Impact Direction (Final Model)", fontweight="bold")
    plt.tight_layout()
    plt.savefig("plot_shap_dot.png", dpi=150, bbox_inches="tight")
    plt.close()

    # 9. Write evaluation_report.md
    report_lines = [
        "# FraudShield — Leakage-Free Evaluation Report",
        "",
        "## 1. Data Integrity & Leakage Checks",
        f"- **Raw dataset:** `{raw_rows:,}` rows (`{raw_fraud}` fraud, `{raw_fraud/raw_rows*100:.4f}%`).",
        f"- **Duplicate rows removed (before splitting):** `{n_dups:,}` exact duplicates (`{n_dup_fraud}` fraud, `{n_dup_legit:,}` legit).",
        f"- **Clean dataset:** `{clean_rows:,}` rows (`{clean_fraud}` fraud, `{clean_fraud/clean_rows*100:.4f}%`).",
        f"- **Stratified 60/20/20 split (before any scaling or resampling):**",
        f"  - Train: `{len(X_train):,}` rows (`{int(y_train.sum())}` fraud)",
        f"  - Validation: `{len(X_val):,}` rows (`{int(y_val.sum())}` fraud)",
        f"  - Test: `{len(X_test):,}` rows (`{int(y_test.sum())}` fraud)",
        f"- **Cross-split duplicate overlap:** `{overlaps}` (verified 0).",
        "- **Preprocessing & SMOTE:** `StandardScaler` on `['Amount', 'Time']` and `SMOTE` are fit inside `imblearn.pipeline.Pipeline` on training folds only.",
        "",
        "## 2. 5-Fold Stratified Cross-Validation (Train Set, t = 0.50)",
        "| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Confusion Matrix [[TN, FP], [FN, TP]] |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, m in cv_results.items():
        report_lines.append(
            f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | `{m['confusion_matrix']}` |"
        )

    report_lines += [
        "",
        "## 3. Validation Set Comparison (t = 0.50)",
        "| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC | Cost (FN=100, FP=5) | Confusion Matrix [[TN, FP], [FN, TP]] |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, m in val_results.items():
        report_lines.append(
            f"| {name} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1']:.4f} | {m['pr_auc']:.4f} | {m['roc_auc']:.4f} | {m['total_cost']:.0f} | `{m['confusion_matrix']}` |"
        )

    report_lines += [
        "",
        "## 4. Cost-Based Threshold Tuning on Validation",
        f"- **Selected Model (highest Validation PR-AUC):** `{best_model_name}`",
        f"- **Stated Cost Function:** `Total Cost = FN * {COST_FN:.0f} + FP * {COST_FP:.0f}` (missed fraud = {COST_FN:.0f}, false alarm = {COST_FP:.0f}).",
        f"- **Optimal Validation Threshold:** `{best_threshold:.2f}` (reduced Validation cost from `{val_results[best_model_name]['total_cost']:.0f}` at `0.50` to `{val_tuned_metrics['total_cost']:.0f}`).",
        f"- **Validation @ {best_threshold:.2f}:** Precision=`{val_tuned_metrics['precision']:.4f}`, Recall=`{val_tuned_metrics['recall']:.4f}`, F1=`{val_tuned_metrics['f1']:.4f}`, PR-AUC=`{val_tuned_metrics['pr_auc']:.4f}`, ROC-AUC=`{val_tuned_metrics['roc_auc']:.4f}`, CM=`{val_tuned_metrics['confusion_matrix']}`.",
        "",
        "## 5. Final Held-Out Test Evaluation (Run Once)",
        f"- **Model:** `{best_model_name}` at threshold `{best_threshold:.2f}`",
        f"- **Precision:** `{test_metrics['precision']:.4f}`",
        f"- **Recall:** `{test_metrics['recall']:.4f}`",
        f"- **F1:** `{test_metrics['f1']:.4f}`",
        f"- **PR-AUC:** `{test_metrics['pr_auc']:.4f}`",
        f"- **ROC-AUC:** `{test_metrics['roc_auc']:.4f}`",
        f"- **Total Cost (FN=100, FP=5):** `{test_metrics['total_cost']:.0f}`",
        f"- **Confusion Matrix `[[TN, FP], [FN, TP]]`:** `{test_metrics['confusion_matrix']}`",
    ]

    with open("evaluation_report.md", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines) + "\n")

    print("\nAll artifacts and evaluation_report.md saved successfully.")


if __name__ == "__main__":
    main()
