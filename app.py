import streamlit as st
import pickle
import numpy as np
import pandas as pd
import json
import shap
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')

# ── Page config ──
st.set_page_config(
    page_title="FraudShield — ML Detection System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Global CSS ──
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@400;600;700;800&family=JetBrains+Mono:wght@300;400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Syne', sans-serif;
    background-color: #0a0a0f;
    color: #e8e8f0;
}

#MainMenu, footer, header { visibility: hidden; }

section[data-testid="stSidebar"] {
    background: #0f0f1a;
    border-right: 1px solid #1e1e2e;
}

.sidebar-brand {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.4rem;
    letter-spacing: -0.5px;
    color: #ffffff;
    padding: 0.5rem 0 1rem 0;
    border-bottom: 1px solid #1e1e2e;
    margin-bottom: 1.5rem;
}
.sidebar-brand span { color: #ff3c5f; }

.main .block-container {
    padding: 2.5rem 3rem;
    max-width: 1200px;
}

.page-header {
    margin-bottom: 2.5rem;
    padding-bottom: 1.5rem;
    border-bottom: 1px solid #1e1e2e;
}
.page-title {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2.6rem;
    letter-spacing: -1px;
    color: #ffffff;
    line-height: 1.1;
    margin: 0 0 0.4rem 0;
}
.page-subtitle {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.78rem;
    color: #555570;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.metric-grid {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    background: #1e1e2e;
    border: 1px solid #1e1e2e;
    border-radius: 10px;
    overflow: hidden;
    margin-bottom: 2.5rem;
}
.metric-card {
    background: #0f0f1a;
    padding: 1.5rem 1.8rem;
}
.metric-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    color: #444460;
    margin-bottom: 0.6rem;
}
.metric-value {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 2rem;
    color: #ffffff;
    letter-spacing: -1px;
    line-height: 1;
}
.metric-value.accent { color: #ff3c5f; }
.metric-value.dim { color: #888899; font-size: 1.5rem; }

.section-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: #ff3c5f;
    margin: 2rem 0 1rem 0;
}

.info-block {
    background: #0f0f1a;
    border: 1px solid #1e1e2e;
    border-left: 3px solid #ff3c5f;
    border-radius: 0 8px 8px 0;
    padding: 1.2rem 1.5rem;
    margin: 1rem 0;
    font-size: 0.92rem;
    line-height: 1.7;
    color: #aaaacc;
}

.model-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    margin-top: 1rem;
}
.model-table th {
    text-align: left;
    padding: 0.7rem 1rem;
    background: #0f0f1a;
    color: #444460;
    font-size: 0.68rem;
    text-transform: uppercase;
    letter-spacing: 0.12em;
    border-bottom: 1px solid #1e1e2e;
}
.model-table td {
    padding: 0.85rem 1rem;
    border-bottom: 1px solid #111120;
    color: #aaaacc;
}
.model-table tr.winner td {
    color: #ffffff;
    background: #13131f;
}
.model-table tr.winner td:first-child {
    border-left: 2px solid #ff3c5f;
}
.badge {
    display: inline-block;
    font-size: 0.6rem;
    font-weight: 700;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    padding: 0.2rem 0.5rem;
    border-radius: 3px;
    background: #ff3c5f22;
    color: #ff3c5f;
    border: 1px solid #ff3c5f44;
    margin-left: 0.5rem;
    vertical-align: middle;
}

.result-fraud {
    background: #1a0808;
    border: 1px solid #ff3c5f44;
    border-left: 4px solid #ff3c5f;
    border-radius: 8px;
    padding: 1.8rem 2rem;
    margin: 1.5rem 0;
}
.result-legit {
    background: #081a0e;
    border: 1px solid #00d68f44;
    border-left: 4px solid #00d68f;
    border-radius: 8px;
    padding: 1.8rem 2rem;
    margin: 1.5rem 0;
}
.result-label {
    font-family: 'Syne', sans-serif;
    font-weight: 800;
    font-size: 1.8rem;
    letter-spacing: -0.5px;
    margin-bottom: 0.4rem;
}
.result-label.fraud { color: #ff3c5f; }
.result-label.legit { color: #00d68f; }
.result-confidence {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #666680;
}
.conf-bar-wrap {
    margin: 1rem 0;
    background: #1a1a2e;
    border-radius: 3px;
    height: 4px;
    overflow: hidden;
}
.conf-bar {
    height: 100%;
    border-radius: 3px;
}
.conf-bar.fraud { background: #ff3c5f; }
.conf-bar.legit { background: #00d68f; }

.footer {
    margin-top: 4rem;
    padding-top: 1.5rem;
    border-top: 1px solid #1e1e2e;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: #333348;
    display: flex;
    justify-content: space-between;
}

div[data-testid="stSlider"] label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    color: #666680 !important;
}
div[data-testid="stNumberInput"] label {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
    color: #666680 !important;
}
.stButton button {
    background: #ff3c5f !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 6px !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    padding: 0.65rem 2rem !important;
    width: 100% !important;
}
.stButton button:hover { opacity: 0.85 !important; }
</style>
""", unsafe_allow_html=True)


# ── Load model, preprocessor & config ──
@st.cache_resource
def load_artifacts():
    with open('models/final_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/preprocessor.pkl', 'rb') as f:
        preprocessor = pickle.load(f)
    with open('models/model_config.json', 'r', encoding='utf-8') as f:
        config = json.load(f)
    return model, preprocessor, config

model, preprocessor, config = load_artifacts()
threshold = config['threshold']
test_res = config['test_results_final']
ds_stats = config['dataset']


# ── Sidebar ──
with st.sidebar:
    st.markdown('<div class="sidebar-brand">Fraud<span>Shield</span></div>', unsafe_allow_html=True)

    page = st.radio("", ["Overview", "Predict", "Model Insights"], label_visibility="collapsed")

    st.markdown("---")
    st.markdown(f"""
    <div style="font-family:'JetBrains Mono',monospace; font-size:0.68rem; color:#333348; line-height:2;">
        MODEL &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp; {config['model_name']}<br>
        THRESHOLD &nbsp; {threshold:.2f}<br>
        TEST PR-AUC {test_res['pr_auc']:.4f}<br>
        TEST ROC-AUC {test_res['roc_auc']:.4f}<br>
        DATASET &nbsp;&nbsp;&nbsp;&nbsp; ULB / Kaggle
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>" * 8, unsafe_allow_html=True)
    st.markdown("""
    <div style="font-family:'JetBrains Mono',monospace; font-size:0.65rem; color:#222238; line-height:1.8;">
        Built by Shashikiran BS<br>
        github.com/shashikiranbs2006
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════
# PAGE 1 — OVERVIEW
# ════════════════════════
if page == "Overview":
    st.markdown("""
    <div class="page-header">
        <div class="page-title">Credit Card<br>Fraud Detection</div>
        <div class="page-subtitle">ML-powered transaction risk scoring — XGBoost + SHAP explainability</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metric-grid">
        <div class="metric-card">
            <div class="metric-label">Clean Transactions</div>
            <div class="metric-value">{ds_stats['clean_rows']:,}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Fraud Cases</div>
            <div class="metric-value accent">{ds_stats['clean_fraud']:,}</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Fraud Rate</div>
            <div class="metric-value dim">{ds_stats['fraud_rate_pct']:.2f}%</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Test PR-AUC / ROC-AUC</div>
            <div class="metric-value">{test_res['pr_auc']:.4f} / {test_res['roc_auc']:.4f}</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">The Problem</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-block">
        Banks process millions of transactions every day. Fraud is rare — only {ds_stats['fraud_rate_pct']:.2f}% of deduplicated transactions —
        but every missed case results in direct financial loss. Traditional rule-based systems fail to catch
        complex fraud patterns that evolve over time. This system uses machine learning to learn those patterns
        from {ds_stats['clean_rows']:,} deduplicated historical transactions ({ds_stats['duplicates_removed']:,} exact duplicates removed before splitting).
        <br><br>
        The core challenge is extreme class imbalance: a naive model that always predicts legitimate achieves over 99.8% accuracy
        while catching zero fraud. This system addresses that using leakage-free preprocessing, SMOTE/class-weight training,
        and cost-based threshold tuning on a dedicated validation set, evaluated on Precision, Recall, F1, PR-AUC, ROC-AUC, and Confusion Matrix.
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Validation Model Comparison (t = 0.50)</div>', unsafe_allow_html=True)
    val_rows_html = ""
    for m_name, m_vals in config['val_results_default_050'].items():
        is_winner = (m_name == config['model_name'])
        row_cls = ' class="winner"' if is_winner else ''
        badge = ' <span class="badge">Selected</span>' if is_winner else ''
        val_rows_html += (
            f'<tr{row_cls}>'
            f'<td>{m_name}{badge}</td>'
            f'<td>{m_vals["precision"]:.4f}</td>'
            f'<td>{m_vals["recall"]:.4f}</td>'
            f'<td>{m_vals["f1"]:.4f}</td>'
            f'<td>{m_vals["pr_auc"]:.4f}</td>'
            f'<td>{m_vals["roc_auc"]:.4f}</td>'
            f'<td>{m_vals["confusion_matrix"]}</td>'
            f'</tr>'
        )
    st.markdown(f"""
    <table class="model-table">
        <thead>
            <tr>
                <th>Model</th><th>Precision</th><th>Recall</th><th>F1</th><th>PR-AUC</th><th>ROC-AUC</th><th>CM [[TN,FP],[FN,TP]]</th>
            </tr>
        </thead>
        <tbody>
            {val_rows_html}
        </tbody>
    </table>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Final Held-Out Test Result</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-block">
        <strong style="color:#ffffff;">{config['model_name']} @ threshold {threshold:.2f}</strong> —
        Precision: <strong style="color:#ffffff;">{test_res['precision']:.4f}</strong> &nbsp;|&nbsp;
        Recall: <strong style="color:#ffffff;">{test_res['recall']:.4f}</strong> &nbsp;|&nbsp;
        F1: <strong style="color:#ffffff;">{test_res['f1']:.4f}</strong> &nbsp;|&nbsp;
        PR-AUC: <strong style="color:#ffffff;">{test_res['pr_auc']:.4f}</strong> &nbsp;|&nbsp;
        ROC-AUC: <strong style="color:#ffffff;">{test_res['roc_auc']:.4f}</strong> &nbsp;|&nbsp;
        Confusion Matrix: <strong style="color:#ffffff;">{test_res['confusion_matrix']}</strong>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">System Architecture (Leakage-Free)</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-block">
        <strong style="color:#ffffff;">Data & Deduplication</strong> — {ds_stats['raw_rows']:,} raw rows checked for exact duplicates;
        {ds_stats['duplicates_removed']:,} duplicates removed prior to splitting, leaving {ds_stats['clean_rows']:,} unique transactions.
        <br><br>
        <strong style="color:#ffffff;">Stratified 60/20/20 Split</strong> — Split into Train ({ds_stats['train_rows']:,}), Validation ({ds_stats['val_rows']:,}),
        and Test ({ds_stats['test_rows']:,}) before any scaling or resampling, with 0 duplicate overlap across splits.
        <br><br>
        <strong style="color:#ffffff;">Preprocessing & CV</strong> — StandardScaler on Amount & Time and SMOTE are wrapped in an
        <code>imblearn.pipeline.Pipeline</code> so 5-fold Stratified CV fits scalers and SMOTE strictly on training folds.
        <br><br>
        <strong style="color:#ffffff;">Cost-Based Threshold Tuning</strong> — Threshold tuned on Validation using
        Cost = FN &times; {config['cost_fn']:.0f} + FP &times; {config['cost_fp']:.0f}, selecting threshold {threshold:.2f}.
        Test set evaluated once at the end.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        <span>FraudShield — Credit Card Fraud Detection System</span>
        <span>Shashikiran BS &nbsp;|&nbsp; github.com/shashikiranbs2006</span>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════
# PAGE 2 — PREDICT
# ════════════════════════
elif page == "Predict":
    st.markdown("""
    <div class="page-header">
        <div class="page-title">Transaction<br>Risk Scoring</div>
        <div class="page-subtitle">Enter transaction parameters — model returns fraud probability with SHAP explanation</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.68rem;text-transform:uppercase;letter-spacing:0.12em;color:#444460;margin-bottom:0.8rem;">Transaction Info</p>', unsafe_allow_html=True)
        amount  = st.number_input("Amount (USD)", min_value=0.0, max_value=30000.0, value=149.62, step=1.0)
        time_val = st.number_input("Time (seconds elapsed)", min_value=0.0, max_value=200000.0, value=52120.0)
        st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.68rem;text-transform:uppercase;letter-spacing:0.12em;color:#444460;margin:1.2rem 0 0.8rem 0;">V1 — V10</p>', unsafe_allow_html=True)
        v1  = st.slider("V1",  -5.0, 5.0, -1.36, 0.01)
        v2  = st.slider("V2",  -5.0, 5.0,  0.00, 0.01)
        v3  = st.slider("V3",  -5.0, 5.0,  1.62, 0.01)
        v4  = st.slider("V4",  -5.0, 5.0,  0.00, 0.01)
        v5  = st.slider("V5",  -5.0, 5.0,  0.00, 0.01)
        v6  = st.slider("V6",  -5.0, 5.0,  0.00, 0.01)
        v7  = st.slider("V7",  -5.0, 5.0,  0.00, 0.01)
        v8  = st.slider("V8",  -5.0, 5.0,  0.00, 0.01)
        v9  = st.slider("V9",  -5.0, 5.0,  0.00, 0.01)
        v10 = st.slider("V10", -5.0, 5.0,  0.00, 0.01)

    with col2:
        st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.68rem;text-transform:uppercase;letter-spacing:0.12em;color:#444460;margin-bottom:0.8rem;">V11 — V20</p>', unsafe_allow_html=True)
        v11 = st.slider("V11", -5.0, 5.0, 0.00, 0.01)
        v12 = st.slider("V12", -5.0, 5.0, 0.00, 0.01)
        v13 = st.slider("V13", -5.0, 5.0, 0.00, 0.01)
        v14 = st.slider("V14", -5.0, 5.0, 0.00, 0.01)
        v15 = st.slider("V15", -5.0, 5.0, 0.00, 0.01)
        v16 = st.slider("V16", -5.0, 5.0, 0.00, 0.01)
        v17 = st.slider("V17", -5.0, 5.0, 0.00, 0.01)
        v18 = st.slider("V18", -5.0, 5.0, 0.00, 0.01)
        v19 = st.slider("V19", -5.0, 5.0, 0.00, 0.01)
        v20 = st.slider("V20", -5.0, 5.0, 0.00, 0.01)

    with col3:
        st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.68rem;text-transform:uppercase;letter-spacing:0.12em;color:#444460;margin-bottom:0.8rem;">V21 — V28</p>', unsafe_allow_html=True)
        v21 = st.slider("V21", -5.0, 5.0, 0.00, 0.01)
        v22 = st.slider("V22", -5.0, 5.0, 0.00, 0.01)
        v23 = st.slider("V23", -5.0, 5.0, 0.00, 0.01)
        v24 = st.slider("V24", -5.0, 5.0, 0.00, 0.01)
        v25 = st.slider("V25", -5.0, 5.0, 0.00, 0.01)
        v26 = st.slider("V26", -5.0, 5.0, 0.00, 0.01)
        v27 = st.slider("V27", -5.0, 5.0, 0.00, 0.01)
        v28 = st.slider("V28", -5.0, 5.0, 0.00, 0.01)
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("Run Prediction", use_container_width=True)

    if predict_btn:
        raw_df = pd.DataFrame([{
            "V1": v1, "V2": v2, "V3": v3, "V4": v4, "V5": v5,
            "V6": v6, "V7": v7, "V8": v8, "V9": v9, "V10": v10,
            "V11": v11, "V12": v12, "V13": v13, "V14": v14, "V15": v15,
            "V16": v16, "V17": v17, "V18": v18, "V19": v19, "V20": v20,
            "V21": v21, "V22": v22, "V23": v23, "V24": v24, "V25": v25,
            "V26": v26, "V27": v27, "V28": v28,
            "Amount": amount, "Time": time_val,
        }])
        features = preprocessor.transform(raw_df)
        feature_names = config['feature_names']
        features_df = pd.DataFrame(features, columns=feature_names)

        proba = float(model.predict_proba(features)[0][1])
        prediction = int(proba >= threshold)

        st.markdown("---")
        res_col1, res_col2 = st.columns([1.4, 1])

        with res_col1:
            if prediction == 1:
                st.markdown(f"""
                <div class="result-fraud">
                    <div class="result-label fraud">Fraud Detected</div>
                    <div class="result-confidence">Model confidence: {proba*100:.2f}% fraud probability</div>
                    <div class="conf-bar-wrap"><div class="conf-bar fraud" style="width:{proba*100:.1f}%"></div></div>
                    <div style="font-size:0.85rem;color:#884455;margin-top:0.8rem;line-height:1.6;">
                        This transaction exceeds the risk threshold of {threshold*100:.0f}%.
                        Flagged for immediate review. Do not process without manual verification.
                    </div>
                </div>
                """, unsafe_allow_html=True)
            else:
                st.markdown(f"""
                <div class="result-legit">
                    <div class="result-label legit">Legitimate</div>
                    <div class="result-confidence">Fraud probability: {proba*100:.2f}% — below threshold</div>
                    <div class="conf-bar-wrap"><div class="conf-bar legit" style="width:{(1-proba)*100:.1f}%"></div></div>
                    <div style="font-size:0.85rem;color:#445544;margin-top:0.8rem;line-height:1.6;">
                        Transaction cleared. Risk score is below the {threshold*100:.0f}% threshold. No action required.
                    </div>
                </div>
                """, unsafe_allow_html=True)

        with res_col2:
            st.markdown("""<div style="background:#0f0f1a;border:1px solid #1e1e2e;border-radius:8px;padding:1.2rem 1.5rem;">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.65rem;text-transform:uppercase;letter-spacing:0.12em;color:#444460;margin-bottom:1rem;">Score Breakdown</div>
            """, unsafe_allow_html=True)
            st.metric("Fraud Probability", f"{proba*100:.2f}%")
            st.metric("Decision Threshold", f"{threshold*100:.0f}%")
            st.metric("Final Verdict", "FRAUD" if prediction == 1 else "CLEAR")
            st.markdown("</div>", unsafe_allow_html=True)

        st.markdown('<div class="section-header" style="margin-top:2rem;">SHAP Explanation — Why This Score</div>', unsafe_allow_html=True)
        st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.75rem;color:#444460;margin-bottom:1rem;">Each bar shows how much that feature pushed the score toward fraud (positive) or away from it (negative).</p>', unsafe_allow_html=True)

        with st.spinner("Calculating SHAP values..."):
            explainer = shap.TreeExplainer(model)
            shap_vals = explainer.shap_values(features_df)
            plt.style.use('dark_background')
            fig, ax = plt.subplots(figsize=(11, 5))
            fig.patch.set_facecolor('#0f0f1a')
            ax.set_facecolor('#0f0f1a')
            shap.waterfall_plot(
                shap.Explanation(
                    values=shap_vals[0],
                    base_values=explainer.expected_value,
                    data=features_df.iloc[0],
                    feature_names=feature_names
                ),
                show=False
            )
            plt.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close()

    st.markdown("""
    <div class="footer">
        <span>FraudShield — Credit Card Fraud Detection System</span>
        <span>Shashikiran BS &nbsp;|&nbsp; github.com/shashikiranbs2006</span>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════
# PAGE 3 — MODEL INSIGHTS
# ════════════════════════
elif page == "Model Insights":
    st.markdown("""
    <div class="page-header">
        <div class="page-title">Model<br>Insights</div>
        <div class="page-subtitle">Evaluation metrics, confusion matrices, ROC curves, and SHAP analysis</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="section-header">Confusion Matrices — All Models</div>', unsafe_allow_html=True)
    st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.75rem;color:#444460;margin-bottom:1rem;">Rows = actual class. Columns = predicted class. True Positives (fraud caught) in bottom-right cell.</p>', unsafe_allow_html=True)
    st.image("plot_confusion_matrices.png", use_column_width=True)

    st.markdown('<div class="section-header">ROC Curves</div>', unsafe_allow_html=True)
    st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.75rem;color:#444460;margin-bottom:1rem;">Area Under Curve (AUC) measures separation between fraud and legitimate. Closer to 1.0 is better. Random classifier = 0.5.</p>', unsafe_allow_html=True)
    st.image("plot_roc_curves.png", use_column_width=True)

    st.markdown('<div class="section-header">SHAP — Global Feature Importance</div>', unsafe_allow_html=True)
    st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.75rem;color:#444460;margin-bottom:1rem;">Average impact of each feature across all test transactions. V14, V12, V10, V4 drive the fraud score most.</p>', unsafe_allow_html=True)
    st.image("plot_shap_global.png", use_column_width=True)

    st.markdown('<div class="section-header">SHAP — Feature Impact Direction</div>', unsafe_allow_html=True)
    st.markdown('<p style="font-family:\'JetBrains Mono\',monospace;font-size:0.75rem;color:#444460;margin-bottom:1rem;">Each dot = one transaction. Red = high feature value. Blue = low. X-axis = direction of impact on prediction.</p>', unsafe_allow_html=True)
    st.image("plot_shap_dot.png", use_column_width=True)

    val_tuned = config['val_selected_tuned']
    val_default = config['val_results_default_050'][config['model_name']]
    st.markdown('<div class="section-header">Key Findings</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="info-block">
        <strong style="color:#ffffff;">Model Selection</strong> — {config['model_name']} achieved the highest Validation PR-AUC
        ({val_default['pr_auc']:.4f}, ROC-AUC {val_default['roc_auc']:.4f}) among Logistic Regression, XGBoost (Class Weights), and XGBoost (SMOTE).<br><br>
        <strong style="color:#ffffff;">Cost-Based Threshold Tuning</strong> — Minimizing Validation Cost (FN={config['cost_fn']:.0f}, FP={config['cost_fp']:.0f})
        shifted the threshold from 0.50 to {threshold:.2f}, moving Validation Precision from {val_default['precision']:.4f} to {val_tuned['precision']:.4f}
        and Recall from {val_default['recall']:.4f} to {val_tuned['recall']:.4f} (Validation cost {val_default['total_cost']:.0f} &rarr; {val_tuned['total_cost']:.0f}).<br><br>
        <strong style="color:#ffffff;">Held-Out Test Result (Run Once)</strong> — Precision={test_res['precision']:.4f}, Recall={test_res['recall']:.4f},
        F1={test_res['f1']:.4f}, PR-AUC={test_res['pr_auc']:.4f}, ROC-AUC={test_res['roc_auc']:.4f}, CM={test_res['confusion_matrix']}.
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="footer">
        <span>FraudShield — Credit Card Fraud Detection System</span>
        <span>Shashikiran BS &nbsp;|&nbsp; github.com/shashikiranbs2006</span>
    </div>
    """, unsafe_allow_html=True)