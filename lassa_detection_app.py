# ============================================
# LASSA FEVER DETECTION SYSTEM 
# ============================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import warnings
warnings.filterwarnings("ignore")

BRAND_PRIMARY = "#0B5394"
BRAND_ACCENT = "#14B8A6"
BRAND_DANGER = "#DC2626"
BRAND_NEUTRAL = "#64748B"
CHART_PALETTE = [BRAND_PRIMARY, BRAND_ACCENT, "#F59E0B", BRAND_DANGER, "#8B5CF6", "#EC4899"]
pio.templates.default = "plotly_white"

# ==================== SHAP HELPERS ====================
import io as _io_shap

def _fig_to_png_bytes(fig=None, dpi=150):
    import matplotlib.pyplot as plt
    if fig is None:
        fig = plt.gcf()
    buf = _io_shap.BytesIO()
    fig.savefig(buf, format='png', dpi=dpi, bbox_inches='tight')
    buf.seek(0)
    return buf.getvalue()

def _compute_shap_values(model_name, model, X_train, X_test_sample):
    """Pick the right SHAP explainer per model and return shap_values array (1d per sample, positive class)."""
    import shap as _shap

    if model_name in ('Random Forest', 'Gradient Boosting'):
        explainer = _shap.TreeExplainer(model)
        sv = explainer.shap_values(X_test_sample)
        # Newer SHAP returns (n, f, 2) array for binary; older returns list of 2 arrays
        if isinstance(sv, list) and len(sv) == 2:
            sv = sv[1]
        elif hasattr(sv, 'ndim') and sv.ndim == 3 and sv.shape[-1] == 2:
            sv = sv[:, :, 1]
    elif model_name == 'Logistic Regression':
        bg_n = min(200, len(X_train))
        explainer = _shap.LinearExplainer(model, X_train[:bg_n])
        sv = explainer.shap_values(X_test_sample)
    else:
        # KernelExplainer — slow, use a small background sample
        bg_n = min(50, len(X_train))
        background = _shap.sample(X_train, bg_n) if hasattr(_shap, 'sample') else X_train[:bg_n]
        explainer = _shap.KernelExplainer(model.predict_proba, background)
        sv = explainer.shap_values(X_test_sample, nsamples=100, silent=True)
        if isinstance(sv, list) and len(sv) == 2:
            sv = sv[1]
    return sv

def render_shap_section(model_name, model, X_train_scaled, X_test_scaled, feature_names, step_label, max_sample=200):
    """Render SHAP plots inline. Saves importance to st.session_state['shap_importance'][step_label]."""
    import matplotlib.pyplot as plt
    import shap as _shap

    if 'shap_importance' not in st.session_state:
        st.session_state.shap_importance = {}

    # Sample test set for SHAP (large sets are slow)
    n_test = len(X_test_scaled)
    if n_test > max_sample:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_test, size=max_sample, replace=False)
        X_test_sample = X_test_scaled[idx]
    else:
        X_test_sample = X_test_scaled

    sample_note = f"computed on {len(X_test_sample):,} test samples" + (f" (random subset of {n_test:,})" if n_test > max_sample else "")
    spinner_msg = f"Computing SHAP for {model_name} — {sample_note}…"
    if model_name == 'Support Vector Machine':
        spinner_msg += " (SVM uses KernelExplainer — may take ~1-2 minutes)"

    with st.spinner(spinner_msg):
        try:
            shap_values = _compute_shap_values(model_name, model, X_train_scaled, X_test_sample)
        except Exception as e:
            st.error(f"SHAP failed for {model_name}: {e}")
            return

    # Make sure shapes line up
    if shap_values.ndim != 2 or shap_values.shape[1] != len(feature_names):
        st.error(f"Unexpected SHAP value shape {shap_values.shape} vs features {len(feature_names)}.")
        return

    # Mean |SHAP| importance — persist for cross-step comparison
    mean_abs = np.abs(shap_values).mean(axis=0)
    importance = dict(zip(feature_names, mean_abs.tolist()))
    st.session_state.shap_importance[step_label] = {
        'model': model_name,
        'importance': importance,
        'features': list(feature_names),
        'n_samples': int(len(X_test_sample)),
    }

    safe_step = step_label.lower().replace(' ', '_').replace('/', '_')

    # ---- PLOT 1: BAR (mean |SHAP|) ----
    st.markdown(f"#### {step_label} · Global Feature Importance (mean |SHAP|)")
    st.caption("Each bar = average impact of that feature on the model's positive-class probability. Higher = more influential overall.")
    plt.figure(figsize=(8, max(4, 0.35 * len(feature_names) + 1)))
    _shap.summary_plot(shap_values, X_test_sample, feature_names=feature_names,
                       plot_type='bar', show=False, color=BRAND_PRIMARY)
    bar_fig = plt.gcf()
    st.pyplot(bar_fig, clear_figure=False)
    st.download_button(
        f"📥 Download bar plot (PNG)",
        data=_fig_to_png_bytes(bar_fig),
        file_name=f"{safe_step}_shap_bar_{model_name.lower().replace(' ', '_')}.png",
        mime="image/png",
        key=f"dl_bar_{safe_step}_{model_name}"
    )
    plt.close(bar_fig)

    # ---- PLOT 2: BEESWARM (dot summary) ----
    st.markdown(f"#### {step_label} · Beeswarm — Feature Effects by Value")
    st.caption("Each dot = one patient. Color = feature value (red high / blue low). X-axis = SHAP value (impact on positive prediction). Reveals direction and magnitude of each feature's influence.")
    plt.figure(figsize=(8, max(4, 0.35 * len(feature_names) + 1)))
    _shap.summary_plot(shap_values, X_test_sample, feature_names=feature_names, show=False)
    bee_fig = plt.gcf()
    st.pyplot(bee_fig, clear_figure=False)
    st.download_button(
        f"📥 Download beeswarm (PNG)",
        data=_fig_to_png_bytes(bee_fig),
        file_name=f"{safe_step}_shap_beeswarm_{model_name.lower().replace(' ', '_')}.png",
        mime="image/png",
        key=f"dl_bee_{safe_step}_{model_name}"
    )
    plt.close(bee_fig)

    # ---- PLOT 3: DEPENDENCE FOR TOP 3 FEATURES ----
    top_3 = sorted(importance.items(), key=lambda x: -x[1])[:3]
    st.markdown(f"#### {step_label} · Dependence Plots — Top 3 Features")
    st.caption("How a single feature's value drives the SHAP value, with vertical dispersion showing interaction effects. SHAP picks the strongest interaction partner automatically (colored).")
    dep_cols = st.columns(min(3, len(top_3)))
    for col, (feat_name, _) in zip(dep_cols, top_3):
        with col:
            try:
                feat_idx = feature_names.index(feat_name)
                plt.figure(figsize=(5.5, 4))
                _shap.dependence_plot(feat_idx, shap_values, X_test_sample,
                                       feature_names=feature_names, show=False)
                dep_fig = plt.gcf()
                st.pyplot(dep_fig, clear_figure=False)
                st.download_button(
                    f"📥 PNG",
                    data=_fig_to_png_bytes(dep_fig),
                    file_name=f"{safe_step}_shap_dependence_{feat_name}_{model_name.lower().replace(' ', '_')}.png",
                    mime="image/png",
                    key=f"dl_dep_{safe_step}_{feat_name}_{model_name}",
                    use_container_width=True
                )
                plt.close(dep_fig)
            except Exception as e:
                st.warning(f"Could not plot dependence for {feat_name}: {e}")

    # ---- IMPORTANCE TABLE ----
    st.markdown(f"#### {step_label} · Ranked Importance Table")
    imp_df = pd.DataFrame(
        sorted(importance.items(), key=lambda x: -x[1]),
        columns=["Feature", "Mean |SHAP|"]
    )
    imp_df["Rank"] = range(1, len(imp_df) + 1)
    imp_df = imp_df[["Rank", "Feature", "Mean |SHAP|"]]
    st.dataframe(imp_df, use_container_width=True, hide_index=True)

    st.success(f"✓ {step_label} explainability saved. Run other steps to see them side-by-side in the cross-step comparison below.")


GOVERNANCE_PILLARS = [
    {
        "icon": "🔒",
        "color": "#22C55E",
        "title": "Data Protection",
        "desc": "Uploaded files are processed entirely in-memory. Originals are never written to disk, logged, or persisted beyond your session.",
    },
    {
        "icon": "🏥",
        "color": "#0B5394",
        "title": "Local Processing",
        "desc": "Predictions run on the hosting server only. No data is sent to OpenAI, Google ML, AWS, or any external inference API.",
    },
    {
        "icon": "🆔",
        "color": "#8B5CF6",
        "title": "PII Minimisation",
        "desc": "ID-like columns (patient_id, case_id, row_id) are auto-detected and dropped before any model sees the data.",
    },
    {
        "icon": "📋",
        "color": "#F59E0B",
        "title": "Accountability",
        "desc": "Random seeds fixed at 42. Hyperparameters exposed. Every prediction is auditable via SHAP plots and exportable Excel reports.",
    },
    {
        "icon": "🩺",
        "color": "#DC2626",
        "title": "Clinical Boundaries",
        "desc": "Output is framed as decision support — never diagnosis. RT-PCR confirmation pathway is shown alongside every prediction.",
    },
]

def render_governance_pillars(intro_subtitle=None, show_intro=True):
    """Render the 5 Data Governance pillars as a responsive card grid."""
    if show_intro:
        intro = intro_subtitle or "Trust signals built into the platform — meaningful for hospital deployments, especially with primary patient data."
        st.markdown(f"""
        <div style="margin-top: 0.75rem;">
            <span class="section-label">Data Governance · Five Pillars</span>
            <h2 class="section-title">Built-in protections for clinical data</h2>
            <p class="section-subtitle">{intro}</p>
        </div>
        """, unsafe_allow_html=True)

    cards_html = "".join([
        f"""
        <div class="pillar-card" style="--pillar-color:{p['color']};">
            <div class="pillar-card-icon">{p['icon']}</div>
            <div class="pillar-card-title">{p['title']}</div>
            <div class="pillar-card-desc">{p['desc']}</div>
            <span class="pillar-card-status">✓ ACTIVE</span>
        </div>
        """
        for p in GOVERNANCE_PILLARS
    ])
    st.markdown(f'<div class="pillars-grid">{cards_html}</div>', unsafe_allow_html=True)

    if show_intro:
        st.caption("⚠️ Note: These pillars cover the *current secondary-data* implementation. If you ever move to primary data collection (e.g., directly from clinicians), additional ethical clearance, explicit consent flows, and a formal data-protection-impact-assessment will be required.")


def render_cross_step_comparison():
    """If multiple steps have SHAP results in session state, render a side-by-side comparison."""
    if 'shap_importance' not in st.session_state or len(st.session_state.shap_importance) < 2:
        return

    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Cross-Step Comparison</span>', unsafe_allow_html=True)
    st.markdown(f'<h3 style="margin-top:0.25rem;">SHAP Feature Importance Across {len(st.session_state.shap_importance)} Steps</h3>', unsafe_allow_html=True)
    st.caption("Shows how the SAME feature ranks differently across countries/configurations — the core Paper 2 cross-location comparison.")

    # Build a long-form dataframe
    rows = []
    for step, payload in st.session_state.shap_importance.items():
        for feat, imp in payload['importance'].items():
            rows.append({"Step": step, "Feature": feat, "Mean |SHAP|": imp, "Model": payload['model']})
    long_df = pd.DataFrame(rows)

    # Grouped bar chart
    fig_cmp = px.bar(
        long_df, x='Feature', y='Mean |SHAP|', color='Step', barmode='group',
        color_discrete_sequence=CHART_PALETTE,
        title="Feature Importance — Step-by-Step Comparison"
    )
    fig_cmp.update_layout(xaxis_tickangle=-30, height=500)
    st.plotly_chart(fig_cmp, use_container_width=True)

    # Heatmap of feature × step
    pivot = long_df.pivot_table(index='Feature', columns='Step', values='Mean |SHAP|', aggfunc='mean')
    fig_heat = px.imshow(
        pivot, color_continuous_scale='Viridis',
        labels=dict(color='Mean |SHAP|'),
        title="Feature × Step Heatmap — Stability Across Locations",
        aspect='auto'
    )
    fig_heat.update_layout(height=max(300, 28 * len(pivot.index)))
    st.plotly_chart(fig_heat, use_container_width=True)

    st.caption("📌 Reading the heatmap: bright cells = high impact in that step. A feature with uniformly bright cells across all steps = robust cross-country predictor. Variable brightness = country-specific signal.")

    # Clear button
    if st.button("🗑️ Clear saved steps and start fresh", key="clear_shap_steps"):
        st.session_state.shap_importance = {}
        st.rerun()

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from imblearn.over_sampling import SMOTE
import io

# ==================== PAGE CONFIG ====================
st.set_page_config(
    page_title="LassaShield · Clinical Detection System",
    page_icon="🦠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==================== DESIGN SYSTEM ====================
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    /* Hide Streamlit chrome */
    #MainMenu, footer, header {visibility: hidden;}
    .stDeployButton, [data-testid="stStatusWidget"] {display: none;}

    html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }

    .stApp {
        background: linear-gradient(180deg, #F8FAFC 0%, #EFF6FF 60%, #F8FAFC 100%);
    }

    .main .block-container {
        padding-top: 1.5rem;
        padding-bottom: 4rem;
        max-width: 1400px;
    }

    /* === HERO === */
    .hero {
        background: linear-gradient(135deg, #0B5394 0%, #1E40AF 45%, #14B8A6 100%);
        border-radius: 22px;
        padding: 2.75rem 3rem;
        margin-bottom: 2rem;
        box-shadow: 0 24px 60px -16px rgba(11,83,148,0.45);
        color: white;
        position: relative;
        overflow: hidden;
    }
    .hero::before {
        content: '';
        position: absolute; top: -40%; right: -8%;
        width: 520px; height: 520px;
        background: radial-gradient(circle, rgba(255,255,255,0.12) 0%, transparent 65%);
        border-radius: 50%;
    }
    .hero::after {
        content: '';
        position: absolute; bottom: -60%; left: -5%;
        width: 400px; height: 400px;
        background: radial-gradient(circle, rgba(20,184,166,0.25) 0%, transparent 65%);
        border-radius: 50%;
    }
    .hero-content { position: relative; z-index: 1; }
    .hero-badge {
        display: inline-flex; align-items: center; gap: 0.5rem;
        background: rgba(255,255,255,0.18);
        backdrop-filter: blur(10px);
        padding: 0.4rem 1rem;
        border-radius: 999px;
        font-size: 0.75rem; font-weight: 600;
        color: white; margin-bottom: 1.25rem;
        border: 1px solid rgba(255,255,255,0.22);
        letter-spacing: 0.08em; text-transform: uppercase;
    }
    .pulse-dot {
        width: 8px; height: 8px; background: #4ADE80;
        border-radius: 50%; box-shadow: 0 0 0 0 rgba(74,222,128,0.8);
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { box-shadow: 0 0 0 0 rgba(74,222,128,0.7); }
        70% { box-shadow: 0 0 0 10px rgba(74,222,128,0); }
        100% { box-shadow: 0 0 0 0 rgba(74,222,128,0); }
    }
    .hero-title {
        font-size: 2.85rem; font-weight: 800;
        line-height: 1.05; margin: 0 0 0.6rem 0;
        letter-spacing: -0.025em;
    }
    .hero-tagline {
        font-size: 0.95rem; font-weight: 600;
        opacity: 0.92; margin-bottom: 1rem;
        letter-spacing: 0.02em;
    }
    .hero-subtitle {
        font-size: 1.05rem; font-weight: 400;
        opacity: 0.92; max-width: 760px; line-height: 1.6;
    }
    .hero-stats {
        display: flex; flex-wrap: wrap; gap: 2.5rem;
        margin-top: 1.75rem; padding-top: 1.5rem;
        border-top: 1px solid rgba(255,255,255,0.22);
    }
    .hero-stat-value {
        display: block; font-size: 1.5rem; font-weight: 700; line-height: 1;
    }
    .hero-stat-label {
        display: block; font-size: 0.75rem; opacity: 0.85;
        margin-top: 0.3rem; letter-spacing: 0.04em;
    }

    /* === SECTION HEADERS === */
    .section-label {
        display: inline-block;
        font-size: 0.7rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.12em;
        color: #14B8A6; margin-bottom: 0.4rem;
    }
    .section-title {
        font-size: 1.6rem; font-weight: 700;
        color: #0F172A; margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .section-subtitle {
        font-size: 0.95rem; color: #64748B;
        margin-bottom: 1.5rem;
    }

    /* === METRIC CARDS === */
    [data-testid="stMetric"] {
        background: white;
        padding: 1.1rem 1.4rem;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04), 0 4px 16px rgba(11,83,148,0.05);
        transition: all 0.2s ease;
    }
    [data-testid="stMetric"]:hover {
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(11,83,148,0.12);
        border-color: #14B8A6;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.72rem !important; font-weight: 600 !important;
        text-transform: uppercase !important; letter-spacing: 0.06em !important;
        color: #64748B !important;
    }
    [data-testid="stMetricValue"] {
        font-size: 1.85rem !important; font-weight: 700 !important;
        color: #0F172A !important; letter-spacing: -0.02em !important;
    }
    [data-testid="stMetricDelta"] { font-size: 0.85rem !important; }

    /* === TABS === */
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
        background: white;
        padding: 0.5rem;
        border-radius: 14px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        margin-bottom: 1.25rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.7rem 1.4rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.92rem;
        color: #475569;
        background: transparent;
        border: none;
        transition: all 0.15s ease;
    }
    .stTabs [data-baseweb="tab"]:hover {
        background: #F1F5F9;
        color: #0B5394;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, #0B5394 0%, #14B8A6 100%) !important;
        color: white !important;
        box-shadow: 0 4px 14px rgba(11,83,148,0.28);
    }
    .stTabs [data-baseweb="tab-highlight"] { display: none; }
    .stTabs [data-baseweb="tab-border"] { display: none; }

    /* === BUTTONS === */
    .stButton > button, .stDownloadButton > button {
        background: linear-gradient(135deg, #0B5394 0%, #14B8A6 100%);
        color: white !important;
        border: none;
        padding: 0.75rem 1.75rem;
        border-radius: 10px;
        font-weight: 600;
        font-size: 0.95rem;
        transition: all 0.2s ease;
        box-shadow: 0 4px 14px rgba(11,83,148,0.25);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 22px rgba(11,83,148,0.38);
        filter: brightness(1.05);
    }
    .stButton > button:active, .stDownloadButton > button:active {
        transform: translateY(0);
    }

    /* === SIDEBAR === */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%);
        border-right: 1px solid #E2E8F0;
    }
    [data-testid="stSidebar"] .block-container { padding-top: 2rem; }
    .sidebar-brand {
        text-align: center;
        padding: 0.5rem 0 1.5rem 0;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 1.25rem;
    }
    .sidebar-brand-icon {
        font-size: 2.5rem;
        background: linear-gradient(135deg, #0B5394 0%, #14B8A6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        display: inline-block;
        margin-bottom: 0.25rem;
    }
    .sidebar-brand-title {
        font-size: 1.2rem; font-weight: 800;
        color: #0B5394; margin: 0;
        letter-spacing: -0.02em;
    }
    .sidebar-brand-subtitle {
        font-size: 0.65rem; color: #64748B;
        text-transform: uppercase; letter-spacing: 0.12em;
        margin-top: 0.2rem; font-weight: 600;
    }
    .sidebar-section {
        font-size: 0.7rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.1em;
        color: #14B8A6;
        margin: 1.25rem 0 0.5rem 0;
    }

    /* === FEATURE CARDS (LANDING) === */
    .feature-card {
        background: white;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1.75rem;
        height: 100%;
        transition: all 0.25s ease;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .feature-card:hover {
        transform: translateY(-4px);
        box-shadow: 0 16px 36px rgba(11,83,148,0.12);
        border-color: #14B8A6;
    }
    .feature-card-step {
        display: inline-block;
        font-size: 0.7rem; font-weight: 700;
        color: #14B8A6;
        background: #F0FDFA;
        padding: 0.25rem 0.6rem;
        border-radius: 999px;
        letter-spacing: 0.08em;
        margin-bottom: 0.75rem;
    }
    .feature-card-icon { font-size: 2.2rem; margin-bottom: 0.75rem; line-height: 1; }
    .feature-card-title {
        font-size: 1.1rem; font-weight: 700;
        color: #0F172A; margin-bottom: 0.5rem;
    }
    .feature-card-text {
        font-size: 0.92rem; color: #64748B; line-height: 1.55;
    }

    /* === ALERTS === */
    .stAlert {
        border-radius: 12px;
        border: none;
        padding: 1rem 1.25rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }

    /* === DATAFRAMES === */
    [data-testid="stDataFrame"] {
        border-radius: 12px;
        overflow: hidden;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }

    /* === FILE UPLOADER === */
    [data-testid="stFileUploader"] section {
        background: white;
        padding: 1rem;
        border-radius: 12px;
        border: 2px dashed #CBD5E1;
        transition: all 0.2s ease;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #14B8A6;
        background: #F0FDFA;
    }

    /* === SELECTBOX / SLIDER === */
    .stSelectbox > div > div, .stTextInput > div > div > input {
        border-radius: 10px;
        border-color: #E2E8F0;
    }

    /* === HEADINGS === */
    h1, h2, h3, h4, h5 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.02em;
    }
    h3 { font-size: 1.35rem; margin-top: 1.25rem; }
    h4 { font-size: 1.1rem; margin-top: 1rem; color: #0B5394; }

    /* === FOOTER === */
    .app-footer {
        margin-top: 4rem;
        padding: 2rem 0 1rem 0;
        border-top: 1px solid #E2E8F0;
        text-align: center;
        color: #64748B;
        font-size: 0.85rem;
        line-height: 1.7;
    }
    .app-footer-brand {
        font-weight: 800;
        background: linear-gradient(135deg, #0B5394 0%, #14B8A6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1rem;
    }
    .app-footer-disclaimer {
        font-size: 0.78rem; color: #94A3B8;
        max-width: 640px; margin: 0.5rem auto 0;
    }

    /* === DIVIDERS === */
    hr {
        border: none;
        height: 1px;
        background: linear-gradient(90deg, transparent, #E2E8F0 20%, #E2E8F0 80%, transparent);
        margin: 2rem 0;
    }

    /* === GOVERNANCE PILLARS === */
    .pillars-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 0.85rem;
        margin-top: 1rem;
    }
    .pillar-card {
        background: white;
        border: 1px solid #E2E8F0;
        border-top: 3px solid var(--pillar-color, #14B8A6);
        border-radius: 14px;
        padding: 1.25rem 1.1rem 1.1rem 1.1rem;
        transition: all 0.2s ease;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
        position: relative;
    }
    .pillar-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 12px 26px rgba(0,0,0,0.08);
    }
    .pillar-card-icon {
        font-size: 1.75rem;
        line-height: 1;
        margin-bottom: 0.5rem;
    }
    .pillar-card-title {
        font-size: 0.95rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.01em;
        margin-bottom: 0.35rem;
    }
    .pillar-card-desc {
        font-size: 0.8rem;
        color: #64748B;
        line-height: 1.5;
        margin-bottom: 0.75rem;
    }
    .pillar-card-status {
        display: inline-flex; align-items: center; gap: 0.3rem;
        font-size: 0.65rem; font-weight: 700;
        color: #15803D;
        background: #F0FDF4;
        padding: 0.2rem 0.55rem;
        border-radius: 999px;
        letter-spacing: 0.06em;
        border: 1px solid #BBF7D0;
    }
    @media (max-width: 1024px) {
        .pillars-grid { grid-template-columns: repeat(3, 1fr); }
        .pillar-card:nth-child(4), .pillar-card:nth-child(5) { grid-column: span 1; }
    }
    @media (max-width: 640px) {
        .pillars-grid { grid-template-columns: 1fr; }
    }

    /* === UPLOAD CTA (MAIN AREA — MOBILE FIRST) === */
    .upload-cta {
        background: white;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #14B8A6;
        border-radius: 14px;
        padding: 1.5rem 1.75rem;
        margin-bottom: 1rem;
        display: flex;
        align-items: center;
        gap: 1.5rem;
        box-shadow: 0 4px 18px rgba(11,83,148,0.06);
    }
    .upload-cta-icon {
        font-size: 2.75rem; line-height: 1;
        flex-shrink: 0;
    }
    .upload-cta-title {
        font-size: 1.35rem; font-weight: 700;
        color: #0F172A; margin: 0.25rem 0 0.35rem 0;
        letter-spacing: -0.02em;
    }
    .upload-cta-text {
        font-size: 0.95rem; color: #64748B; margin: 0;
    }

    /* Make Streamlit's file uploader prominent */
    [data-testid="stFileUploader"] {
        margin-bottom: 1.5rem;
    }
    [data-testid="stFileUploader"] section {
        padding: 1.5rem;
        min-height: 110px;
    }

    /* === DATASET TILES (RESPONSIVE GRID) === */
    .dataset-tiles {
        display: grid;
        grid-template-columns: 1fr 1fr 1fr;
        gap: 1rem;
        margin-top: 1rem;
    }
    .dataset-tile {
        padding: 0.85rem;
        background: #F8FAFC;
        border-radius: 10px;
    }
    .dataset-tile-flag {
        font-size: 0.7rem; font-weight: 700;
        color: #14B8A6; letter-spacing: 0.08em;
    }
    .dataset-tile-count {
        font-size: 1.4rem; font-weight: 700;
        color: #0F172A; margin-top: 0.25rem;
    }
    .dataset-tile-source {
        font-size: 0.78rem; color: #64748B;
    }

    /* === MOBILE / RESPONSIVE BREAKPOINTS === */
    @media (max-width: 768px) {
        .main .block-container {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
            padding-top: 1rem !important;
        }

        /* Hero shrinks */
        .hero {
            padding: 1.75rem 1.25rem;
            border-radius: 16px;
            margin-bottom: 1.25rem;
        }
        .hero-title { font-size: 1.85rem; }
        .hero-tagline { font-size: 0.85rem; }
        .hero-subtitle { font-size: 0.9rem; }
        .hero-stats {
            flex-direction: row;
            flex-wrap: wrap;
            gap: 1.25rem 1.5rem;
            margin-top: 1.25rem;
            padding-top: 1rem;
        }
        .hero-stat-value { font-size: 1.2rem; }
        .hero-stat-label { font-size: 0.7rem; }

        /* Stack ALL Streamlit columns vertically on mobile */
        [data-testid="stHorizontalBlock"] {
            flex-direction: column !important;
            gap: 0.75rem !important;
        }
        [data-testid="stHorizontalBlock"] > [data-testid="column"],
        [data-testid="stHorizontalBlock"] > div {
            width: 100% !important;
            flex: 1 1 100% !important;
            min-width: 100% !important;
        }

        /* Upload CTA stacks vertically */
        .upload-cta {
            flex-direction: column;
            text-align: center;
            padding: 1.5rem 1.25rem;
            gap: 0.75rem;
        }
        .upload-cta-icon { font-size: 2.5rem; }
        .upload-cta-title { font-size: 1.15rem; }
        .upload-cta-text { font-size: 0.88rem; }

        /* Dataset tiles stack */
        .dataset-tiles { grid-template-columns: 1fr !important; }

        /* Tabs scroll horizontally on mobile */
        .stTabs [data-baseweb="tab-list"] {
            overflow-x: auto;
            flex-wrap: nowrap;
            scrollbar-width: none;
            -ms-overflow-style: none;
        }
        .stTabs [data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
        .stTabs [data-baseweb="tab"] {
            white-space: nowrap;
            padding: 0.6rem 1rem;
            font-size: 0.85rem;
            flex-shrink: 0;
        }

        /* Bigger touch targets */
        .stButton > button, .stDownloadButton > button {
            padding: 0.85rem 1.5rem;
            font-size: 0.95rem;
            width: 100%;
        }

        /* Section titles smaller */
        .section-title { font-size: 1.25rem; }
        .section-subtitle { font-size: 0.88rem; }

        /* Metrics shrink slightly */
        [data-testid="stMetricValue"] { font-size: 1.4rem !important; }
        [data-testid="stMetric"] { padding: 0.85rem 1rem; }

        /* File uploader bigger and more inviting */
        [data-testid="stFileUploader"] section {
            padding: 1.25rem 1rem;
            min-height: 100px;
        }
        [data-testid="stFileUploaderDropzone"] button {
            width: 100%;
            padding: 0.85rem;
            font-size: 0.95rem;
        }

        /* Make the sidebar collapse toggle button much more visible */
        [data-testid="stSidebarCollapsedControl"],
        [data-testid="collapsedControl"] {
            background: linear-gradient(135deg, #0B5394 0%, #14B8A6 100%) !important;
            border-radius: 12px !important;
            padding: 0.5rem !important;
            box-shadow: 0 4px 14px rgba(11,83,148,0.4) !important;
            top: 1rem !important;
            left: 0.75rem !important;
        }
        [data-testid="stSidebarCollapsedControl"] svg,
        [data-testid="collapsedControl"] svg {
            color: white !important;
            fill: white !important;
            width: 22px !important;
            height: 22px !important;
        }

        /* Footer smaller */
        .app-footer { padding: 1.5rem 0 0.5rem 0; font-size: 0.8rem; }
        .app-footer-disclaimer { font-size: 0.72rem; }
    }

    /* Tablets */
    @media (max-width: 1024px) and (min-width: 769px) {
        .hero { padding: 2rem 2.25rem; }
        .hero-title { font-size: 2.25rem; }
        .dataset-tiles { grid-template-columns: 1fr 1fr; }
    }
</style>
""", unsafe_allow_html=True)

# ==================== HERO HEADER ====================
st.markdown("""
<div class="hero">
    <div class="hero-content">
        <div class="hero-badge">
            <span class="pulse-dot"></span>
            CLINICAL DECISION SUPPORT &nbsp;·&nbsp; v2.0 LIVE
        </div>
        <h1 class="hero-title">LassaShield</h1>
        <p class="hero-tagline">Multi-Country Lassa Fever Detection &amp; Surveillance Platform</p>
        <p class="hero-subtitle">
            A machine-learning decision support tool for early identification of Lassa fever cases
            across West African surveillance datasets. Upload suspected-case data to receive instant
            predictions, model performance benchmarks, and exportable evidence for clinical review.
        </p>
        <div class="hero-stats">
            <div><span class="hero-stat-value">3</span><span class="hero-stat-label">West African Countries</span></div>
            <div><span class="hero-stat-value">4</span><span class="hero-stat-label">ML Models Trained</span></div>
            <div><span class="hero-stat-value">SMOTE</span><span class="hero-stat-label">Class-Balanced Training</span></div>
            <div><span class="hero-stat-value">RT-PCR</span><span class="hero-stat-label">Confirmation Pathway</span></div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# ==================== SIDEBAR (BRAND ONLY UNTIL UPLOAD) ====================
st.sidebar.markdown("""
<div class="sidebar-brand">
    <div class="sidebar-brand-icon">🦠</div>
    <p class="sidebar-brand-title">LassaShield</p>
    <p class="sidebar-brand-subtitle">Detection · Analytics</p>
</div>
""", unsafe_allow_html=True)

# ==================== WORKFLOW MODE SELECTOR ====================
st.markdown('<span class="section-label" style="margin-bottom:0.4rem; display:block;">Workflow Mode</span>', unsafe_allow_html=True)
workflow_mode = st.radio(
    "Workflow",
    [
        "🔬 Single-Dataset Analysis",
        "🔗 Common Features Check (Paper 2)",
        "🌍 Cross-Location Testing (Steps 2 & 3)",
    ],
    horizontal=True,
    label_visibility="collapsed",
    key="workflow_mode",
    help="Single-Dataset = auto-split one dataset (Paper 1 / Step 1). Common Features = find shared columns across 2-3 country datasets. Cross-Location = train on one country, test on another (Paper 2 Steps 2 & 3)."
)
st.markdown("<div style='margin-bottom:1rem;'></div>", unsafe_allow_html=True)

FOOTER_HTML = """
<div class="app-footer">
    <p><span class="app-footer-brand">LassaShield</span> &nbsp;·&nbsp; Multi-Country Clinical Decision Support &nbsp;·&nbsp; v2.0</p>
    <p class="app-footer-disclaimer">Built for academic research and public-health surveillance. Always confirm machine-learning predictions with RT-PCR testing and qualified clinical evaluation.</p>
</div>
"""

# ==================== COMMON FEATURES CHECKER (PAPER 2 BRANCH) ====================
if workflow_mode == "🔗 Common Features Check (Paper 2)":
    st.markdown("""
    <div style="margin-bottom: 1rem;">
        <span class="section-label">Paper 2 · Cross-Country Setup</span>
        <h2 class="section-title">Common Features Checker</h2>
        <p class="section-subtitle">Upload 2 or 3 country datasets to find shared columns. Paper 2's cross-location modeling needs at least <strong>7 common features</strong> to be viable.</p>
    </div>
    """, unsafe_allow_html=True)

    upload_slots = [
        ("🇳🇬 Main Dataset", "main", "Largest dataset — usually the training source (e.g., NCDC Nigeria ~20k)"),
        ("🇸🇱 Country 2", "c2", "Second country (e.g., KGH Sierra Leone ~1k)"),
        ("🇱🇷 Country 3", "c3", "Third country (e.g., NPHIL Liberia ~1k)"),
    ]

    loaded = {}
    upload_cols = st.columns(3)
    for col, (label, key, help_text) in zip(upload_cols, upload_slots):
        with col:
            st.markdown(f"<div style='font-weight:600; color:#0F172A; margin-bottom:0.4rem;'>{label}</div>", unsafe_allow_html=True)
            uf = st.file_uploader(
                label, type=['csv', 'xlsx', 'xls'],
                key=f"cf_{key}", label_visibility="collapsed", help=help_text
            )
            if uf is not None:
                try:
                    if uf.name.endswith('.csv'):
                        df_t = pd.read_csv(uf)
                    else:
                        df_t = pd.read_excel(uf)
                    loaded[label] = (df_t, uf.name)
                    st.markdown(f"""
                    <div style="background:#F0FDF4; padding:0.5rem 0.75rem; border-radius:8px; border-left:3px solid #22C55E; margin-top:0.5rem;">
                        <div style="font-size:0.65rem; font-weight:700; color:#15803D; letter-spacing:0.08em; text-transform:uppercase;">✓ Loaded</div>
                        <div style="font-size:0.85rem; color:#0F172A; font-weight:600;">{len(df_t):,} rows × {df_t.shape[1]} cols</div>
                    </div>
                    """, unsafe_allow_html=True)
                except Exception as e:
                    st.error(f"Could not read file: {e}")
            else:
                st.caption("Awaiting upload…")

    if len(loaded) < 2:
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("👆 Upload **at least 2 datasets** above to compute the common-features intersection.")
        st.markdown(FOOTER_HTML, unsafe_allow_html=True)
        st.stop()

    # === NORMALISE COLUMN NAMES & FIND INTERSECTION ===
    import re as _re

    def _normalise(s):
        s = str(s).strip().lower()
        s = _re.sub(r'[\s\-./]+', '_', s)
        s = _re.sub(r'_+', '_', s)
        s = _re.sub(r'_new$', '', s)              # Nigeria convention
        s = _re.sub(r'_recode$', '', s)
        s = _re.sub(r'_updated.*$', '', s)
        s = _re.sub(r'_a$|_b$', '', s)
        s = _re.sub(r'[0-9]+$', '', s)            # strip trailing digits
        s = _re.sub(r'_+$', '', s)
        return s

    # Clinical synonym map — applied AFTER normalisation
    CLINICAL_SYNONYMS = {
        'muscle_pain': 'myalgia',
        'fatigue_weakness': 'fatigue',
        'weakness': 'fatigue',
        'acute_hearing_loss': 'hearing_loss',
        'conjunctivities': 'conjunctivitis',
        'conjunctivities_red_eyes': 'conjunctivitis',
        'oedema_face_neck': 'edema',
        'oedema': 'edema',
        'lassa_confirmed': 'lassa_positive',
        'rt_pcr_result': 'lassa_positive',
        # Nigeria NCDC: case_classification_recode is already binary 0/1 (confirmed vs not)
        'case_classification': 'lassa_positive',
    }

    def _canonical(s):
        n = _normalise(s)
        return CLINICAL_SYNONYMS.get(n, n)

    # canonical_name -> original_column_name (first occurrence wins)
    norm_maps = {}
    for label, (df_t, _) in loaded.items():
        m = {}
        for c in df_t.columns:
            k = _canonical(c)
            if k not in m:
                m[k] = c
        norm_maps[label] = m

    common_normalised = set.intersection(*[set(m.keys()) for m in norm_maps.values()])
    common_count = len(common_normalised)

    # Show which synonyms are being applied
    with st.expander("ℹ️ Smart matching rules applied (click to view)"):
        st.markdown("""
        **Suffix stripping** (after lowercase + underscore normalisation):
        - `_new` (Nigeria NCDC convention — e.g., `fever_new` → `fever`)
        - `_recode`, `_updated*`, trailing digits, trailing `_a`/`_b`

        **Clinical synonyms** (canonical form on the right):
        """)
        syn_df = pd.DataFrame(
            [(k, v) for k, v in CLINICAL_SYNONYMS.items()],
            columns=["Variant", "Canonical"]
        )
        st.dataframe(syn_df, use_container_width=True, height=320)
        st.caption("⚠️ Synonyms involve clinical judgment — verify with a clinical expert before use. The membership matrix below lets you spot any matches you disagree with.")

    # === STATUS BADGE ===
    THRESHOLD = 7
    if common_count >= THRESHOLD:
        status_color, status_bg = "#22C55E", "#F0FDF4"
        status_text = "✓ APPROACH VIABLE"
        status_msg = f"Found {common_count} shared columns — meets the ≥{THRESHOLD} threshold for Paper 2 cross-location modeling. Proceed with downloading the updated datasets below."
    else:
        status_color, status_bg = "#DC2626", "#FEF2F2"
        status_text = "⚠ INSUFFICIENT FEATURES"
        status_msg = f"Only {common_count} shared columns found. This comparison requires ≥{THRESHOLD}. Review the membership matrix below for near-matches that may just need renaming, or revisit the common-features design with your supervisor."

    st.markdown(f"""
    <div style="background:{status_bg}; border-radius:16px; padding:1.5rem 1.75rem; margin-top:1.5rem; border-left:5px solid {status_color}; box-shadow:0 4px 18px rgba(0,0,0,0.04);">
        <div style="display:flex; align-items:center; gap:1.5rem; flex-wrap:wrap;">
            <div style="font-size:3.5rem; font-weight:800; color:{status_color}; line-height:1;">{common_count}</div>
            <div style="flex:1; min-width:240px;">
                <div style="font-size:0.7rem; font-weight:700; color:{status_color}; letter-spacing:0.12em; text-transform:uppercase;">{status_text}</div>
                <div style="font-size:1.2rem; font-weight:700; color:#0F172A; margin-top:0.2rem;">Common Features Across {len(loaded)} Dataset(s)</div>
                <div style="font-size:0.92rem; color:#475569; margin-top:0.5rem; line-height:1.55;">{status_msg}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # === PER-DATASET CARDS ===
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Per-Dataset Summary</span>', unsafe_allow_html=True)
    summary_cols = st.columns(len(loaded))
    for col, (label, (df_t, fname)) in zip(summary_cols, loaded.items()):
        with col:
            st.markdown(f"""
            <div style="background:white; border:1px solid #E2E8F0; border-radius:12px; padding:1.1rem 1.25rem; box-shadow:0 1px 3px rgba(0,0,0,0.04);">
                <div style="font-size:0.72rem; font-weight:700; color:#14B8A6; letter-spacing:0.1em; text-transform:uppercase;">{label}</div>
                <div style="font-size:0.72rem; color:#94A3B8; margin-top:0.15rem; word-break:break-all;">{fname}</div>
                <div style="display:flex; gap:1.5rem; margin-top:0.85rem;">
                    <div><div style="font-size:1.5rem; font-weight:700; color:#0F172A;">{len(df_t):,}</div><div style="font-size:0.65rem; color:#64748B; text-transform:uppercase; letter-spacing:0.06em; font-weight:600;">Rows</div></div>
                    <div><div style="font-size:1.5rem; font-weight:700; color:#0F172A;">{df_t.shape[1]}</div><div style="font-size:0.65rem; color:#64748B; text-transform:uppercase; letter-spacing:0.06em; font-weight:600;">Cols</div></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

    # === COMMON FEATURES LIST (CHIPS) ===
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Shared Columns</span>', unsafe_allow_html=True)
    st.markdown(f'<h3 style="margin-top:0.25rem;">These {common_count} columns appear in all {len(loaded)} dataset(s)</h3>', unsafe_allow_html=True)
    st.caption("Names taken from the first uploaded dataset. Matching uses lowercase + underscore normalisation.")

    if common_count > 0:
        first_label = list(loaded.keys())[0]
        common_original = sorted([norm_maps[first_label][nc] for nc in common_normalised])
        chips_html = " ".join([
            f'<span style="display:inline-block; background:#EFF6FF; color:#0B5394; padding:0.4rem 0.9rem; border-radius:999px; font-size:0.82rem; font-weight:600; margin:0.2rem 0.3rem 0.2rem 0; border:1px solid #BFDBFE;">{c}</span>'
            for c in common_original
        ])
        st.markdown(f'<div style="background:white; padding:1.25rem; border-radius:12px; border:1px solid #E2E8F0; line-height:2;">{chips_html}</div>', unsafe_allow_html=True)
    else:
        st.warning("No common columns detected. Column names may need manual normalisation (e.g., 'Fever' vs 'has_fever'). Review the membership matrix below.")

    # === COLUMN MEMBERSHIP MATRIX ===
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Column Membership Matrix</span>', unsafe_allow_html=True)
    st.markdown('<h3 style="margin-top:0.25rem;">Which columns appear in which datasets</h3>', unsafe_allow_html=True)
    st.caption("Use this to spot near-matches that need renaming for inclusion (e.g., 'age' vs 'patient_age'). Em-dash (—) means the column is missing from that dataset.")

    all_norm = sorted(set().union(*[set(m.keys()) for m in norm_maps.values()]))
    matrix_rows = []
    for nc in all_norm:
        row = {"Normalised Name": nc}
        present = 0
        for label, m in norm_maps.items():
            if nc in m:
                row[label] = m[nc]
                present += 1
            else:
                row[label] = "—"
        row["In # Datasets"] = present
        matrix_rows.append(row)
    matrix_df = pd.DataFrame(matrix_rows).sort_values(["In # Datasets", "Normalised Name"], ascending=[False, True])
    st.dataframe(matrix_df, use_container_width=True, height=420)

    # === EXPORT UPDATED DATASETS ===
    if common_count >= 1:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<span class="section-label">Export</span>', unsafe_allow_html=True)
        st.markdown(f'<h3 style="margin-top:0.25rem;">Download "Updated" Datasets (Common Columns Only)</h3>', unsafe_allow_html=True)
        st.caption("Each file contains ONLY the shared columns, preserving every row. Use these as inputs for Paper 2's modelling steps. Originals are never modified.")

        st.caption("📌 Columns are renamed to their **canonical name** in the downloads (e.g., `fever_new` → `fever`) so Cross-Location Testing can align train and test files automatically.")
        dl_cols = st.columns(len(loaded))
        for col, (label, (df_t, fname)) in zip(dl_cols, loaded.items()):
            with col:
                # Build rename map: original_col -> canonical_name (only for shared columns)
                rename_map = {norm_maps[label][nc]: nc for nc in common_normalised if nc in norm_maps[label]}
                cols_to_keep = list(rename_map.keys())
                updated_df = df_t[cols_to_keep].rename(columns=rename_map).copy()
                buf = io.BytesIO()
                updated_df.to_excel(buf, index=False)
                buf.seek(0)
                base_name = fname.rsplit('.', 1)[0]
                out_name = f"updated_{base_name}.xlsx"
                st.download_button(
                    label=f"📥 Download {label}",
                    data=buf.getvalue(),
                    file_name=out_name,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key=f"dl_{label}",
                    use_container_width=True
                )
                st.caption(f"{updated_df.shape[0]:,} rows × {updated_df.shape[1]} cols → `{out_name}`")

    st.markdown(FOOTER_HTML, unsafe_allow_html=True)
    st.stop()

# ==================== CROSS-LOCATION TESTING (PAPER 2 STEPS 2 & 3) ====================
if workflow_mode == "🌍 Cross-Location Testing (Steps 2 & 3)":
    st.markdown("""
    <div style="margin-bottom: 1rem;">
        <span class="section-label">Paper 2 · Steps 2 &amp; 3</span>
        <h2 class="section-title">Cross-Location Testing</h2>
        <p class="section-subtitle">Train on one country (100% of its data), test on another country — <strong>no auto-split</strong>. This validates whether the model generalises across surveillance contexts. Tip: use the <code>updated_*</code> files produced by the Common Features Check to ensure columns align.</p>
    </div>
    """, unsafe_allow_html=True)

    step_label = st.text_input(
        "Step label (used in chart titles and exports)",
        value="Step 2",
        max_chars=30,
        help="Label this run — e.g., 'Step 2' (train Nigeria → test Sierra Leone) or 'Step 3' (train Nigeria → test Liberia)."
    )

    cl_cols = st.columns(2)
    with cl_cols[0]:
        st.markdown("<div style='font-weight:600; color:#0F172A; margin-bottom:0.4rem;'>📚 Training Dataset</div>", unsafe_allow_html=True)
        st.caption("100% used for training (typically the largest dataset)")
        train_file = st.file_uploader(
            "Train", type=['csv', 'xlsx', 'xls'],
            key="cl_train", label_visibility="collapsed"
        )
    with cl_cols[1]:
        st.markdown("<div style='font-weight:600; color:#0F172A; margin-bottom:0.4rem;'>🧪 Testing Dataset</div>", unsafe_allow_html=True)
        st.caption("100% used for testing (a different country)")
        test_file = st.file_uploader(
            "Test", type=['csv', 'xlsx', 'xls'],
            key="cl_test", label_visibility="collapsed"
        )

    if train_file is None or test_file is None:
        st.markdown("<br>", unsafe_allow_html=True)
        st.info("👆 Upload **both** a training dataset and a testing dataset to proceed.")
        st.markdown(FOOTER_HTML, unsafe_allow_html=True)
        st.stop()

    # Load both
    try:
        train_raw = pd.read_csv(train_file) if train_file.name.endswith('.csv') else pd.read_excel(train_file)
        test_raw = pd.read_csv(test_file) if test_file.name.endswith('.csv') else pd.read_excel(test_file)
    except Exception as e:
        st.error(f"Could not load files: {e}")
        st.markdown(FOOTER_HTML, unsafe_allow_html=True)
        st.stop()

    # Find common columns (literal match — assumes user uploaded canonical updated_* files)
    common_cols_list = sorted(set(train_raw.columns) & set(test_raw.columns))

    if len(common_cols_list) < 3:
        st.error(f"❌ Only **{len(common_cols_list)} columns** are shared between the two files. "
                 f"Run the **Common Features Check** mode first to generate aligned `updated_*` files.")
        st.markdown(FOOTER_HTML, unsafe_allow_html=True)
        st.stop()

    # Restrict to common columns
    train_df_cl = train_raw[common_cols_list].copy()
    test_df_cl = test_raw[common_cols_list].copy()

    # Detect target — prefer canonical names, then fall back to dropdown
    target_candidates_ordered = [
        'lassa_positive', 'lassa_confirmed', 'rt_pcr_result',
        'case_confirmed', 'outcome_case', 'outcome', 'case_status'
    ]
    detected_target = None
    for cand in target_candidates_ordered:
        if cand in common_cols_list:
            detected_target = cand
            break

    target_options = common_cols_list
    default_idx = target_options.index(detected_target) if detected_target else 0
    target_col_cl = st.selectbox(
        "Target column (the label to predict)",
        target_options,
        index=default_idx,
        help="Auto-detected — change only if the model should predict a different column."
    )

    feature_cols_cl = [c for c in common_cols_list if c != target_col_cl]

    if len(feature_cols_cl) < 2:
        st.error("❌ Fewer than 2 feature columns available after target selection.")
        st.markdown(FOOTER_HTML, unsafe_allow_html=True)
        st.stop()

    # Preprocess: encode, impute, binarise target
    def _preprocess_cl(df, target):
        df = df.copy()
        # Drop datetime cols
        dt_cols = df.select_dtypes(include=['datetime64']).columns
        df = df.drop(columns=dt_cols, errors='ignore')
        # Drop rows missing target
        df = df.dropna(subset=[target])
        # Label encode object cols (excluding target)
        for c in df.columns:
            if c != target and df[c].dtype == 'object':
                try:
                    df[c] = LabelEncoder().fit_transform(df[c].astype(str))
                except Exception:
                    df[c] = 0
        # Median impute numerics
        for c in df.select_dtypes(include=[np.number]).columns:
            if df[c].isnull().sum() > 0:
                df[c] = df[c].fillna(df[c].median())
        # Binarise target
        uniq = sorted(df[target].dropna().unique())
        if len(uniq) == 2:
            df[target] = df[target].map({uniq[0]: 0, uniq[1]: 1}).astype(int)
        elif len(uniq) > 2:
            df[target] = (df[target] != uniq[0]).astype(int)
        return df

    train_proc = _preprocess_cl(train_df_cl, target_col_cl)
    test_proc = _preprocess_cl(test_df_cl, target_col_cl)

    # Final feature list — only numeric, present in both
    train_numeric = set(train_proc.select_dtypes(include=[np.number]).columns)
    test_numeric = set(test_proc.select_dtypes(include=[np.number]).columns)
    final_features = sorted((train_numeric & test_numeric) - {target_col_cl})

    if len(final_features) < 2:
        st.error("❌ Fewer than 2 numeric features available after preprocessing.")
        st.markdown(FOOTER_HTML, unsafe_allow_html=True)
        st.stop()

    X_tr_raw = train_proc[final_features]
    y_tr_raw = train_proc[target_col_cl].astype(int)
    X_te = test_proc[final_features]
    y_te = test_proc[target_col_cl].astype(int)

    # Setup summary panel
    train_pos_pct = (y_tr_raw == 1).mean() * 100
    test_pos_pct = (y_te == 1).mean() * 100
    st.markdown(f"""
    <div style="background: linear-gradient(135deg, #0B5394 0%, #14B8A6 100%); border-radius:14px; padding:1.5rem 1.75rem; color:white; margin-top:1.25rem; box-shadow:0 8px 24px rgba(11,83,148,0.2);">
        <div style="font-size:0.72rem; font-weight:700; letter-spacing:0.1em; text-transform:uppercase; opacity:0.9;">{step_label} · Configured</div>
        <div style="display:grid; grid-template-columns: 1fr 1fr 1fr 1fr; gap:1.5rem; margin-top:0.85rem;">
            <div>
                <div style="font-size:0.7rem; letter-spacing:0.06em; opacity:0.85; text-transform:uppercase;">Train</div>
                <div style="font-size:1.35rem; font-weight:700;">{len(y_tr_raw):,}</div>
                <div style="font-size:0.78rem; opacity:0.9;">{train_file.name} · {train_pos_pct:.1f}% positive</div>
            </div>
            <div>
                <div style="font-size:0.7rem; letter-spacing:0.06em; opacity:0.85; text-transform:uppercase;">Test</div>
                <div style="font-size:1.35rem; font-weight:700;">{len(y_te):,}</div>
                <div style="font-size:0.78rem; opacity:0.9;">{test_file.name} · {test_pos_pct:.1f}% positive</div>
            </div>
            <div>
                <div style="font-size:0.7rem; letter-spacing:0.06em; opacity:0.85; text-transform:uppercase;">Features</div>
                <div style="font-size:1.35rem; font-weight:700;">{len(final_features)}</div>
                <div style="font-size:0.78rem; opacity:0.9;">numeric, aligned</div>
            </div>
            <div>
                <div style="font-size:0.7rem; letter-spacing:0.06em; opacity:0.85; text-transform:uppercase;">Target</div>
                <div style="font-size:1.35rem; font-weight:700;">{target_col_cl}</div>
                <div style="font-size:0.78rem; opacity:0.9;">binary classification</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # === SINGLE-CLASS GUARD (METHODOLOGICAL RED FLAG) ===
    train_classes = set(y_tr_raw.dropna().unique())
    test_classes = set(y_te.dropna().unique())
    single_class_issues = []
    if len(train_classes) < 2:
        single_class_issues.append(f"**Training dataset** ({train_file.name}) contains only one class: `{train_classes}`. A binary classifier cannot learn from a single-class training set.")
    if len(test_classes) < 2:
        single_class_issues.append(f"**Testing dataset** ({test_file.name}) contains only one class: `{test_classes}`. Precision, accuracy, and AUC-ROC become meaningless — only recall is interpretable.")

    if single_class_issues:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f"""
        <div style="background:#FEF2F2; border-left:5px solid #DC2626; border-radius:14px; padding:1.25rem 1.5rem; box-shadow:0 4px 14px rgba(220,38,38,0.08);">
            <div style="font-size:0.72rem; font-weight:700; color:#DC2626; letter-spacing:0.12em; text-transform:uppercase;">⚠ Methodological Warning · Single-Class Data</div>
            <div style="font-size:1.05rem; font-weight:700; color:#0F172A; margin-top:0.35rem;">This {step_label} configuration violates binary-classification assumptions.</div>
            <ul style="margin:0.6rem 0 0.4rem 1.25rem; color:#475569; font-size:0.92rem; line-height:1.6;">
                {''.join(f'<li>{m}</li>' for m in single_class_issues)}
            </ul>
            <div style="font-size:0.85rem; color:#7F1D1D; margin-top:0.5rem; font-weight:600;">
                Recommendation: confirm with the data provider whether this dataset really represents only confirmed cases, or whether the negatives were filtered out upstream. Do NOT publish performance metrics from this run without explicitly disclosing the single-class limitation.
            </div>
        </div>
        """, unsafe_allow_html=True)

    # SMOTE on training only (skip if single class)
    if len(train_classes) >= 2:
        try:
            smote_cl = SMOTE(random_state=42, k_neighbors=min(5, max(1, len(y_tr_raw) - 1)))
            X_tr_bal, y_tr_bal = smote_cl.fit_resample(X_tr_raw, y_tr_raw)
        except Exception:
            X_tr_bal, y_tr_bal = X_tr_raw, y_tr_raw
    else:
        X_tr_bal, y_tr_bal = X_tr_raw, y_tr_raw

    # Scale: fit on training, transform test
    scaler_cl = StandardScaler()
    X_tr_scaled = scaler_cl.fit_transform(X_tr_bal)
    X_te_scaled = scaler_cl.transform(X_te)

    # Train 4 models
    cl_models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'Logistic Regression': LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
        'Support Vector Machine': SVC(kernel='rbf', C=1.0, probability=True, random_state=42),
    }

    cl_results = {}
    with st.spinner(f"Training 4 models on **{train_file.name}** and evaluating on **{test_file.name}**…"):
        for name, m in cl_models.items():
            try:
                m.fit(X_tr_scaled, y_tr_bal)
                y_pred = m.predict(X_te_scaled)
                if hasattr(m, 'predict_proba'):
                    y_proba = m.predict_proba(X_te_scaled)[:, 1]
                else:
                    raw = m.decision_function(X_te_scaled)
                    y_proba = (raw - raw.min()) / (raw.max() - raw.min() + 1e-10)
                cl_results[name] = {
                    'model': m,
                    'accuracy': accuracy_score(y_te, y_pred),
                    'precision': precision_score(y_te, y_pred, zero_division=0),
                    'recall': recall_score(y_te, y_pred, zero_division=0),
                    'f1': f1_score(y_te, y_pred, zero_division=0),
                    'auc_roc': roc_auc_score(y_te, y_proba) if len(np.unique(y_te)) > 1 else float('nan'),
                    'y_pred': y_pred,
                    'y_proba': y_proba,
                }
            except Exception as e:
                st.warning(f"Skipped {name}: {e}")

    if not cl_results:
        st.error("❌ Could not train any model successfully.")
        st.markdown(FOOTER_HTML, unsafe_allow_html=True)
        st.stop()

    # === RESULTS: PER-MODEL METRIC TABLE ===
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f'<span class="section-label">{step_label} · Cross-Location Performance</span>', unsafe_allow_html=True)
    st.markdown('<h3 style="margin-top:0.25rem;">Model performance on the held-out test country</h3>', unsafe_allow_html=True)
    st.caption("All metrics computed on the testing dataset. The model never saw any test-country rows during training.")

    summary_df = pd.DataFrame({
        'Model': list(cl_results.keys()),
        'Accuracy': [f"{cl_results[m]['accuracy']:.2%}" for m in cl_results],
        'Precision': [f"{cl_results[m]['precision']:.2%}" for m in cl_results],
        'Recall': [f"{cl_results[m]['recall']:.2%}" for m in cl_results],
        'F1-Score': [f"{cl_results[m]['f1']:.2%}" for m in cl_results],
        'AUC-ROC': [f"{cl_results[m]['auc_roc']:.2%}" if not np.isnan(cl_results[m]['auc_roc']) else "—" for m in cl_results],
    })
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    # === BEST-MODEL RECOMMENDATION ===
    best_recall_model = max(cl_results, key=lambda k: cl_results[k]['recall'])
    best_f1_model = max(cl_results, key=lambda k: cl_results[k]['f1'])
    rec_cols = st.columns(2)
    with rec_cols[0]:
        st.markdown(f"""
        <div style="background:#F0FDF4; border-left:4px solid #22C55E; padding:1rem 1.25rem; border-radius:10px;">
            <div style="font-size:0.7rem; font-weight:700; color:#15803D; letter-spacing:0.08em; text-transform:uppercase;">🏥 Best for Lassa Detection (Recall)</div>
            <div style="font-size:1.15rem; font-weight:700; color:#0F172A; margin-top:0.3rem;">{best_recall_model}</div>
            <div style="font-size:0.85rem; color:#475569;">Recall: {cl_results[best_recall_model]['recall']:.2%} on {test_file.name}</div>
        </div>
        """, unsafe_allow_html=True)
    with rec_cols[1]:
        st.markdown(f"""
        <div style="background:#EFF6FF; border-left:4px solid #0B5394; padding:1rem 1.25rem; border-radius:10px;">
            <div style="font-size:0.7rem; font-weight:700; color:#0B5394; letter-spacing:0.08em; text-transform:uppercase;">⚖️ Best Balanced (F1)</div>
            <div style="font-size:1.15rem; font-weight:700; color:#0F172A; margin-top:0.3rem;">{best_f1_model}</div>
            <div style="font-size:0.85rem; color:#475569;">F1: {cl_results[best_f1_model]['f1']:.2%} on {test_file.name}</div>
        </div>
        """, unsafe_allow_html=True)

    # === MODEL DRILLDOWN ===
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Drill Down</span>', unsafe_allow_html=True)
    sel_model = st.selectbox("Inspect a model:", list(cl_results.keys()), index=list(cl_results.keys()).index(best_recall_model))
    sel = cl_results[sel_model]

    mc1, mc2, mc3, mc4, mc5 = st.columns(5)
    mc1.metric("Accuracy", f"{sel['accuracy']:.2%}")
    mc2.metric("Precision", f"{sel['precision']:.2%}")
    mc3.metric("Recall", f"{sel['recall']:.2%}")
    mc4.metric("F1-Score", f"{sel['f1']:.2%}")
    mc5.metric("AUC-ROC", f"{sel['auc_roc']:.2%}" if not np.isnan(sel['auc_roc']) else "—")

    # Confusion matrix
    cm_cl = confusion_matrix(y_te, sel['y_pred'])
    fig_cm = px.imshow(
        cm_cl,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=['Negative', 'Positive'], y=['Negative', 'Positive'],
        color_continuous_scale='Blues', text_auto=True,
        title=f"{step_label} · Confusion Matrix · {sel_model} (tested on {test_file.name})"
    )
    st.plotly_chart(fig_cm, use_container_width=True)

    # ROC curve
    if not np.isnan(sel['auc_roc']):
        fpr, tpr, _ = roc_curve(y_te, sel['y_proba'])
        fig_roc = px.area(
            x=fpr, y=tpr,
            title=f"{step_label} · ROC Curve · {sel_model}",
            labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'},
            color_discrete_sequence=[BRAND_PRIMARY]
        )
        fig_roc.add_scatter(x=[0, 1], y=[0, 1], mode='lines', name='Random Classifier', line=dict(dash='dash', color='red'))
        st.plotly_chart(fig_roc, use_container_width=True)

    # Cross-model comparison
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Cross-Model Comparison</span>', unsafe_allow_html=True)
    comp_df = pd.DataFrame({
        'Model': list(cl_results.keys()),
        'Accuracy': [cl_results[m]['accuracy'] for m in cl_results],
        'Precision': [cl_results[m]['precision'] for m in cl_results],
        'Recall': [cl_results[m]['recall'] for m in cl_results],
        'F1-Score': [cl_results[m]['f1'] for m in cl_results],
    })
    fig_comp = px.bar(
        comp_df, x='Model', y=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
        barmode='group',
        title=f"{step_label} · All-Models Comparison · Tested on {test_file.name}",
        color_discrete_sequence=CHART_PALETTE
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # === DOWNLOAD ===
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<span class="section-label">Export</span>', unsafe_allow_html=True)
    st.markdown(f'<h3 style="margin-top:0.25rem;">Download {step_label} results</h3>', unsafe_allow_html=True)
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    wb = Workbook()
    ws = wb.active
    ws.title = step_label.replace(' ', '_')[:30]
    ws['A1'] = f"{step_label} · Cross-Location Results"
    ws['A1'].font = Font(bold=True, size=14)
    ws['A3'] = f"Training dataset: {train_file.name} ({len(y_tr_raw):,} rows, {train_pos_pct:.1f}% positive)"
    ws['A4'] = f"Testing dataset: {test_file.name} ({len(y_te):,} rows, {test_pos_pct:.1f}% positive)"
    ws['A5'] = f"Target column: {target_col_cl}"
    ws['A6'] = f"Features used: {len(final_features)} ({', '.join(final_features)})"
    headers_cl = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
    for ci, h in enumerate(headers_cl, 1):
        cell = ws.cell(row=8, column=ci)
        cell.value = h
        cell.font = Font(bold=True)
        cell.fill = PatternFill(start_color="CCE5FF", end_color="CCE5FF", fill_type="solid")
    for ri, (mname, mres) in enumerate(cl_results.items(), 9):
        ws.cell(row=ri, column=1, value=mname)
        ws.cell(row=ri, column=2, value=float(mres['accuracy']))
        ws.cell(row=ri, column=3, value=float(mres['precision']))
        ws.cell(row=ri, column=4, value=float(mres['recall']))
        ws.cell(row=ri, column=5, value=float(mres['f1']))
        ws.cell(row=ri, column=6, value=float(mres['auc_roc']) if not np.isnan(mres['auc_roc']) else None)
    out_buf = io.BytesIO()
    wb.save(out_buf)
    out_buf.seek(0)
    safe_step = step_label.lower().replace(' ', '_')
    st.download_button(
        f"📥 Download {step_label} Excel report",
        data=out_buf.getvalue(),
        file_name=f"lassa_{safe_step}_cross_location_results.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=False
    )

    # ==================== SHAP EXPLAINABILITY (CROSS-LOCATION) ====================
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f'<span class="section-label">{step_label} · Explainability</span>', unsafe_allow_html=True)
    st.markdown(f'<h3 style="margin-top:0.25rem;">SHAP Analysis — Why the Model Makes Its Predictions</h3>', unsafe_allow_html=True)
    st.caption("Run SHAP to surface the features driving cross-location predictions. Each plot can be downloaded as PNG for inclusion in Paper 2.")

    shap_ready = st.checkbox(
        f"Run SHAP for {step_label}",
        value=False,
        help="SHAP can take 30s–2min depending on model. Tick this box only when ready.",
        key=f"shap_run_{safe_step}"
    )

    if shap_ready:
        shap_model_choice = st.selectbox(
            "Model to explain:",
            list(cl_results.keys()),
            index=list(cl_results.keys()).index(best_recall_model),
            key=f"shap_model_{safe_step}",
            help="Tree models (Random Forest, Gradient Boosting) are fastest. SVM is slowest."
        )
        render_shap_section(
            model_name=shap_model_choice,
            model=cl_results[shap_model_choice]['model'],
            X_train_scaled=X_tr_scaled,
            X_test_scaled=X_te_scaled,
            feature_names=final_features,
            step_label=step_label
        )

    # Cross-step comparison panel (if multiple steps recorded)
    render_cross_step_comparison()

    st.markdown(FOOTER_HTML, unsafe_allow_html=True)
    st.stop()

# ==================== MAIN-AREA UPLOADER (MOBILE FRIENDLY) ====================
# Render upload CTA only when no file is loaded yet
if not st.session_state.get('main_upload'):
    st.markdown("""
    <div class="upload-cta">
        <div class="upload-cta-icon">📤</div>
        <div>
            <span class="section-label">Get Started</span>
            <p class="upload-cta-title">Upload your surveillance dataset</p>
            <p class="upload-cta-text">Drop a CSV or Excel file below to begin instant ML analysis. Works on desktop, tablet, and mobile.</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

uploaded_file = st.file_uploader(
    "Upload dataset",
    type=['csv', 'xlsx', 'xls'],
    key="main_upload",
    label_visibility="collapsed",
    help="Supports NCDC (Nigeria), KGH (Sierra Leone), and NPHIL (Liberia) surveillance formats"
)

if uploaded_file is None:
    st.markdown("""
    <div style="margin-top: 0.5rem;">
        <span class="section-label">Getting Started</span>
        <h2 class="section-title">Three steps to your first prediction</h2>
        <p class="section-subtitle">Once you upload a dataset above, the platform handles cleaning, balancing, training, and evaluation automatically.</p>
    </div>
    """, unsafe_allow_html=True)

    cards = [
        ("STEP 01", "📁", "Upload Surveillance Data",
         "Drop a CSV or Excel file in the upload box above. Compatible with NCDC (Nigeria), KGH (Sierra Leone), and NPHIL (Liberia) case formats."),
        ("STEP 02", "🤖", "Auto-Train 4 Models",
         "Random Forest, Logistic Regression, Gradient Boosting, and SVM train automatically with SMOTE balancing and feature scaling."),
        ("STEP 03", "📊", "Predict, Compare, Export",
         "Run individual case predictions, benchmark model performance side-by-side, and export an Excel report ready for clinical review."),
    ]
    cols = st.columns(3)
    for col, (step, icon, title, text) in zip(cols, cards):
        with col:
            st.markdown(f"""
            <div class="feature-card">
                <span class="feature-card-step">{step}</span>
                <div class="feature-card-icon">{icon}</div>
                <div class="feature-card-title">{title}</div>
                <div class="feature-card-text">{text}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    info_cols = st.columns([2, 1])
    with info_cols[0]:
        st.markdown("""
        <div style="background: white; border: 1px solid #E2E8F0; border-radius: 14px; padding: 1.5rem; box-shadow: 0 1px 3px rgba(0,0,0,0.04);">
            <span class="section-label">Try It</span>
            <h3 style="margin-top: 0.25rem; margin-bottom: 0.75rem; font-size: 1.15rem;">Synthetic sample data ships with this repository</h3>
            <p style="font-size: 0.85rem; color: #475569; margin: 0;">Upload sample_data/synthetic_lassa.csv. It contains 1,000 computer-generated rows and no real patient records.</p>
        </div>
        """, unsafe_allow_html=True)
    with info_cols[1]:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #0B5394 0%, #14B8A6 100%); border-radius: 14px; padding: 1.5rem; color: white; height: 100%; box-shadow: 0 8px 24px rgba(11,83,148,0.18);">
            <div style="font-size: 0.7rem; font-weight: 700; letter-spacing: 0.1em; text-transform: uppercase; opacity: 0.85;">Clinical Note</div>
            <h3 style="color: white; margin-top: 0.4rem; margin-bottom: 0.6rem; font-size: 1.1rem;">For research &amp; surveillance use</h3>
            <p style="font-size: 0.85rem; opacity: 0.94; line-height: 1.55; margin: 0;">
                All predictions must be confirmed with RT-PCR testing and qualified clinical evaluation. This tool augments — it does not replace — professional medical judgment.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    render_governance_pillars()

    st.markdown("""
    <div class="app-footer">
        <p><span class="app-footer-brand">LassaShield</span> · Multi-Country Clinical Decision Support · v2.0</p>
        <p class="app-footer-disclaimer">Built for academic research and public-health surveillance. Always confirm machine-learning predictions with RT-PCR and qualified clinical evaluation.</p>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ==================== LOAD DATA ====================
try:
    if uploaded_file.name.endswith('.csv'):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)
    
    st.sidebar.markdown(f"""
<div style="background: #F0FDF4; border-left: 3px solid #22C55E; padding: 0.6rem 0.85rem; border-radius: 8px; margin-top: 0.5rem;">
    <div style="font-size: 0.65rem; font-weight: 700; color: #15803D; letter-spacing: 0.08em; text-transform: uppercase;">✓ Loaded</div>
    <div style="font-size: 0.95rem; font-weight: 700; color: #0F172A; margin-top: 0.2rem;">{len(df):,} cases</div>
</div>
""", unsafe_allow_html=True)
except Exception as e:
    st.error(f"Error loading file: {e}")
    st.stop()

# ==================== PIPELINE STATE CAPTURE ====================
pipeline_state = {
    'raw': {
        'filename': uploaded_file.name,
        'rows': len(df),
        'cols': df.shape[1],
        'dtypes': df.dtypes.astype(str).value_counts().to_dict(),
        'total_missing': int(df.isnull().sum().sum()),
        'pct_missing': float(df.isnull().sum().sum() / max(1, df.size) * 100),
        'datetime_cols_detected': list(df.select_dtypes(include=['datetime64']).columns),
        'id_cols_detected': [c for c in df.columns if c.lower() in ['id', 'patient_id', 'case_id', 'row_id', 'index']],
        'preview': df.head(8).copy(),
        'missing_top10': df.isnull().sum().nlargest(10).to_dict(),
    }
}

# ==================== CLEAN DATA ====================
@st.cache_data
def clean_data(data):
    """Remove datetime and ID columns"""
    df_clean = data.copy()

    # Drop datetime columns
    datetime_cols = df_clean.select_dtypes(include=['datetime64']).columns
    df_clean = df_clean.drop(datetime_cols, axis=1)

    # Drop ID columns
    id_cols = [col for col in df_clean.columns if col.lower() in ['id', 'patient_id', 'case_id', 'row_id', 'index']]
    df_clean = df_clean.drop(id_cols, axis=1)

    return df_clean

_pre_clean_cols = set(df.columns)
df = clean_data(df)
pipeline_state['clean'] = {
    'rows': len(df),
    'cols': df.shape[1],
    'cols_dropped': sorted(_pre_clean_cols - set(df.columns)),
}

# ==================== FIND BEST TARGET COLUMN ====================
@st.cache_data
def find_best_target(data):
    """Find the best binary target column"""
    target_candidates = [
        'lassa_positive', 'rt_pcr_result', 'lassa_confirmed', 
        'case_confirmed', 'outcome_case', 'outcome', 'result',
        'status', 'positive', 'confirmed', 'lassa', 'case_status'
    ]
    
    best_target = None
    best_diversity = 0
    
    for col in target_candidates:
        if col in data.columns:
            unique_count = data[col].nunique()
            if unique_count >= 2:
                return col, unique_count
    
    for col in data.columns:
        if col.lower() not in ['id', 'date', 'patient_id', 'case_id']:
            unique_count = data[col].nunique()
            if 2 <= unique_count <= 20:
                if unique_count > best_diversity:
                    best_target = col
                    best_diversity = unique_count
    
    return best_target, best_diversity

target_col, class_count = find_best_target(df)

if target_col is None:
    st.error(f"❌ No suitable target column found!")
    st.stop()

pipeline_state['target'] = {
    'col': target_col,
    'raw_values': {str(k): int(v) for k, v in df[target_col].value_counts(dropna=False).head(10).to_dict().items()},
    'unique_count': int(class_count),
    'missing_in_target': int(df[target_col].isnull().sum()),
}

st.sidebar.markdown(f"""
<div style="background: #F0FDFA; border-left: 3px solid #14B8A6; padding: 0.6rem 0.85rem; border-radius: 8px; margin-top: 0.5rem;">
    <div style="font-size: 0.65rem; font-weight: 700; color: #0F766E; letter-spacing: 0.08em; text-transform: uppercase;">Target Variable</div>
    <div style="font-size: 0.9rem; font-weight: 600; color: #0F172A; margin-top: 0.2rem;">{target_col}</div>
</div>
""", unsafe_allow_html=True)

# ==================== PREPARE DATA ====================
@st.cache_data
def prepare_data(data, target):
    """Prepare data safely"""
    df_clean = data.copy()
    
    df_clean = df_clean.dropna(subset=[target])
    
    for col in df_clean.columns:
        if col != target and df_clean[col].dtype == 'object':
            try:
                le = LabelEncoder()
                df_clean[col] = le.fit_transform(df_clean[col].astype(str))
            except:
                pass
    
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df_clean[col].isnull().sum() > 0:
            df_clean[col] = df_clean[col].fillna(df_clean[col].median())
    
    target_unique = df_clean[target].nunique()
    
    if target_unique > 2:
        unique_vals = sorted(df_clean[target].unique())
        first_val = unique_vals[0]
        df_clean[target] = (df_clean[target] != first_val).astype(int)
    else:
        unique_vals = sorted(df_clean[target].unique())
        if len(unique_vals) == 2:
            val_mapping = {unique_vals[0]: 0, unique_vals[1]: 1}
            df_clean[target] = df_clean[target].map(val_mapping)
    
    return df_clean

_df_pre_prepare = df.copy()
df_processed = prepare_data(df, target_col)

# Diff: what got encoded, imputed, dropped
_encoded_cols = []
_imputed_cols = []
_nan_filled_total = 0
for _c in _df_pre_prepare.columns:
    if _c == target_col or _c not in df_processed.columns:
        continue
    _pre_dt = str(_df_pre_prepare[_c].dtype)
    _post_dt = str(df_processed[_c].dtype)
    if _pre_dt == 'object' and _post_dt != 'object':
        _encoded_cols.append(_c)
    _pre_nan = int(_df_pre_prepare[_c].isnull().sum())
    if _pre_nan > 0:
        _imputed_cols.append((_c, _pre_nan))
        _nan_filled_total += _pre_nan

pipeline_state['prepare'] = {
    'rows_pre': len(_df_pre_prepare),
    'rows_post': len(df_processed),
    'rows_dropped_for_nan_target': len(_df_pre_prepare) - len(df_processed),
    'encoded_cols': _encoded_cols,
    'imputed_cols': sorted(_imputed_cols, key=lambda x: -x[1])[:15],  # top 15
    'nan_filled_total': _nan_filled_total,
    'target_distribution': {int(k): int(v) for k, v in df_processed[target_col].value_counts().to_dict().items()},
}

# ==================== DATASET INFO ====================
st.sidebar.markdown('<p class="sidebar-section">Dataset Snapshot</p>', unsafe_allow_html=True)
col1, col2 = st.sidebar.columns(2)
col1.metric("Cases", f"{len(df_processed):,}")
col2.metric("Features", df_processed.shape[1] - 1)

# ==================== TRAIN/TEST SPLIT CONTROL ====================
st.sidebar.markdown('<p class="sidebar-section">Train / Test Split</p>', unsafe_allow_html=True)
n_train_est = int(round(len(df_processed) * 0.75))
n_test_est = len(df_processed) - n_train_est
st.sidebar.markdown(f"""
<div style="background:#EFF6FF; border:1px solid #BFDBFE; border-radius:10px; padding:0.7rem 0.85rem; margin-bottom:0.6rem;">
    <div style="font-size:0.7rem; font-weight:700; color:#0B5394; letter-spacing:0.08em; text-transform:uppercase;">75% / 25% · Shuffled · Stratified</div>
    <div style="display:flex; gap:0.75rem; margin-top:0.45rem;">
        <div><div style="font-size:1.05rem; font-weight:700; color:#0F172A;">~{n_train_est:,}</div><div style="font-size:0.65rem; color:#64748B; letter-spacing:0.05em; text-transform:uppercase; font-weight:600;">Train</div></div>
        <div><div style="font-size:1.05rem; font-weight:700; color:#0F172A;">~{n_test_est:,}</div><div style="font-size:0.65rem; color:#64748B; letter-spacing:0.05em; text-transform:uppercase; font-weight:600;">Test</div></div>
    </div>
</div>
""", unsafe_allow_html=True)

st.sidebar.number_input(
    "Shuffle seed (re-run simulation)",
    min_value=0, max_value=99999,
    value=42, step=1,
    key="split_seed",
    help="Change to re-shuffle the 75/25 split with a different random seed. Models retrain automatically. Useful for stability checks across multiple 'simulations'."
)

st.sidebar.markdown('<p class="sidebar-section">Pipeline</p>', unsafe_allow_html=True)
st.sidebar.markdown("""
<div style="font-size: 0.82rem; color: #475569; line-height: 1.7;">
    <div>✓ Data cleaning &amp; encoding</div>
    <div>✓ Top-variance feature selection</div>
    <div>✓ SMOTE class balancing</div>
    <div>✓ Standard scaling</div>
    <div>✓ 4-model parallel training</div>
</div>
""", unsafe_allow_html=True)

st.sidebar.markdown('<p class="sidebar-section">Data Governance</p>', unsafe_allow_html=True)
st.sidebar.markdown("""
<div style="background:#F0FDF4; border:1px solid #BBF7D0; border-radius:10px; padding:0.65rem 0.85rem; font-size:0.78rem; color:#15803D; font-weight:600;">
    <div style="display:flex; align-items:center; gap:0.4rem;">
        <span style="font-size:0.9rem;">🔒</span>
        <span>Your data is protected</span>
    </div>
    <div style="font-size:0.72rem; color:#15803D; font-weight:500; margin-top:0.2rem; line-height:1.4;">
        Files processed in-memory · No external APIs · Session-scoped
    </div>
</div>
""", unsafe_allow_html=True)
with st.sidebar.expander("View 5 governance pillars"):
    for p in GOVERNANCE_PILLARS:
        st.markdown(f"""
        <div style="padding:0.5rem 0; border-bottom:1px solid #E2E8F0;">
            <div style="font-size:0.85rem; font-weight:700; color:#0F172A;">{p['icon']} {p['title']}</div>
            <div style="font-size:0.72rem; color:#64748B; margin-top:0.15rem; line-height:1.45;">{p['desc']}</div>
        </div>
        """, unsafe_allow_html=True)

# ==================== PREPARE FEATURES ====================
X = df_processed.drop(target_col, axis=1)
y = df_processed[target_col]

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()

if len(numeric_cols) == 0:
    st.error("❌ No numeric features found!")
    st.stop()

if len(numeric_cols) < 20:
    selected_features = numeric_cols
else:
    variances = X[numeric_cols].var()
    selected_features = variances.nlargest(20).index.tolist()

X_selected = X[selected_features]

pipeline_state['features'] = {
    'method': 'top-20 by variance' if len(numeric_cols) >= 20 else 'all available numeric',
    'total_candidates': len(numeric_cols),
    'selected_count': len(selected_features),
    'selected': list(selected_features),
    'variances': {c: float(X[c].var()) for c in selected_features},
}

# ==================== TRAIN/TEST SPLIT (75/25 WITH SHUFFLING) ====================
# Step 1 spec: 75% training / 25% testing, with shuffling.
# Random seed configurable via the sidebar so users can run multiple "simulations".
split_seed = st.session_state.get("split_seed", 42)
TEST_SIZE = 0.25
try:
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y,
        test_size=TEST_SIZE,
        random_state=split_seed,
        shuffle=True,
        stratify=y,
    )
except Exception:
    X_train, X_test, y_train, y_test = train_test_split(
        X_selected, y,
        test_size=TEST_SIZE,
        random_state=split_seed,
        shuffle=True,
    )

pipeline_state['split'] = {
    'test_size': TEST_SIZE,
    'seed': split_seed,
    'shuffled': True,
    'stratified': True,
    'train_n': len(y_train),
    'test_n': len(y_test),
    'train_pos': int((y_train == 1).sum()),
    'train_neg': int((y_train == 0).sum()),
    'test_pos': int((y_test == 1).sum()),
    'test_neg': int((y_test == 0).sum()),
}

# SMOTE for balancing
try:
    smote = SMOTE(random_state=42, k_neighbors=min(5, len(y_train)-1))
    X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
    _smote_applied = True
except Exception:
    X_train_balanced, y_train_balanced = X_train, y_train
    _smote_applied = False

pipeline_state['smote'] = {
    'applied': _smote_applied,
    'before_pos': int((y_train == 1).sum()),
    'before_neg': int((y_train == 0).sum()),
    'after_pos': int((pd.Series(y_train_balanced) == 1).sum()),
    'after_neg': int((pd.Series(y_train_balanced) == 0).sum()),
    'synthetic_added': max(0, len(y_train_balanced) - len(y_train)),
}

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_balanced)
X_test_scaled = scaler.transform(X_test)

# Capture scaling stats for a sample feature
_sample_feat = selected_features[0]
_sample_idx = 0
try:
    _xb_arr = X_train_balanced.values if hasattr(X_train_balanced, 'values') else X_train_balanced
    pipeline_state['scale'] = {
        'feature_count': X_train_scaled.shape[1],
        'sample_feature': _sample_feat,
        'pre_mean': float(_xb_arr[:, _sample_idx].mean()),
        'pre_std': float(_xb_arr[:, _sample_idx].std()),
        'post_mean': float(X_train_scaled[:, _sample_idx].mean()),
        'post_std': float(X_train_scaled[:, _sample_idx].std()),
        'all_pre_means': [float(_xb_arr[:, i].mean()) for i in range(min(10, X_train_scaled.shape[1]))],
        'all_post_means': [float(X_train_scaled[:, i].mean()) for i in range(min(10, X_train_scaled.shape[1]))],
    }
except Exception:
    pipeline_state['scale'] = {'feature_count': X_train_scaled.shape[1], 'error': 'stats unavailable'}

# ==================== TRAIN MODELS ====================
@st.cache_resource
def train_models(X_train, y_train, X_test, y_test):
    """Train all 4 models"""
    models = {
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        'Logistic Regression': LogisticRegression(C=1.0, max_iter=1000, random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42),
        'Support Vector Machine': SVC(kernel='rbf', C=1.0, probability=True, random_state=42)
    }
    
    results = {}
    for name, model in models.items():
        try:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            
            if hasattr(model, 'predict_proba'):
                y_pred_proba = model.predict_proba(X_test)[:, 1]
            else:
                y_pred_proba = model.decision_function(X_test)
                y_pred_proba = (y_pred_proba - y_pred_proba.min()) / (y_pred_proba.max() - y_pred_proba.min() + 1e-10)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0),
                'auc_roc': roc_auc_score(y_test, y_pred_proba),
                'y_pred': y_pred,
                'y_pred_proba': y_pred_proba
            }
        except Exception as e:
            st.warning(f"Could not train {name}: {str(e)[:50]}")
    
    return results

results = train_models(X_train_scaled, y_train_balanced, X_test_scaled, y_test)

if not results:
    st.error("❌ Could not train any models!")
    st.stop()

# ==================== TABS ====================
tab1, tab_pipeline, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Overview", "🔧 Pipeline", "📈 Performance", "🔮 Predictor", "⚖️ Comparison", "📥 Export", "🧠 Explainability"
])

# ==================== TAB 1: OVERVIEW ====================
with tab1:
    st.markdown("""
    <span class="section-label">Tab 01 · Exploratory Analysis</span>
    <h2 class="section-title">Dataset Overview &amp; Interpretation</h2>
    <p class="section-subtitle">Summary statistics, class balance, feature distributions, and correlation analysis for the loaded surveillance data.</p>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Total Cases", f"{len(df_processed):,}")
        st.caption("All cases in dataset")
    with col2:
        st.metric("Features Used", len(selected_features))
        st.caption("Top features by variance")
    with col3:
        st.metric("Test Set", f"{len(y_test):,}")
        st.caption(f"25% of data · seed {split_seed}")
    with col4:
        pos_count = (y == 1).sum()
        st.metric("Positive Cases", f"{pos_count:,}")
        st.caption(f"{pos_count/len(y)*100:.1f}% positive")
    
    st.markdown("---")
    st.markdown("#### 📈 Interpretation of Dataset Summary:")
    st.info("""
    **What this table shows:**
    - **count**: Number of non-missing values
    - **mean**: Average value (center of data)
    - **std**: Standard deviation (how spread out the data is)
    - **min/max**: Smallest and largest values
    
    **What to look for:**
    - If std is high → feature is very variable
    - If min and max are far apart → feature has wide range
    - If mean is close to median → data is normally distributed
    """)
    
    st.markdown("### Dataset Summary Statistics:")
    st.dataframe(df_processed.describe(), use_container_width=True)

    st.markdown("---")
    st.markdown("### 📊 Feature Distribution Analysis:")
    
    # Distribution of top 3 features
    top_features = selected_features[:3]
    dist_cols = st.columns(3)
    
    for idx, feature in enumerate(top_features):
        with dist_cols[idx]:
            fig_dist = px.histogram(df_processed, x=feature, nbins=30, 
                                   title=f"Distribution: {feature}",
                                   labels={feature: feature, 'count': 'Frequency'})
            st.plotly_chart(fig_dist, use_container_width=True)
            
            mean_val = df_processed[feature].mean()
            median_val = df_processed[feature].median()
            st.caption(f"Mean: {mean_val:.2f} | Median: {median_val:.2f}")
    
    st.markdown("---")
    st.markdown("### 📈 Target Variable Distribution:")
    
    target_counts = y.value_counts()
    fig_target = px.pie(values=target_counts.values, names=['Lassa Negative', 'Lassa Positive'],
                        title='Dataset Class Distribution (Positive vs Negative)',
                        color_discrete_sequence=['#3498db', '#e74c3c'])
    st.plotly_chart(fig_target, use_container_width=True)
    
    st.markdown(f"""
    **Interpretation:**
    - **Lassa Negative:** {target_counts.get(0, 0):,} cases ({target_counts.get(0, 0)/len(y)*100:.1f}%)
    - **Lassa Positive:** {target_counts.get(1, 0):,} cases ({target_counts.get(1, 0)/len(y)*100:.1f}%)
    - Class balance: {"Balanced ✅" if 0.4 < target_counts.get(1, 0)/len(y) < 0.6 else "Imbalanced ⚠️"}
    """)
    
    st.markdown("---")
    st.markdown("### 📊 Correlation Heatmap (Top Features):")
    
    # Correlation between top features and target
    top_5_features = selected_features[:5]
    corr_data = df_processed[top_5_features + [target_col]]
    corr_matrix = corr_data.corr()
    
    fig_corr = px.imshow(corr_matrix, 
                         labels=dict(color="Correlation"),
                         title="Correlation Matrix: Top Features vs Target",
                         color_continuous_scale='RdBu', zmin=-1, zmax=1)
    st.plotly_chart(fig_corr, use_container_width=True)
    
    st.markdown("""
    **How to read:**
    - **+1** = Perfect positive correlation (increase together)
    - **0** = No correlation (independent)
    - **-1** = Perfect negative correlation (move opposite)
    - Darker red = Stronger positive correlation with Lassa positive
    - Darker blue = Stronger negative correlation
    """)
    
    st.markdown("---")
    st.markdown("### 📊 Missing Data Analysis:")
    
    missing_data = df.isnull().sum()
    if missing_data.sum() > 0:
        missing_pct = (missing_data[missing_data > 0] / len(df) * 100).sort_values(ascending=False)
        fig_missing = px.bar(x=missing_pct.index, y=missing_pct.values,
                            title='Missing Data by Feature (%)',
                            labels={'x': 'Feature', 'y': 'Missing %'})
        st.plotly_chart(fig_missing, use_container_width=True)
    else:
        st.success("✅ No missing data - dataset is complete!")

# ==================== TAB · PIPELINE (PREPROCESSING VISUALISATION) ====================
def _step_header(num, icon, title, subtitle=""):
    sub = f'<div style="font-size:0.88rem; color:#64748B; margin-top:0.15rem;">{subtitle}</div>' if subtitle else ''
    st.markdown(f"""
    <div style="display:flex; align-items:center; gap:1rem; margin:1.75rem 0 0.75rem 0;">
        <div style="width:48px; height:48px; flex-shrink:0; background:linear-gradient(135deg, #0B5394, #14B8A6); border-radius:12px; display:flex; align-items:center; justify-content:center; color:white; font-weight:800; font-size:0.95rem; box-shadow:0 4px 14px rgba(11,83,148,0.25);">{num}</div>
        <div>
            <div style="font-size:1.15rem; font-weight:700; color:#0F172A; line-height:1.2;">{icon} {title}</div>
            {sub}
        </div>
    </div>
    """, unsafe_allow_html=True)

with tab_pipeline:
    st.markdown("""
    <span class="section-label">Tab 02 · Data Processing</span>
    <h2 class="section-title">Preprocessing Pipeline — Every Step Visible</h2>
    <p class="section-subtitle">A transparent, auditable view of every transformation applied to your data before models train. Useful for the methods section of your paper, peer review, and clinical trust.</p>
    """, unsafe_allow_html=True)

    raw = pipeline_state['raw']
    clean = pipeline_state['clean']
    tgt = pipeline_state['target']
    prep = pipeline_state['prepare']
    feat = pipeline_state['features']
    spl = pipeline_state['split']
    sm = pipeline_state['smote']
    sc = pipeline_state['scale']

    # ---------- STEP 1: RAW DATA ----------
    _step_header("01", "📥", "Raw Data Loaded", f"{raw['filename']} — {raw['rows']:,} rows × {raw['cols']} columns")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{raw['rows']:,}")
    c2.metric("Columns", raw['cols'])
    c3.metric("Total NaN cells", f"{raw['total_missing']:,}")
    c4.metric("% Missing", f"{raw['pct_missing']:.2f}%")
    st.markdown("**First 8 rows (preview):**")
    st.dataframe(raw['preview'], use_container_width=True, height=270, hide_index=True)
    if raw['dtypes']:
        st.markdown("**Column types detected:**")
        dt_df = pd.DataFrame(list(raw['dtypes'].items()), columns=['Dtype', 'Count'])
        fig_dt = px.bar(dt_df, x='Dtype', y='Count', title=None, color='Dtype',
                        color_discrete_sequence=CHART_PALETTE, height=260)
        fig_dt.update_layout(showlegend=False)
        st.plotly_chart(fig_dt, use_container_width=True)

    # ---------- STEP 2: CLEANING ----------
    dropped_count = len(clean['cols_dropped'])
    _step_header("02", "🧹", "Data Cleaning",
                 f"Auto-dropped {dropped_count} datetime / ID-like columns" if dropped_count else "No columns needed dropping")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Columns dropped", dropped_count)
        st.metric("Columns remaining", clean['cols'])
    with c2:
        if clean['cols_dropped']:
            st.markdown("**Dropped columns:**")
            chips = " ".join([
                f'<span style="display:inline-block; background:#FEF2F2; color:#991B1B; padding:0.3rem 0.7rem; border-radius:999px; font-size:0.78rem; font-weight:600; margin:0.15rem 0.2rem 0.15rem 0; border:1px solid #FECACA;">{c}</span>'
                for c in clean['cols_dropped'][:30]
            ])
            st.markdown(f'<div style="background:white; padding:0.85rem; border-radius:10px; border:1px solid #E2E8F0; line-height:2;">{chips}</div>', unsafe_allow_html=True)
            st.caption(f"Rule: drop any column matching `id`, `patient_id`, `case_id`, `row_id`, `index` (case-insensitive) or with `datetime64` dtype.")
        else:
            st.info("No datetime or ID-like columns found — clean already.")

    # ---------- STEP 3: TARGET DETECTION ----------
    _step_header("03", "🎯", "Target Column Detected",
                 f"Auto-selected `{tgt['col']}` ({tgt['unique_count']} unique values, {tgt['missing_in_target']} missing)")
    c1, c2 = st.columns([1, 2])
    with c1:
        st.metric("Target column", tgt['col'])
        st.metric("Unique values", tgt['unique_count'])
        st.metric("Rows w/ NaN target", tgt['missing_in_target'])
    with c2:
        if tgt['raw_values']:
            tv_df = pd.DataFrame(list(tgt['raw_values'].items()), columns=['Raw value', 'Count'])
            fig_tv = px.bar(tv_df, x='Raw value', y='Count', title="Raw Target Value Distribution",
                            color_discrete_sequence=[BRAND_PRIMARY], height=280)
            st.plotly_chart(fig_tv, use_container_width=True)

    # ---------- STEP 4: CATEGORICAL ENCODING ----------
    _step_header("04", "🔤", "Categorical Encoding",
                 f"{len(prep['encoded_cols'])} text columns label-encoded to integers")
    if prep['encoded_cols']:
        chips = " ".join([
            f'<span style="display:inline-block; background:#EFF6FF; color:#0B5394; padding:0.3rem 0.7rem; border-radius:999px; font-size:0.78rem; font-weight:600; margin:0.15rem 0.2rem; border:1px solid #BFDBFE;">{c}</span>'
            for c in prep['encoded_cols']
        ])
        st.markdown(f'<div style="background:white; padding:1rem; border-radius:10px; border:1px solid #E2E8F0; line-height:2;">{chips}</div>', unsafe_allow_html=True)
        st.caption("Strategy: `LabelEncoder` per column. Each unique string value gets a stable integer.")
    else:
        st.info("All non-target columns were already numeric — no encoding needed.")

    # ---------- STEP 5: MISSING-VALUE IMPUTATION ----------
    _step_header("05", "🧩", "Missing-Value Imputation",
                 f"Filled {prep['nan_filled_total']:,} NaN cells across {len(prep['imputed_cols'])} columns with column median")
    if prep['imputed_cols']:
        imp_df = pd.DataFrame(prep['imputed_cols'], columns=['Column', 'NaN filled'])
        fig_imp = px.bar(imp_df, x='Column', y='NaN filled', title="Imputation by Column (top 15)",
                         color_discrete_sequence=[BRAND_ACCENT], height=320)
        fig_imp.update_layout(xaxis_tickangle=-30)
        st.plotly_chart(fig_imp, use_container_width=True)
        st.caption("Strategy: median imputation per numeric column. Median is robust to outliers and preserves distribution shape.")
    else:
        st.info("No missing values in features after cleaning — no imputation needed.")
    if prep['rows_dropped_for_nan_target']:
        st.caption(f"📌 Also: {prep['rows_dropped_for_nan_target']} rows had a missing TARGET value and were dropped entirely (rows: {prep['rows_pre']:,} → {prep['rows_post']:,}).")

    # ---------- STEP 6: TARGET BINARISATION ----------
    _step_header("06", "⚖️", "Target Binarisation",
                 f"Binary classes after preparation: {prep['target_distribution']}")
    td = prep['target_distribution']
    if td:
        td_df = pd.DataFrame([
            {'Class': 'Negative (0)', 'Count': td.get(0, 0)},
            {'Class': 'Positive (1)', 'Count': td.get(1, 0)},
        ])
        fig_td = px.bar(td_df, x='Class', y='Count', color='Class',
                        color_discrete_map={'Negative (0)': BRAND_PRIMARY, 'Positive (1)': BRAND_DANGER},
                        title="Final Binary Target Distribution", height=320)
        fig_td.update_layout(showlegend=False)
        st.plotly_chart(fig_td, use_container_width=True)
        total_td = sum(td.values())
        pos_pct = (td.get(1, 0) / total_td * 100) if total_td else 0
        st.caption(f"Positive class rate: **{pos_pct:.1f}%** — {'balanced ✅' if 40 <= pos_pct <= 60 else 'imbalanced ⚠ (SMOTE will correct this in step 09)'}")

    # ---------- STEP 7: FEATURE SELECTION ----------
    _step_header("07", "📊", "Feature Selection",
                 f"Strategy: {feat['method']} → {feat['selected_count']} features chosen from {feat['total_candidates']} numeric candidates")
    if feat['variances']:
        var_df = pd.DataFrame(list(feat['variances'].items()), columns=['Feature', 'Variance']).sort_values('Variance', ascending=True)
        fig_var = px.bar(var_df, x='Variance', y='Feature', orientation='h',
                         title="Selected Features (ranked by variance)",
                         color='Variance', color_continuous_scale='Viridis',
                         height=max(280, 22 * len(var_df)))
        st.plotly_chart(fig_var, use_container_width=True)
        st.caption("Higher variance = more information content. Constant columns are uninformative and would be filtered first.")

    # ---------- STEP 8: TRAIN / TEST SPLIT ----------
    _step_header("08", "✂️", "Train / Test Split",
                 f"{int((1-spl['test_size'])*100)}% / {int(spl['test_size']*100)}% — stratified, shuffled, seed={spl['seed']}")
    sc1, sc2 = st.columns(2)
    with sc1:
        st.metric(f"Train ({int((1-spl['test_size'])*100)}%)", f"{spl['train_n']:,}")
        st.caption(f"Negatives: {spl['train_neg']:,} · Positives: {spl['train_pos']:,}")
    with sc2:
        st.metric(f"Test ({int(spl['test_size']*100)}%)", f"{spl['test_n']:,}")
        st.caption(f"Negatives: {spl['test_neg']:,} · Positives: {spl['test_pos']:,}")
    split_df = pd.DataFrame([
        {'Set': 'Train', 'Class': 'Negative (0)', 'Count': spl['train_neg']},
        {'Set': 'Train', 'Class': 'Positive (1)', 'Count': spl['train_pos']},
        {'Set': 'Test',  'Class': 'Negative (0)', 'Count': spl['test_neg']},
        {'Set': 'Test',  'Class': 'Positive (1)', 'Count': spl['test_pos']},
    ])
    fig_split = px.bar(split_df, x='Set', y='Count', color='Class',
                       title="Class Balance per Set (stratification preserves the ratio)",
                       color_discrete_map={'Negative (0)': BRAND_PRIMARY, 'Positive (1)': BRAND_DANGER},
                       height=340)
    st.plotly_chart(fig_split, use_container_width=True)
    st.caption(f"Stratification ensures train and test have the same positive-class rate. Change the seed in the sidebar to re-shuffle.")

    # ---------- STEP 9: SMOTE BALANCING ----------
    _step_header("09", "🔁", "SMOTE Class Balancing (training set only)",
                 f"{'Applied ✓' if sm['applied'] else 'Skipped (single-class or error)'} — {sm['synthetic_added']:,} synthetic positive samples added")
    if sm['applied']:
        smote_df = pd.DataFrame([
            {'Stage': 'Before SMOTE', 'Class': 'Negative (0)', 'Count': sm['before_neg']},
            {'Stage': 'Before SMOTE', 'Class': 'Positive (1)', 'Count': sm['before_pos']},
            {'Stage': 'After SMOTE',  'Class': 'Negative (0)', 'Count': sm['after_neg']},
            {'Stage': 'After SMOTE',  'Class': 'Positive (1)', 'Count': sm['after_pos']},
        ])
        fig_smote = px.bar(smote_df, x='Stage', y='Count', color='Class',
                           title="Training-Set Class Distribution — Before vs After SMOTE",
                           color_discrete_map={'Negative (0)': BRAND_PRIMARY, 'Positive (1)': BRAND_DANGER},
                           height=340)
        st.plotly_chart(fig_smote, use_container_width=True)
        st.caption("SMOTE generates synthetic positive samples by interpolating between nearest neighbours. **Applied to training set only** — test set keeps its original class distribution to ensure honest evaluation.")
    else:
        st.warning("SMOTE was skipped (single-class training set or insufficient samples). Models trained on the raw distribution.")

    # ---------- STEP 10: STANDARD SCALING ----------
    _step_header("10", "📏", "Standard Scaling (z-score normalisation)",
                 f"All {sc.get('feature_count', 0)} numeric features scaled to mean ≈ 0, std ≈ 1")
    if 'sample_feature' in sc:
        scale_cols = st.columns([1, 1])
        with scale_cols[0]:
            st.markdown(f"**Sample feature: `{sc['sample_feature']}`**")
            ss = pd.DataFrame([
                {'Metric': 'Mean', 'Before scaling': sc['pre_mean'], 'After scaling': sc['post_mean']},
                {'Metric': 'Std', 'Before scaling': sc['pre_std'], 'After scaling': sc['post_std']},
            ])
            st.dataframe(ss, use_container_width=True, hide_index=True)
        with scale_cols[1]:
            if sc.get('all_pre_means') and sc.get('all_post_means'):
                feats_shown = selected_features[:len(sc['all_pre_means'])]
                ms_df = pd.DataFrame({
                    'Feature': feats_shown * 2,
                    'Mean': sc['all_pre_means'] + sc['all_post_means'],
                    'Stage': ['Before'] * len(feats_shown) + ['After'] * len(feats_shown),
                })
                fig_ms = px.bar(ms_df, x='Feature', y='Mean', color='Stage', barmode='group',
                                title="Feature Means — Before vs After Scaling (first 10)",
                                color_discrete_sequence=[BRAND_PRIMARY, BRAND_ACCENT], height=320)
                fig_ms.update_layout(xaxis_tickangle=-30)
                st.plotly_chart(fig_ms, use_container_width=True)
        st.caption("`StandardScaler` is **fitted on the training set only**, then applied to test — prevents data leakage. Required for SVM and Logistic Regression; tree models are scale-invariant but unaffected.")

    # ---------- FOOTER OF PIPELINE TAB ----------
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(f"""
    <div style="background:linear-gradient(135deg, #0B5394 0%, #14B8A6 100%); border-radius:14px; padding:1.5rem; color:white; box-shadow:0 8px 24px rgba(11,83,148,0.2);">
        <div style="font-size:0.72rem; font-weight:700; letter-spacing:0.12em; text-transform:uppercase; opacity:0.9;">Pipeline Complete</div>
        <div style="font-size:1.2rem; font-weight:700; margin-top:0.25rem;">Ready for 4-model training</div>
        <div style="font-size:0.92rem; opacity:0.94; margin-top:0.4rem; line-height:1.5;">
            All 10 preprocessing stages succeeded. The same seed ({spl['seed']}) and parameters listed above are used for every model. Switch to the <strong>Performance</strong> tab for metrics, or <strong>Explainability</strong> for SHAP analysis.
        </div>
    </div>
    """, unsafe_allow_html=True)

# ==================== TAB 2: PERFORMANCE ====================
with tab2:
    st.markdown("""
    <span class="section-label">Tab 02 · Model Evaluation</span>
    <h2 class="section-title">Performance Metrics &amp; Diagnostics</h2>
    <p class="section-subtitle">Per-model accuracy, precision, recall, F1, AUC-ROC, confusion matrix, and ROC curve with clinical interpretation.</p>
    """, unsafe_allow_html=True)
    
    model_name = st.selectbox("Select Model:", list(results.keys()))
    
    result = results[model_name]
    
    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Accuracy", f"{result['accuracy']:.2%}")
    col2.metric("Precision", f"{result['precision']:.2%}")
    col3.metric("Recall", f"{result['recall']:.2%}")
    col4.metric("F1-Score", f"{result['f1']:.2%}")
    col5.metric("AUC-ROC", f"{result['auc_roc']:.2%}")
    
    st.markdown("---")
    st.markdown("#### 📊 What These Metrics Mean:")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown(f"""
        **Accuracy = {result['accuracy']:.2%}**
        - Out of 100 cases, {result['accuracy']*100:.0f} are correctly predicted
        - Good for balanced datasets
        - Can be misleading if classes are imbalanced
        
        **Precision = {result['precision']:.2%}**
        - When model says "POSITIVE", it's correct {result['precision']*100:.0f}% of the time
        - Prevents false alarms
        - High precision = few false positives
        
        **Recall = {result['recall']:.2%}**
        - Model catches {result['recall']*100:.0f}% of actual positive cases
        - Important for disease detection (don't miss cases!)
        - High recall = few false negatives
        """)
    
    with col2:
        st.markdown(f"""
        **F1-Score = {result['f1']:.2%}**
        - Balance between Precision and Recall
        - Best single metric for imbalanced data
        - Range: 0 (worst) to 1 (best)
        - Formula: 2 × (Precision × Recall) / (Precision + Recall)
        
        **AUC-ROC = {result['auc_roc']:.2%}**
        - Measures model's ability to distinguish classes
        - 0.5 = random guessing
        - 1.0 = perfect classification
        - Robust to class imbalance
        """)
    
    st.markdown("---")
    st.markdown("### 📋 Confusion Matrix Interpretation:")
    
    cm = confusion_matrix(y_test, result['y_pred'])
    fig = px.imshow(cm, labels=dict(x="Predicted", y="Actual", color="Count"),
                     x=['Negative (No Lassa)', 'Positive (Lassa)'], 
                     y=['Negative (No Lassa)', 'Positive (Lassa)'],
                     color_continuous_scale='Blues', text_auto=True)
    
    st.plotly_chart(fig, use_container_width=True)
    
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0,0], 0, 0, cm[0,0])
    
    st.markdown(f"""
    **Confusion Matrix Breakdown:**
    
    | Metric | Value | Meaning |
    |--------|-------|---------|
    | **True Negatives (TN)** | {tn} | Correctly identified as NO Lassa |
    | **False Positives (FP)** | {fp} | Incorrectly said YES Lassa (should be NO) |
    | **False Negatives (FN)** | {fn} | Incorrectly said NO Lassa (should be YES) ⚠️ |
    | **True Positives (TP)** | {tp} | Correctly identified as YES Lassa |
    
    **Critical Note:** False Negatives (FN) are most dangerous - missing a Lassa case!
    """)    
    st.markdown("---")
    st.markdown("### 📊 Classification Metrics Visualization:")
    
    # Bar chart of all metrics
    metrics_dict = {
        'Accuracy': result['accuracy'],
        'Precision': result['precision'],
        'Recall': result['recall'],
        'F1-Score': result['f1'],
        'AUC-ROC': result['auc_roc']
    }
    
    fig_metrics = px.bar(x=list(metrics_dict.keys()), y=list(metrics_dict.values()),
                         title=f'{model_name}: All Performance Metrics',
                         labels={'x': 'Metric', 'y': 'Score'},
                         color=list(metrics_dict.values()),
                         color_continuous_scale='Viridis')
    st.plotly_chart(fig_metrics, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 📊 ROC Curve Analysis:")
    
    from sklearn.metrics import roc_curve, roc_auc_score
    fpr, tpr, _ = roc_curve(y_test, result['y_pred_proba'])
    fig_roc = px.area(x=fpr, y=tpr,
                      title=f'ROC Curve - {model_name}',
                      labels={'x': 'False Positive Rate', 'y': 'True Positive Rate'},
                      color_discrete_sequence=['#3498db'])
    
    fig_roc.add_scatter(x=[0, 1], y=[0, 1], mode='lines',
                        name='Random Classifier',
                        line=dict(dash='dash', color='red'))
    
    st.plotly_chart(fig_roc, use_container_width=True)
    
    st.markdown("""
    **ROC Curve Interpretation:**
    - **Curve above diagonal** = Better than random guessing
    - **Curve at top-left** = Perfect classification
    - **Closer to top-left** = Better model
    """)
    
    st.markdown("---")
    st.markdown("### 📊 Error Analysis:")
    
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (cm[0,0], 0, 0, cm[0,0])
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    fpr_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Sensitivity", f"{sensitivity:.2%}")
        st.caption("Lassa cases caught")
    
    with col2:
        st.metric("Specificity", f"{specificity:.2%}")
        st.caption("Non-Lassa correctly ID'd")
    
    with col3:
        st.metric("False Alarm Rate", f"{fpr_rate:.2%}")
        st.caption("False positives")


# ==================== TAB 3: PREDICTOR ====================
with tab3:
    st.markdown("""
    <span class="section-label">Tab 03 · Live Prediction</span>
    <h2 class="section-title">Single Case Predictor</h2>
    <p class="section-subtitle">Enter clinical features for an individual suspected case to receive an instant Lassa positivity prediction with model confidence.</p>
    """, unsafe_allow_html=True)
    st.markdown("""
    **How to use:**
    1. **Dropdowns** - Select actual values (Male/Female, County names, Yes/No, etc.)
    2. **Sliders** - Slide to adjust (shows actual value like age 21, 35, etc.)
    3. Click **Predict** button
    4. Get instant results with confidence score
    """)
    
    st.markdown("---")
    st.markdown("#### 📊 Input Types Explained:")
    st.info("""
    **Categorical (Dropdowns):**
    - Select from actual categories: Male/Female, County names, Yes/No
    - These are converted to numbers for the model
    
    **Numeric (Sliders):**
    - Age, fever presence, symptom counts
    - Shows actual values (not normalized)
    - Slider adjusts the real value
    """)
    
    # Initialize session state
    if 'predictor_state' not in st.session_state:
        st.session_state.predictor_state = {}
    
    # Only use features that exist in the data
    available_features = [f for f in selected_features if f in X_selected.columns]
    
    st.info(f"✅ Using {len(available_features)} available features from training")
    
    feature_inputs = {}
    cols = st.columns(3)
    
    for idx, feature in enumerate(available_features):  # Use ALL available features
        col = cols[idx % 3]
        with col:
            st.markdown(f"**{feature}**")
            
            feature_data = X_selected[feature]
            unique_vals = sorted(feature_data.dropna().unique())
            
            # Categorical (few unique values)
            if len(unique_vals) <= 10:
                display_vals = [str(int(v) if isinstance(v, (int, float)) and v == int(v) else v) for v in unique_vals]
                selected_display = col.selectbox(
                    "Select:",
                    display_vals,
                    key=f"select_{feature}",
                    label_visibility="collapsed"
                )
                try:
                    feature_inputs[feature] = float(selected_display)
                except:
                    le = LabelEncoder()
                    le.fit([str(v) for v in unique_vals])
                    feature_inputs[feature] = float(le.transform([selected_display])[0])
            # Numeric (many unique values)
            else:
                min_val = float(feature_data.min())
                max_val = float(feature_data.max())
                mid_val = float(feature_data.median())
                current_val = st.session_state.predictor_state.get(feature, mid_val)
                
                feature_inputs[feature] = col.slider(
                    "Value:",
                    min_value=min_val,
                    max_value=max_val,
                    value=current_val,
                    step=(max_val - min_val) / 20 if max_val > min_val else 1.0,
                    key=f"slider_{feature}",
                    label_visibility="collapsed"
                )
                st.session_state.predictor_state[feature] = feature_inputs[feature]
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("🔮 Predict", use_container_width=True):
            try:
                # Create input with ALL training features
                input_data = pd.DataFrame([feature_inputs])
                
                # ULTRA ROBUST: Fill ALL missing features with median from training data
                for feature in selected_features:
                    if feature not in input_data.columns:
                        # Get median from training data
                        median_val = X_train[feature].median() if feature in X_train.columns else 0.0
                        input_data[feature] = float(median_val)
                
                # Ensure correct column order (MUST match scaler's training)
                input_data = input_data[selected_features]
                
                # Scale using the trained scaler
                input_scaled = scaler.transform(input_data)
                
                # Make prediction with best model
                best_model = results[list(results.keys())[0]]['model']
                prediction = best_model.predict(input_scaled)[0]
                confidence = best_model.predict_proba(input_scaled)[0, 1]
                
                st.markdown("---")
                st.markdown("## 📊 Prediction Results:")
                
                col1, col2 = st.columns(2)
                with col1:
                    if prediction == 1:
                        st.success(f"✅ **PREDICTION: Lassa POSITIVE**")
                        st.markdown(f"""
                        **What this means:**
                        - The model predicts this patient **likely has Lassa fever**
                        - Based on the input symptoms and characteristics
                        - **NEXT STEPS:**
                          1. Proceed with clinical confirmation
                          2. Order RT-PCR testing immediately
                          3. Isolate patient following safety protocols
                          4. Notify health authorities
                        """)
                    else:
                        st.info(f"❌ **PREDICTION: Lassa NEGATIVE**")
                        st.markdown(f"""
                        **What this means:**
                        - The model predicts this patient **likely does NOT have Lassa**
                        - Symptoms suggest other illness
                        - **NEXT STEPS:**
                          1. Continue investigation for alternative diagnoses
                          2. Test for other viral hemorrhagic fevers if symptoms persist
                          3. Consider other common diseases with similar symptoms
                          4. Follow up with patient
                        """)
                with col2:
                    conf_pct = max(confidence, 1-confidence)
                    st.metric("Model Confidence", f"{conf_pct:.1%}")
                    st.markdown(f"""
                    **Interpretation:**
                    - Model is **{conf_pct:.0%}** confident in this prediction
                    
                    **Confidence Levels:**
                    - 🟢 **80%+** = Very High Confidence
                    - 🟡 **60-80%** = Good Confidence
                    - 🟠 **50-60%** = Moderate Confidence ⚠️
                    - 🔴 **<50%** = Low Confidence (uncertain)
                    
                    **⚠️ IMPORTANT:** 
                    This is a **ML prediction**, NOT a clinical diagnosis.
                    Always confirm with:
                    - Clinical examination
                    - Laboratory tests (RT-PCR)
                    - Professional medical judgment
                    """)
                
                st.markdown("---")
                st.markdown("#### 📋 Your Input Summary:")
                summary_df = pd.DataFrame({
                    'Feature': list(feature_inputs.keys()),
                    'Value': list(feature_inputs.values())
                })
                st.dataframe(summary_df, use_container_width=True)
                
            except Exception as e:
                st.error(f"❌ Prediction error: {str(e)}")
                st.info("Please try again with different input values")

# ==================== TAB 4: COMPARISON ====================
with tab4:
    st.markdown("""
    <span class="section-label">Tab 04 · Cross-Model Benchmark</span>
    <h2 class="section-title">Model Comparison &amp; Recommendation</h2>
    <p class="section-subtitle">Side-by-side comparison of all four classifiers across every metric, with a recommended model for clinical deployment.</p>
    """, unsafe_allow_html=True)
    
    comparison_df = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [f"{results[m]['accuracy']:.2%}" for m in results.keys()],
        'Precision': [f"{results[m]['precision']:.2%}" for m in results.keys()],
        'Recall': [f"{results[m]['recall']:.2%}" for m in results.keys()],
        'F1-Score': [f"{results[m]['f1']:.2%}" for m in results.keys()],
        'AUC-ROC': [f"{results[m]['auc_roc']:.2%}" for m in results.keys()],
    })
    
    st.dataframe(comparison_df, use_container_width=True)
    
    st.markdown("---")
    st.markdown("#### 📊 Model Comparison Interpretation:")
    
    st.info("""
    **How to compare models:**
    - **Best Accuracy** = Overall best at correct predictions
    - **Best Precision** = Fewest false alarms (good for resources)
    - **Best Recall** = Catches most cases (good for disease screening)
    - **Best F1-Score** = Best balanced performance
    - **Best AUC-ROC** = Best at separating classes across thresholds
    
    **For Lassa fever diagnosis:** 
    - **Recall is MOST important** (don't miss cases!)
    - Then Precision (reduce unnecessary treatment)
    - Then Accuracy (overall correctness)
    """)
    
    metrics_data = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[m]['accuracy'] for m in results.keys()],
        'Precision': [results[m]['precision'] for m in results.keys()],
        'Recall': [results[m]['recall'] for m in results.keys()],
        'F1-Score': [results[m]['f1'] for m in results.keys()],
    })
    
    fig = px.bar(metrics_data, x='Model', y=['Accuracy', 'Precision', 'Recall', 'F1-Score'],
                 barmode='group', title='Model Performance Comparison - Interpretation Guide',
                 labels={'value': 'Score', 'variable': 'Metric'})
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.markdown("""
    **Reading the chart:**
    - **Tall bars** = Better performance
    - **Balanced bars** = Good across all metrics
    - **Uneven bars** = Specialized strength (e.g., high recall but low precision)
    """)
    
    st.markdown("---")
    st.markdown("### 📊 Accuracy Comparison Across Models:")
    
    accuracy_data = pd.DataFrame({
        'Model': list(results.keys()),
        'Accuracy': [results[m]['accuracy'] * 100 for m in results.keys()]
    }).sort_values('Accuracy', ascending=True)
    
    fig_accuracy = px.bar(accuracy_data, y='Model', x='Accuracy', orientation='h',
                           title='Accuracy Comparison',
                           labels={'Accuracy': 'Accuracy (%)', 'Model': 'Model'},
                           color='Accuracy',
                           color_continuous_scale='Greens')
    st.plotly_chart(fig_accuracy, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 📊 Recall Comparison (CRITICAL for Lassa Detection):")
    
    recall_data = pd.DataFrame({
        'Model': list(results.keys()),
        'Recall': [results[m]['recall'] * 100 for m in results.keys()]
    }).sort_values('Recall', ascending=True)
    
    fig_recall = px.bar(recall_data, y='Model', x='Recall', orientation='h',
                         title='Recall Comparison - MOST IMPORTANT FOR DISEASE DETECTION',
                         labels={'Recall': 'Recall (%)', 'Model': 'Model'},
                         color='Recall',
                         color_continuous_scale='Reds')
    st.plotly_chart(fig_recall, use_container_width=True)
    
    st.markdown("""
    ⚠️ **Why Recall matters most:**
    - High Recall = catches more Lassa cases
    - Low Recall = misses dangerous cases
    - In medical diagnosis: MISSING A CASE IS WORSE than false alarm
    """)
    
    st.markdown("---")
    st.markdown("### 📊 Precision vs Recall Trade-off:")
    
    tradeoff_data = pd.DataFrame({
        'Model': list(results.keys()),
        'Precision': [results[m]['precision'] * 100 for m in results.keys()],
        'Recall': [results[m]['recall'] * 100 for m in results.keys()]
    })
    
    fig_tradeoff = px.scatter(tradeoff_data, x='Recall', y='Precision',
                              text='Model', size=[30]*len(tradeoff_data),
                              title='Precision vs Recall Trade-off',
                              labels={'Recall': 'Recall (%)', 'Precision': 'Precision (%)'},
                              color_discrete_sequence=['#3498db'])
    fig_tradeoff.update_traces(textposition='top center')
    st.plotly_chart(fig_tradeoff, use_container_width=True)
    
    st.markdown("""
    **Trade-off Explanation:**
    - **Top-right** = Best (high precision AND high recall)
    - **High Recall, Low Precision** = Catches cases but many false alarms
    - **High Precision, Low Recall** = Accurate but misses cases
    - **For Lassa:** Favor HIGH RECALL (catch all cases!) over precision
    """)
    
    st.markdown("---")
    st.markdown("### 📊 F1-Score Ranking (Balanced Performance):")
    
    f1_data = pd.DataFrame({
        'Model': list(results.keys()),
        'F1-Score': [results[m]['f1'] * 100 for m in results.keys()]
    }).sort_values('F1-Score', ascending=False)
    
    colors_f1 = ['#2ecc71' if f >= 80 else '#f39c12' if f >= 60 else '#e74c3c' 
                 for f in f1_data['F1-Score']]
    
    fig_f1 = px.bar(f1_data, x='Model', y='F1-Score',
                    title='F1-Score: Best Balanced Performance',
                    labels={'F1-Score': 'F1-Score (%)', 'Model': 'Model'},
                    color=colors_f1)
    st.plotly_chart(fig_f1, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 📊 Model Performance Radar Chart:")
    
    fig_radar = go.Figure()
    
    for model_name in results.keys():
        fig_radar.add_trace(go.Scatterpolar(
            r=[
                results[model_name]['accuracy'] * 100,
                results[model_name]['precision'] * 100,
                results[model_name]['recall'] * 100,
                results[model_name]['f1'] * 100,
                results[model_name]['auc_roc'] * 100
            ],
            theta=['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC'],
            fill='toself',
            name=model_name
        ))
    
    fig_radar.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        showlegend=True,
        title='Model Performance Radar Chart (All Metrics)',
        hovermode='closest'
    )
    
    st.plotly_chart(fig_radar, use_container_width=True)
    
    st.markdown("---")
    st.markdown("### 🏆 Best Model Recommendations:")
    
    best_accuracy = max(results.keys(), key=lambda x: results[x]['accuracy'])
    best_recall = max(results.keys(), key=lambda x: results[x]['recall'])
    best_f1 = max(results.keys(), key=lambda x: results[x]['f1'])
    best_auc = max(results.keys(), key=lambda x: results[x]['auc_roc'])
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.success(f"🥇 Best Accuracy:\n{best_accuracy}")
        st.metric("Score", f"{results[best_accuracy]['accuracy']:.2%}")
    
    with col2:
        st.warning(f"🏥 Best for Lassa:\n{best_recall}")
        st.metric("Recall", f"{results[best_recall]['recall']:.2%}")
    
    with col3:
        st.info(f"⚖️ Best Balanced:\n{best_f1}")
        st.metric("F1-Score", f"{results[best_f1]['f1']:.2%}")
    
    with col4:
        st.success(f"📊 Best ROC:\n{best_auc}")
        st.metric("AUC-ROC", f"{results[best_auc]['auc_roc']:.2%}")
    
    st.markdown("""
    **Recommendation for Clinical Use:**
    - Use **{best_recall}** (highest recall) to ensure NO CASES ARE MISSED
    - Then confirm with RT-PCR testing
    - This prioritizes SENSITIVITY (catching all cases)
    """.format(best_recall=best_recall))


# ==================== TAB 5: EXPORT ====================
with tab5:
    st.markdown("""
    <span class="section-label">Tab 05 · Reporting</span>
    <h2 class="section-title">Export Results to Excel</h2>
    <p class="section-subtitle">Download a formatted Excel workbook containing the model performance table and metric interpretations — ready to share or stakeholder review.</p>
    """, unsafe_allow_html=True)
    
    if st.button("📥 Download Excel Results", use_container_width=True):
        from openpyxl import Workbook
        from openpyxl.styles import Font, PatternFill, Alignment
        
        wb = Workbook()
        ws = wb.active
        ws.title = "Results"
        
        # Header
        ws['A1'] = "Lassa Fever Detection System - Results"
        ws['A1'].font = Font(bold=True, size=14)
        
        # Results Table
        row = 3
        headers = ['Model', 'Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
        for col, header in enumerate(headers, 1):
            cell = ws.cell(row=row, column=col)
            cell.value = header
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="CCE5FF", end_color="CCE5FF", fill_type="solid")
        
        for model_name, result in results.items():
            row += 1
            ws[f'A{row}'] = model_name
            ws[f'B{row}'] = result['accuracy']
            ws[f'C{row}'] = result['precision']
            ws[f'D{row}'] = result['recall']
            ws[f'E{row}'] = result['f1']
            ws[f'F{row}'] = result['auc_roc']
        
        # Interpretations Sheet
        ws2 = wb.create_sheet("Interpretations")
        ws2['A1'] = "Metric Interpretations"
        ws2['A1'].font = Font(bold=True, size=12)
        
        interpretations = [
            ["Accuracy", "Percentage of correct predictions (both positive and negative)"],
            ["Precision", "Of positive predictions, how many are actually positive (low false alarms)"],
            ["Recall", "Of actual positives, how many did we catch (important for disease detection)"],
            ["F1-Score", "Balance between precision and recall"],
            ["AUC-ROC", "Model's ability to distinguish between classes (0.5=random, 1.0=perfect)"],
        ]
        
        for idx, (metric, interp) in enumerate(interpretations, 3):
            ws2[f'A{idx}'] = metric
            ws2[f'B{idx}'] = interp
        
        output = io.BytesIO()
        wb.save(output)
        output.seek(0)
        
        st.download_button(
            label="📥 Download Excel with Interpretations",
            data=output.getvalue(),
            file_name="lassa_results_with_interpretations.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

# ==================== TAB 6: EXPLAINABILITY (SHAP) ====================
with tab6:
    st.markdown("""
    <span class="section-label">Tab 06 · Model Explainability</span>
    <h2 class="section-title">SHAP Analysis — Why the Model Predicts What It Predicts</h2>
    <p class="section-subtitle">Generate the feature-importance plots required for Paper 1 (and Step 1 of Paper 2). Each plot downloads as PNG. Run multiple steps in sequence to build a cross-step comparison.</p>
    """, unsafe_allow_html=True)

    shap_cfg_cols = st.columns([1, 1])
    with shap_cfg_cols[0]:
        sd_step_label = st.text_input(
            "Step label (used in plot filenames and comparison panel)",
            value="Step 1",
            max_chars=30,
            key="sd_step_label",
            help="Default 'Step 1' — change this if you're running a different configuration you want to compare separately."
        )
    with shap_cfg_cols[1]:
        sd_shap_model = st.selectbox(
            "Model to explain:",
            list(results.keys()),
            key="sd_shap_model",
            help="Tree models (Random Forest, Gradient Boosting) are fastest. SVM uses KernelExplainer and is slower."
        )

    sd_shap_ready = st.checkbox(
        f"Run SHAP analysis for {sd_step_label}",
        value=False,
        help="Tick to compute SHAP. May take 30s–2min depending on model.",
        key="sd_shap_ready"
    )

    if sd_shap_ready:
        render_shap_section(
            model_name=sd_shap_model,
            model=results[sd_shap_model]['model'],
            X_train_scaled=X_train_scaled,
            X_test_scaled=X_test_scaled,
            feature_names=selected_features,
            step_label=sd_step_label
        )

    # Cross-step comparison panel (renders only if 2+ steps recorded)
    render_cross_step_comparison()

st.markdown("""
<div class="app-footer">
    <p>
        <span class="app-footer-brand">LassaShield</span> &nbsp;·&nbsp; Multi-Country Clinical Decision Support &nbsp;·&nbsp; v2.0
    </p>
    <p class="app-footer-disclaimer">
        Built for academic research and public-health surveillance. Always confirm machine-learning predictions with RT-PCR testing and qualified clinical evaluation. Not a substitute for medical diagnosis.
    </p>
</div>
""", unsafe_allow_html=True)
