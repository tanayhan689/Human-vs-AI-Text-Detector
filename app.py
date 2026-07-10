"""
app.py  —  Human vs AI Text Detector
Streamlit interactive demo for the HumanVsAI-2026 classifier.

Run:
    streamlit run app/app.py
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ── path setup ──────────────────────────────────────────────────────────────
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from preprocessing import build_features_single, FEATURE_NAMES  # noqa
from predict import HumanAIClassifier  # noqa

MODEL_PATH = os.path.join(ROOT, "models", "best_model.pkl")
META_PATH  = os.path.join(ROOT, "models", "model_meta.json")
DATA_PATH  = os.path.join(ROOT, "data",   "HumanVsAI-2026.csv")

# ── page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Human vs AI Detector",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .main-header {
        font-size: 2.4rem; font-weight: 700; margin-bottom: 0.2rem;
        background: linear-gradient(90deg, #2196F3, #FF5722);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .sub-header { color: #666; font-size: 1rem; margin-bottom: 1.5rem; }

    .metric-card {
        background: #f8f9fa; border-radius: 12px; padding: 1rem 1.2rem;
        border-left: 4px solid; margin-bottom: 0.8rem;
    }
    .metric-card.ai    { border-color: #FF5722; }
    .metric-card.human { border-color: #2196F3; }
    .metric-label  { font-size: 0.78rem; color: #888; text-transform: uppercase; letter-spacing: 0.05em; }
    .metric-value  { font-size: 2rem; font-weight: 700; }

    .result-ai    { color: #FF5722; font-size: 2.5rem; font-weight: 800; }
    .result-human { color: #2196F3; font-size: 2.5rem; font-weight: 800; }

    .feature-badge {
        display: inline-block; padding: 2px 10px; border-radius: 20px;
        font-size: 0.8rem; font-weight: 600; margin: 2px;
    }
    .badge-high { background:#FFEBEE; color:#C62828; }
    .badge-low  { background:#E3F2FD; color:#1565C0; }

    div[data-testid="stTextArea"] textarea { font-size: 0.95rem; }
    .stButton > button {
        background: linear-gradient(90deg,#2196F3,#1565C0);
        color: white; border: none; border-radius: 8px;
        padding: 0.6rem 2rem; font-weight: 600; font-size: 1rem;
        cursor: pointer; transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }
</style>
""", unsafe_allow_html=True)


# ── cached resources ─────────────────────────────────────────────────────────

@st.cache_resource
def load_classifier():
    return HumanAIClassifier(MODEL_PATH, META_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_meta():
    with open(META_PATH) as f:
        return json.load(f)


# ── sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⚙️ Settings")
    st.markdown("---")

    complexity = st.slider(
        "Complexity Score", 0.0, 1.0, 0.5, 0.01,
        help="Estimated linguistic complexity of the text.",
    )
    grammar_errors = st.slider("Grammar Errors", 0, 10, 0)
    sentence_len   = st.slider("Sentence Length (words)", 1, 30, 10)

    st.markdown("---")
    st.markdown("### 📊 Dataset Info")
    try:
        meta = load_meta()
        st.markdown(f"- **Model:** `{meta['best_model']}`")
        st.markdown(f"- **Accuracy:** `{meta['accuracy']:.1%}`")
        st.markdown(f"- **ROC AUC:** `{meta['roc_auc']:.4f}`")
        st.markdown(f"- **Samples:** `{meta['n_samples']:,}`")
        st.markdown(f"- **Features:** `{meta['n_features']}`")
    except FileNotFoundError:
        st.warning("Model not trained yet. Run `python src/train.py` first.")

    st.markdown("---")
    st.markdown("### 🔗 Links")
    st.markdown("[GitHub](https://github.com) · [Dataset](data/HumanVsAI-2026.csv)")


# ── main layout ───────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(["🔍 Detector", "📊 Dataset EDA", "📈 Model Performance"])


# ============================================================
# TAB 1 — Detector
# ============================================================
with tab1:
    st.markdown('<div class="main-header">Human vs AI Text Detector</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Paste any text below to classify it as Human-written or AI-generated.</div>',
        unsafe_allow_html=True,
    )

    col_input, col_output = st.columns([1.2, 1])

    with col_input:
        sample_texts = {
            "— Select a sample —": "",
            "Human sample (informal)":
                "honestly i dont like machine learning but its important i guess",
            "AI sample (formal)":
                "Machine learning models are widely used in studying for automation.",
            "Your own text": "",
        }
        sample_choice = st.selectbox("Quick samples", list(sample_texts.keys()))
        prefill = sample_texts[sample_choice] if sample_choice != "Your own text" else ""

        user_text = st.text_area(
            "Text to classify",
            value=prefill,
            height=160,
            placeholder="Type or paste text here…",
            label_visibility="collapsed",
        )

        predict_btn = st.button("Classify →", use_container_width=True)

    with col_output:
        if predict_btn and user_text.strip():
            try:
                clf    = load_classifier()
                result = clf.predict(
                    text=user_text,
                    complexity_score=complexity,
                    grammar_errors_count=grammar_errors,
                    sentence_length=sentence_len,
                )
                label  = result["label"]
                ai_p   = result["ai_prob"]
                hum_p  = result["human_prob"]
                conf   = result["confidence"]

                # ── verdict ──────────────────────────────────────────────
                icon  = "🤖" if label == "AI" else "👤"
                cls   = "result-ai" if label == "AI" else "result-human"
                st.markdown(
                    f'<div class="{cls}">{icon} {label}</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(f"**Confidence:** {conf:.1%}")

                # ── gauge chart ──────────────────────────────────────────
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=ai_p * 100,
                    title={"text": "AI Probability (%)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar":  {"color": "#FF5722" if ai_p > 0.5 else "#2196F3"},
                        "steps": [
                            {"range": [0,  50], "color": "#E3F2FD"},
                            {"range": [50, 100], "color": "#FFEBEE"},
                        ],
                        "threshold": {
                            "line":  {"color": "black", "width": 3},
                            "value": 50,
                        },
                    },
                    number={"suffix": "%", "font": {"size": 28}},
                ))
                fig_gauge.update_layout(height=220, margin=dict(t=40, b=20, l=20, r=20))
                st.plotly_chart(fig_gauge, use_container_width=True)

                # ── feature breakdown ────────────────────────────────────
                with st.expander("🔎 Feature Breakdown"):
                    feats = result["features"]
                    rows  = []
                    for k, v in feats.items():
                        rows.append({"Feature": k.replace("_", " ").title(), "Value": round(v, 4)})
                    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

            except FileNotFoundError:
                st.error("Model not found. Please run `python src/train.py` first.")

        elif predict_btn:
            st.warning("Please enter some text to classify.")
        else:
            st.info("👈 Enter text and click **Classify →**")


# ============================================================
# TAB 2 — EDA
# ============================================================
with tab2:
    st.header("📊 Dataset Exploration")

    try:
        df = load_dataset()

        # ── overview metrics ─────────────────────────────────────────────
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Samples",   f"{len(df):,}")
        c2.metric("AI Samples",      f"{(df['label']=='AI').sum():,}")
        c3.metric("Human Samples",   f"{(df['label']=='Human').sum():,}")
        c4.metric("Unique Sources",  df['source'].nunique())

        st.markdown("---")

        # ── row 1: distribution + source breakdown ────────────────────────
        r1c1, r1c2 = st.columns(2)

        with r1c1:
            counts = df["label"].value_counts().reset_index()
            counts.columns = ["label", "count"]
            fig = px.bar(
                counts, x="label", y="count",
                color="label", color_discrete_map={"Human": "#2196F3", "AI": "#FF5722"},
                title="Class Distribution", text_auto=True,
            )
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)

        with r1c2:
            src = df.groupby(["source", "label"]).size().reset_index(name="count")
            fig = px.bar(
                src, x="source", y="count", color="label",
                color_discrete_map={"Human": "#2196F3", "AI": "#FF5722"},
                barmode="group", title="Source × Label",
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        # ── row 2: complexity histogram + sentence length box ─────────────
        r2c1, r2c2 = st.columns(2)

        with r2c1:
            fig = px.histogram(
                df, x="complexity_score", color="label",
                color_discrete_map={"Human": "#2196F3", "AI": "#FF5722"},
                nbins=40, barmode="overlay", opacity=0.7,
                title="Complexity Score Distribution",
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with r2c2:
            fig = px.box(
                df, x="label", y="sentence_length", color="label",
                color_discrete_map={"Human": "#2196F3", "AI": "#FF5722"},
                title="Sentence Length by Class",
            )
            fig.update_layout(showlegend=False, height=350)
            st.plotly_chart(fig, use_container_width=True)

        # ── scatter: complexity vs grammar errors ─────────────────────────
        st.markdown("#### Complexity vs Grammar Errors")
        fig = px.scatter(
            df.sample(min(1500, len(df)), random_state=42),
            x="complexity_score", y="grammar_errors_count",
            color="label", opacity=0.5,
            color_discrete_map={"Human": "#2196F3", "AI": "#FF5722"},
            hover_data=["source", "text"],
            title="Complexity Score vs Grammar Errors (random 1500 samples)",
        )
        fig.update_layout(height=420)
        st.plotly_chart(fig, use_container_width=True)

        # ── raw data table ────────────────────────────────────────────────
        with st.expander("📄 Raw Data Sample (first 100 rows)"):
            st.dataframe(df.head(100), use_container_width=True)

    except FileNotFoundError:
        st.error("Dataset not found at data/HumanVsAI-2026.csv")


# ============================================================
# TAB 3 — Model Performance
# ============================================================
with tab3:
    st.header("📈 Model Performance")

    ASSETS = os.path.join(ROOT, "assets")

    img_files = {
        "Model Comparison":      "model_comparison.png",
        "Confusion Matrix":      "confusion_matrix.png",
        "ROC Curves":            "roc_curves.png",
        "Feature Importance":    "feature_importance.png",
        "PCA Projection":        "pca_scatter.png",
        "Feature Boxplots":      "feature_boxplots.png",
        "Correlation Heatmap":   "correlation_heatmap.png",
    }

    available = {k: os.path.join(ASSETS, v)
                 for k, v in img_files.items()
                 if os.path.exists(os.path.join(ASSETS, v))}

    if not available:
        st.warning(
            "No evaluation plots found. Run the following commands first:\n\n"
            "```bash\npython src/eda.py\npython src/train.py\n```"
        )
    else:
        keys = list(available.keys())
        # Display in pairs
        for i in range(0, len(keys), 2):
            cols = st.columns(2)
            for j, key in enumerate(keys[i:i+2]):
                with cols[j]:
                    st.markdown(f"**{key}**")
                    st.image(available[key], use_column_width=True)
