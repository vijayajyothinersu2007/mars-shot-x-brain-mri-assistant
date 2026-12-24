"""Mars Shot X – Brain MRI Assistant (NeuroLens) Streamlit entry point.

Uses Streamlit's official single multipage router (`st.navigation` + `st.Page`)
with all six pages registered explicitly:
  1. App (landing page)
  2. About
  3. Dataset Explorer
  4. Model Evaluation
  5. MRI Analysis
  6. Overview
"""

from __future__ import annotations

import streamlit as st

from components.cards import feature_card, metric_card, status_card
from components.charts import distribution_chart
from components.header import render_header
from components.sidebar import render_sidebar_brand, render_sidebar_status
from config.settings import (
    APP_BRAND,
    APP_FULL_TITLE,
    APP_TITLE,
    CLASS_NAMES,
    MEDICAL_DISCLAIMER,
)
from services.dataset import get_split_counts, scan_dataset_stats
from services.evaluation import load_saved_test_metrics, normalize_saved_metrics
from services.model_loader import get_cached_model
from views import about, dataset_explorer, model_evaluation, mri_analysis, overview


# Registered StreamlitPage instances shared by st.navigation() and st.page_link()
PAGE_ABOUT = st.Page(about.render, title="About", icon=":material/info:", url_path="about")
PAGE_DATASET = st.Page(
    dataset_explorer.render,
    title="Dataset Explorer",
    icon=":material/dataset:",
    url_path="dataset-explorer",
)
PAGE_EVALUATION = st.Page(
    model_evaluation.render,
    title="Model Evaluation",
    icon=":material/analytics:",
    url_path="model-evaluation",
)
PAGE_MRI = st.Page(
    mri_analysis.render,
    title="MRI Analysis",
    icon=":material/biotech:",
    url_path="mri-analysis",
)
PAGE_OVERVIEW = st.Page(
    overview.render,
    title="Overview",
    icon=":material/dashboard:",
    url_path="overview",
)


CSS = """
<style>
:root {
  --bg: #080910;
  --surface: #11121D;
  --surface-alt: #161827;
  --purple: #9B5CFF;
  --cyan: #42E8E0;
  --text: #FFFFFF;
  --muted: #A8AEC7;
  --border: #2A2542;
}
html, body, .stApp {
  font-family: "Inter", "Segoe UI", system-ui, sans-serif;
  color: var(--text);
  background: var(--bg);
}
.stApp {
  background: radial-gradient(circle at 80% 0%, #251142 0%, #080910 38%);
}
/* Keep header interactive so sidebar toggle always works, only hide chrome */
#MainMenu, footer { visibility: hidden; }
header[data-testid="stHeader"] {
  background: transparent;
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0D0E17 0%, #080910 100%);
  border-right: 1px solid #211D35;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
/* Style official st.navigation sidebar links */
[data-testid="stSidebarNav"] {
  padding-top: 0.25rem;
  padding-bottom: 0.5rem;
}
[data-testid="stSidebarNav"] ul {
  gap: 0.25rem;
}
[data-testid="stSidebarNav"] a {
  border-radius: 12px;
  padding: 0.62rem 0.85rem;
  color: var(--muted) !important;
  transition: all 0.18s ease;
  border-left: 2px solid transparent;
}
[data-testid="stSidebarNav"] a:hover {
  background: #161827;
  color: var(--text) !important;
}
[data-testid="stSidebarNav"] a[aria-current="page"] {
  background: linear-gradient(90deg, rgba(155,92,255,.26), rgba(66,232,224,.08));
  color: var(--text) !important;
  border-left: 3px solid var(--cyan);
  font-weight: 700;
}
[data-testid="stSidebarNav"] a span {
  color: inherit !important;
}
.block-container { max-width: 1380px; padding: 1.8rem 2.8rem 4rem; }
.neurolens-brand { display:flex; align-items:center; gap:.85rem; padding:.2rem .25rem .6rem; }
.brand-mark {
  width:44px; height:44px; border-radius:14px; display:grid; place-items:center;
  font-weight:850; font-size:1.25rem; color:#080910; flex-shrink:0;
  background:linear-gradient(135deg,var(--purple),var(--cyan));
  box-shadow:0 0 28px rgba(155,92,255,.36);
}
.brand-eyebrow { font-size:.62rem; letter-spacing:.16em; color:var(--cyan); font-weight:750; }
.brand-title { font-size:1.28rem; font-weight:780; letter-spacing:.01em; line-height:1.15; color:#FFFFFF; }
.brand-subtitle { color:var(--muted); font-size:.72rem; margin-top:.1rem; }
.sidebar-divider { height:1px; background:#29253C; margin:.65rem 0 .85rem; }
.system-card {
  background:#11121D; border:1px solid #2A2542; border-radius:16px;
  padding:1rem; margin-top:.35rem;
}
.system-label { font-size:.65rem; letter-spacing:.14em; color:var(--muted); }
.system-status { font-size:.74rem; font-weight:750; margin-top:.55rem; letter-spacing:.04em; }
.system-status.connected { color:var(--cyan); }
.system-status.disconnected { color:#FF6B81; }
.status-dot {
  display:inline-block; width:8px; height:8px; border-radius:50%;
  margin-right:.5rem; background:currentColor; box-shadow:0 0 10px currentColor;
}
.system-detail { color:var(--muted); font-size:.69rem; margin-top:.45rem; }
.sidebar-footer { color:#7E85A5; font-size:.68rem; padding:.9rem .25rem 0; line-height:1.4; }
.page-header { margin-bottom:1.6rem; }
.eyebrow { color:var(--cyan); letter-spacing:.18em; font-size:.7rem; font-weight:750; margin-bottom:.55rem; }
.page-header h1 { font-size:clamp(2.0rem,3.6vw,3.4rem); line-height:1.05; letter-spacing:-.03em; margin:0; color:#FFFFFF; }
.page-header p { color:var(--muted); max-width:800px; font-size:.98rem; margin-top:.7rem; line-height:1.55; }
.hero-card {
  background: linear-gradient(135deg, rgba(155,92,255,.18) 0%, rgba(17,18,29,.95) 55%, rgba(66,232,224,.10) 100%);
  border: 1px solid #3C2F66;
  border-radius: 22px;
  padding: 2rem 2.2rem;
  margin-bottom: 1.5rem;
  box-shadow: 0 20px 50px rgba(0,0,0,.32);
}
.hero-badge {
  display: inline-block;
  padding: .28rem .75rem;
  border-radius: 999px;
  background: rgba(66,232,224,.14);
  border: 1px solid rgba(66,232,224,.4);
  color: var(--cyan);
  font-size: .68rem;
  font-weight: 750;
  letter-spacing: .14em;
  margin-bottom: .9rem;
}
.hero-title {
  font-size: clamp(2.1rem, 4vw, 3.6rem);
  font-weight: 820;
  letter-spacing: -0.03em;
  line-height: 1.06;
  margin: 0 0 .8rem 0;
  background: linear-gradient(90deg, #FFFFFF 0%, #D9C4FF 55%, #42E8E0 100%);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
}
.hero-subtitle {
  color: #C8CDDF;
  font-size: 1.02rem;
  line-height: 1.65;
  max-width: 780px;
  margin: 0;
}
.section-gap { height:1.35rem; }
.metric-card, .status-card, .dataset-card, .info-card, .summary-card,
.prose-card, .prediction-card, .class-performance, .workflow, .history-row, .feature-card {
  background:linear-gradient(145deg,rgba(22,24,39,.96),rgba(17,18,29,.96));
  border:1px solid var(--border); border-radius:18px;
  box-shadow:0 14px 40px rgba(0,0,0,.22);
}
.metric-card { padding:1.25rem; min-height:126px; position:relative; overflow:hidden; }
.metric-card::before {
  content:""; position:absolute; left:0; top:0; height:3px; width:100%;
  background:linear-gradient(90deg,var(--purple),var(--cyan));
}
.metric-card.cyan::before { background:linear-gradient(90deg,var(--cyan),var(--purple)); }
.metric-label { color:var(--muted); font-size:.67rem; letter-spacing:.12em; text-transform:uppercase; }
.metric-value { font-size:1.95rem; font-weight:780; margin:.5rem 0 .2rem; color:#FFFFFF; }
.metric-detail { color:var(--muted); font-size:.78rem; }
.feature-card { padding:1.3rem; height:100%; min-height:148px; border-top:2px solid var(--purple); }
.feature-card.cyan { border-top-color: var(--cyan); }
.feature-tag { color:var(--cyan); font-size:.64rem; letter-spacing:.14em; font-weight:750; text-transform:uppercase; }
.feature-title { color:#FFFFFF; font-size:1.05rem; font-weight:740; margin:.45rem 0 .45rem; }
.feature-desc { color:#C3C8DC; font-size:.86rem; line-height:1.58; }
.panel-title { font-size:.78rem; letter-spacing:.12em; color:var(--cyan); margin:.4rem 0 .75rem; text-transform:uppercase; font-weight:720; }
.status-card { padding:1.15rem 1.35rem; }
.status-card-title { color:var(--muted); font-size:.68rem; letter-spacing:.12em; }
.status-card-value { color:var(--cyan); font-size:1.2rem; font-weight:780; margin:.45rem 0; }
.status-card.danger .status-card-value { color:#FF6B81; }
.status-card-detail { color:var(--muted); font-size:.78rem; }
.workflow { padding:1.2rem; }
.workflow-step { display:flex; align-items:center; gap:.85rem; }
.workflow-step > span {
  width:34px; height:34px; border-radius:10px; display:grid; place-items:center; flex-shrink:0;
  background:rgba(155,92,255,.18); color:var(--purple); font-size:.72rem; font-weight:780;
  border: 1px solid rgba(155,92,255,.32);
}
.workflow-step b, .workflow-step small { display:block; }
.workflow-step b { font-size:.86rem; color:#FFFFFF; }
.workflow-step small { color:var(--muted); font-size:.75rem; margin-top:.12rem; }
.workflow-line { width:1px; height:18px; background:#3A3459; margin:.28rem 0 .28rem 1.05rem; }
.history-row {
  display:flex; justify-content:space-between; align-items:center;
  padding:.82rem 1.1rem; margin:.45rem 0; color:var(--muted); font-size:.82rem;
}
.history-row b { color:var(--text); }
.empty-state, .unavailable-card {
  background:#11121D; border:1px dashed #3A3454; border-radius:16px;
  padding:1.4rem; color:var(--muted); line-height:1.65;
}
.unavailable-card { border-color:#7A4357; color:#F2CBD5; }
.disclaimer-banner {
  background:linear-gradient(90deg,rgba(155,92,255,.18),rgba(66,232,224,.08));
  border:1px solid #4A3972; border-radius:14px; padding:.85rem 1.15rem;
  color:#EAE4FF; margin-bottom:1.25rem; font-size:.88rem; line-height:1.55;
}
.disclaimer-banner.strong {
  border-color:#8A4D65;
  background:linear-gradient(90deg,rgba(255,107,129,.14),rgba(155,92,255,.12));
}
.prediction-card {
  padding:1.45rem; border-left:4px solid var(--cyan);
  background:linear-gradient(135deg,#17182A,#11121D); border-radius:18px; margin-bottom:.9rem;
}
.prediction-label { color:var(--muted); font-size:.68rem; letter-spacing:.15em; }
.prediction-value { font-size:2.15rem; font-weight:800; margin:.45rem 0; color:#FFFFFF; }
.prediction-confidence { color:var(--cyan); font-size:.88rem; font-weight:650; }
.summary-card, .prose-card { padding:1.25rem; color:#D0D5E6; line-height:1.68; margin-bottom:.9rem; font-size:.92rem; }
.dataset-card { padding:1.15rem; border-top:2px solid var(--purple); }
.dataset-label { color:var(--muted); font-size:.75rem; }
.dataset-value { font-size:1.8rem; font-weight:780; margin:.35rem 0; color:#FFFFFF; }
.dataset-detail { color:var(--cyan); font-size:.74rem; }
.info-card { padding:.2rem 1.15rem; }
.info-card div {
  display:flex; justify-content:space-between; gap:1rem; padding:.85rem 0;
  border-bottom:1px solid #292B3B; font-size:.88rem;
}
.info-card div:last-child { border:none; }
.info-card span { color:var(--muted); }
.info-card b { color:#FFFFFF; text-align:right; }
.class-performance { padding:.95rem 1.05rem; margin:.55rem 0; }
.class-performance > div:first-child { display:flex; justify-content:space-between; color:#FFFFFF; }
.class-performance > div:first-child span { color:var(--muted); font-size:.74rem; }
.performance-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:.4rem; margin-top:.7rem; }
.performance-grid span { color:var(--muted); font-size:.7rem; }
.performance-grid b { color:var(--cyan); display:block; margin-top:.18rem; font-size:.92rem; }
.chip-row { display:flex; flex-wrap:wrap; gap:.45rem; margin-top:.6rem; }
.chip {
  display:inline-block; padding:.28rem .72rem; border-radius:999px;
  background:#1A1C2E; border:1px solid #352E54; color:#D7D0FF; font-size:.76rem; font-weight:600;
}
div[data-testid="stButton"] button, div[data-testid="stDownloadButton"] button {
  border:1px solid rgba(155,92,255,.4); border-radius:12px; min-height:44px;
  background:linear-gradient(90deg,#7A43E8,#9B5CFF);
  color:white; font-weight:700; transition:.2s ease;
}
div[data-testid="stButton"] button:hover, div[data-testid="stDownloadButton"] button:hover {
  box-shadow:0 0 22px rgba(66,232,224,.28); border:1px solid var(--cyan);
}
div[data-testid="stFileUploader"] section {
  background:#11121D; border:1px dashed #4A3972; border-radius:16px;
}
div[data-testid="stTextArea"] textarea {
  background:#11121D; color:#FFFFFF; border:1px solid #2A2542;
}
@media (max-width: 900px) {
  .block-container { padding:1.2rem 1rem 3rem; }
  .hero-card { padding:1.4rem; }
  [data-testid="column"] { width:100% !important; flex:1 1 100% !important; }
}
</style>
"""


def render_app_landing() -> None:
    """Render the default landing page ('App')."""
    model, contract, load_error = get_cached_model()
    dataset_stats = scan_dataset_stats()
    split_counts = get_split_counts()
    test_metrics = normalize_saved_metrics(load_saved_test_metrics())

    st.markdown(
        f"""
        <div class="hero-card">
          <div class="hero-badge">{APP_BRAND} · {APP_TITLE.upper()}</div>
          <h1 class="hero-title">Brain MRI Assistant</h1>
          <p class="hero-subtitle">
            An AI-assisted 2D brain MRI classification and review platform powered by
            a verified MobileNetV2 transfer-learning model. Inspect dataset evidence,
            review held-out model metrics, analyze uploaded MRI scans, and document
            human-led clinical observations in one unified workspace.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        f'<div class="disclaimer-banner">{MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    # Dashboard overview metrics from verified artifacts
    total_images_str = (
        f"{dataset_stats['total']:,}" if dataset_stats["available"] else "Unavailable"
    )
    test_acc_str = f"{test_metrics['accuracy']:.1%}" if test_metrics else "N/A"
    model_str = "Connected" if model is not None else "Offline"
    model_detail = (
        f"Input {contract.input_shape[0]}×{contract.input_shape[1]}×{contract.input_shape[2]}"
        if contract is not None
        else "Model file unavailable"
    )

    cols = st.columns(4)
    kpis = (
        ("DATASET IMAGES", total_images_str, "Verified 2D JPG scans on disk", "purple"),
        ("TARGET CLASSES", str(len(CLASS_NAMES)), " · ".join(CLASS_NAMES), "cyan"),
        ("UNSEEN TEST ACC", test_acc_str, f"{test_metrics['test_samples']} held-out images" if test_metrics else "Run evaluation", "purple"),
        ("MODEL ENGINE", model_str, model_detail, "cyan"),
    )
    for col, (label, val, detail, accent) in zip(cols, kpis):
        with col:
            metric_card(label, val, detail, accent)

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Key Platform Features</div>', unsafe_allow_html=True)
    f1, f2, f3 = st.columns(3)
    with f1:
        feature_card(
            "01 · INFERENCE",
            "Live MRI Analysis",
            "Upload 2D JPG/JPEG MRI slices with strict validation, view MobileNetV2 preprocessing, run real inference, inspect class probabilities, and export JSON reviews.",
            "purple",
        )
    with f2:
        feature_card(
            "02 · EVIDENCE",
            "Dataset Explorer",
            "Browse verified class counts directly from the local dataset, compare train/val/test splits, visualize class balance, and preview real sample MRI scans.",
            "cyan",
        )
    with f3:
        feature_card(
            "03 · TRANSPARENCY",
            "Model Evaluation",
            "Audit the actual Keras architecture, parameter counts, training curves, confusion matrix, classification report, and recalculate held-out test metrics on demand.",
            "purple",
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    left, right = st.columns([1.25, 1])
    with left:
        st.markdown('<div class="panel-title">Verified Dataset Snapshot</div>', unsafe_allow_html=True)
        if dataset_stats["available"]:
            st.plotly_chart(
                distribution_chart(dataset_stats["counts"]),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        else:
            st.markdown(
                f'<div class="unavailable-card">{dataset_stats["error"]}</div>',
                unsafe_allow_html=True,
            )

    with right:
        st.markdown('<div class="panel-title">Workspace Readiness</div>', unsafe_allow_html=True)
        status_card(
            "TRAINED MODEL STATUS",
            "CONNECTED" if model is not None else "NOT CONNECTED",
            "Existing best_model.keras loaded read-only (CPU inference)"
            if model is not None
            else (load_error or "Place best_model.keras in models/"),
            "cyan" if model is not None else "danger",
        )
        st.markdown('<div style="height:.8rem"></div>', unsafe_allow_html=True)
        if split_counts:
            train_n = sum(split_counts.get("Train", {}).values())
            val_n = sum(split_counts.get("Validation", {}).values())
            test_n = sum(split_counts.get("Test (Unseen)", {}).values())
            split_summary = f"Train: {train_n:,} · Val: {val_n:,} · Test: {test_n:,}"
        else:
            split_summary = "Split CSV files not found"
        st.markdown(
            f"""
            <div class="info-card">
              <div><span>Project</span><b>{APP_FULL_TITLE}</b></div>
              <div><span>Backbone</span><b>MobileNetV2 (transfer learning)</b></div>
              <div><span>Splits</span><b>{split_summary}</b></div>
              <div><span>Decision owner</span><b>Human radiologist</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Quick Navigation</div>', unsafe_allow_html=True)
    q1, q2, q3, q4, q5 = st.columns(5)
    with q1:
        st.page_link(PAGE_MRI, label="MRI Analysis", icon=":material/biotech:", use_container_width=True)
    with q2:
        st.page_link(PAGE_DATASET, label="Dataset Explorer", icon=":material/dataset:", use_container_width=True)
    with q3:
        st.page_link(PAGE_EVALUATION, label="Model Evaluation", icon=":material/analytics:", use_container_width=True)
    with q4:
        st.page_link(PAGE_OVERVIEW, label="Overview", icon=":material/dashboard:", use_container_width=True)
    with q5:
        st.page_link(PAGE_ABOUT, label="About", icon=":material/info:", use_container_width=True)


PAGE_APP = st.Page(
    render_app_landing,
    title="App",
    icon=":material/home:",
    default=True,
)


def main() -> None:
    st.set_page_config(
        page_title=APP_FULL_TITLE,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)

    render_sidebar_brand()

    pages = [
        PAGE_APP,
        PAGE_ABOUT,
        PAGE_DATASET,
        PAGE_EVALUATION,
        PAGE_MRI,
        PAGE_OVERVIEW,
    ]

    active_page = st.navigation(pages, position="sidebar")

    model, _contract, load_error = get_cached_model()
    render_sidebar_status(model is not None, load_error)

    active_page.run()


if __name__ == "__main__":
    main()
