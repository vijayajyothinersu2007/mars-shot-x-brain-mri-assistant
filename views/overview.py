"""Overview page: complete project overview, workflow, dataset/model summary, classification process, and features."""

from __future__ import annotations

import streamlit as st

from components.cards import feature_card, metric_card, status_card
from components.charts import distribution_chart
from components.header import render_header
from config.settings import APP_FULL_TITLE, CLASS_NAMES, MEDICAL_DISCLAIMER
from services.dataset import get_split_counts, scan_dataset_stats
from services.evaluation import load_saved_test_metrics, normalize_saved_metrics
from services.model_loader import get_cached_model, get_model_architecture_summary


def render() -> None:
    render_header(
        "PROJECT OVERVIEW",
        "Complete System Blueprint",
        f"End-to-end overview of {APP_FULL_TITLE}: workflow architecture, verified dataset "
        "summary, trained model summary, classification process, and key capabilities.",
    )

    model, contract, load_error = get_cached_model()
    dataset_stats = scan_dataset_stats()
    split_counts = get_split_counts()
    test_metrics = normalize_saved_metrics(load_saved_test_metrics())

    # Top KPI row
    total_images_str = f"{dataset_stats['total']:,}" if dataset_stats["available"] else "Unavailable"
    acc_str = f"{test_metrics['accuracy']:.1%}" if test_metrics else "N/A"
    f1_str = f"{test_metrics['macro_f1']:.1%}" if test_metrics else "N/A"

    cols = st.columns(4)
    values = (
        ("TOTAL DATASET", total_images_str, "Verified 2D JPG scans", "purple"),
        ("TARGET CLASSES", str(len(CLASS_NAMES)), " · ".join(CLASS_NAMES), "cyan"),
        ("TEST ACCURACY", acc_str, f"{test_metrics['test_samples']} unseen images" if test_metrics else "No report", "purple"),
        ("MACRO F1-SCORE", f1_str, "Balanced across 4 classes", "cyan"),
    )
    for column, (label, value, detail, accent) in zip(cols, values):
        with column:
            metric_card(label, value, detail, accent)

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Complete Project Overview & System Workflow
    ov_left, ov_right = st.columns([1.2, 1], gap="large")
    with ov_left:
        st.markdown('<div class="panel-title">Dataset Summary</div>', unsafe_allow_html=True)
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

        if split_counts:
            t_n = sum(split_counts.get("Train", {}).values())
            v_n = sum(split_counts.get("Validation", {}).values())
            te_n = sum(split_counts.get("Test (Unseen)", {}).values())
            st.markdown(
                f"""
                <div class="info-card">
                  <div><span>Training split (70%)</span><b>{t_n:,} images</b></div>
                  <div><span>Validation split (15%)</span><b>{v_n:,} images</b></div>
                  <div><span>Unseen test split (15%)</span><b>{te_n:,} images</b></div>
                  <div><span>Data integrity</span><b>Stratified · Zero overlap</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with ov_right:
        st.markdown('<div class="panel-title">System Workflow</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="workflow">
              <div class="workflow-step"><span>01</span><div><b>Image Intake</b><small>Upload single-frame 2D JPG/JPEG (&le;10 MB)</small></div></div>
              <div class="workflow-line"></div>
              <div class="workflow-step"><span>02</span><div><b>Validation & Preprocessing</b><small>RGB conversion, bilinear 160&times;160 resize, [-1, 1] scaling</small></div></div>
              <div class="workflow-line"></div>
              <div class="workflow-step"><span>03</span><div><b>MobileNetV2 Feature Extraction</b><small>Transfer-learning backbone with global average pooling</small></div></div>
              <div class="workflow-line"></div>
              <div class="workflow-step"><span>04</span><div><b>Softmax Classification</b><small>Outputs 4 calibrated-shape scores summing to 100%</small></div></div>
              <div class="workflow-line"></div>
              <div class="workflow-step"><span>05</span><div><b>Evidence Display & Export</b><small>Charts, confidence, review status &amp; JSON record</small></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Model Summary & Classification Process
    m_left, m_right = st.columns(2, gap="large")
    with m_left:
        st.markdown('<div class="panel-title">Model Summary</div>', unsafe_allow_html=True)
        status_card(
            "MODEL STATUS",
            "CONNECTED" if model is not None else "NOT CONNECTED",
            "Local Keras checkpoint · Read-only CPU inference"
            if model is not None
            else (load_error or "Place best_model.keras in models/"),
            "cyan" if model is not None else "danger",
        )
        st.markdown('<div style="height:.7rem"></div>', unsafe_allow_html=True)
        if model is not None and contract is not None:
            arch = get_model_architecture_summary(model, contract)
            st.markdown(
                f"""
                <div class="info-card">
                  <div><span>Architecture</span><b>{arch['backbone']}</b></div>
                  <div><span>Total parameters</span><b>{arch['total_params']:,}</b></div>
                  <div><span>Input shape</span><b>{arch['input_shape']}</b></div>
                  <div><span>Output shape</span><b>{arch['output_shape']} ({arch['output_activation']})</b></div>
                  <div><span>Class mapping</span><b>0=Glioma · 1=Meningioma · 2=No Tumor · 3=Pituitary</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.info("Model architecture details will display automatically when the checkpoint is available.")

    with m_right:
        st.markdown('<div class="panel-title">Classification Process</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="prose-card">
              <b>1. Input normalization:</b> Every uploaded MRI slice is decoded to 3-channel RGB,
              resized to 160&times;160 pixels via bilinear interpolation, and scaled using
              <code>mobilenet_v2.preprocess_input</code> to match training.<br><br>
              <b>2. Forward inference:</b> The existing frozen MobileNetV2 backbone extracts
              compact spatial features <code>(5×5×1280)</code>, pooled into a 1,280-D vector, passed through
              Dropout (0.2), and scored by a 4-unit Softmax Dense layer.<br><br>
              <b>3. Prediction mapping:</b> The argmax index maps through
              <code>class_indices.json</code> to Glioma (0), Meningioma (1), No Tumor (2), or
              Pituitary (3). Abnormal flag is <code>0</code> for No Tumor and <code>1</code> for tumor classes.<br><br>
              <b>4. Human review:</b> Results are always presented as decision-support signals
              requiring radiologist verification.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Main project features
    st.markdown('<div class="panel-title">Main Project Features</div>', unsafe_allow_html=True)
    pf1, pf2, pf3 = st.columns(3)
    with pf1:
        feature_card("MULTIPAGE", "Unified Navigation", "Single st.navigation() router connecting all six pages seamlessly with zero blank screens.", "purple")
    with pf2:
        feature_card("GROUNDED", "Real Metrics & Samples", "Dataset counts, sample MRI images, architecture summary, and test reports are loaded from actual artifacts.", "cyan")
    with pf3:
        feature_card("SAFE BY DESIGN", "Validation & Audit Trail", "Strict upload validation, read-only model/data handling, medical disclaimers, and JSON review export.", "purple")

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Recent Session Analysis History</div>', unsafe_allow_html=True)
    history = st.session_state.get("analysis_history", [])
    if history:
        for item in history[-5:][::-1]:
            st.markdown(
                f"""
                <div class="history-row">
                  <span>{item["timestamp"]} · {item.get("file_name", "image.jpg")}</span>
                  <b>{item["predicted_label"]}</b>
                  <span>{item["confidence"]:.1%} confidence</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            '<div class="empty-state">No analysis history yet in this session. '
            'Open <b>MRI Analysis</b> to classify a 2D brain MRI image.</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="disclaimer-banner">{MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    render()
