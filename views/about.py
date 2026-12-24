"""About page: project description, objectives, tech stack, methodology, classes, and disclaimer."""

from __future__ import annotations

import platform
import sys

import numpy as np
import pandas as pd
import plotly
import sklearn
import streamlit as st
import tensorflow as tf
from PIL import Image as PILImage

from components.cards import feature_card
from components.header import render_header
from config.settings import (
    APP_FULL_TITLE,
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    MEDICAL_DISCLAIMER,
)


def render() -> None:
    render_header(
        "ABOUT & SAFETY",
        f"About {APP_FULL_TITLE}",
        "Project description, research objectives, technology stack, working methodology, "
        "supported classification categories, and safety boundaries.",
    )

    st.markdown(
        f'<div class="disclaimer-banner strong"><b>Medical Disclaimer:</b> {MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    # Description & Objectives
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown('<div class="panel-title">Project Description</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="prose-card">
              <b>Mars Shot X – Brain MRI Assistant (NeuroLens)</b> is an educational AI
              research prototype built to support transparent review of 2D brain MRI slices.
              It integrates a verified MobileNetV2 transfer-learning classifier inside a
              modern Streamlit dashboard so users can inspect the underlying dataset,
              evaluate real held-out model metrics, test new 2D JPG scans, and record
              human-in-the-loop review notes.
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown('<div class="panel-title">Core Objectives</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="prose-card">
              • Provide a clean, reproducible interface for four-class 2D brain MRI review.<br>
              • Ground every displayed metric and chart in actual project data and saved reports.<br>
              • Expose model architecture, preprocessing steps, and probability scores transparently.<br>
              • Enforce strict upload validation and preserve read-only dataset/model integrity.<br>
              • Reinforce radiologist-led decision-making with explicit disclaimers and JSON export.
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Working Methodology</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="workflow">
          <div class="workflow-step"><span>01</span><div><b>Data Curation & Stratified Splits</b><small>5,712 2D JPG images organized into 4 classes and split 70% / 15% / 15% (train / validation / unseen test) with zero overlap.</small></div></div>
          <div class="workflow-line"></div>
          <div class="workflow-step"><span>02</span><div><b>Image Validation & Preprocessing</b><small>Verify JPG/JPEG format, size (&le;10 MB), dimensions (&le;4096&times;4096), single frame, convert to RGB, bilinear resize to 160&times;160, and apply MobileNetV2 preprocessing ([-1, 1]).</small></div></div>
          <div class="workflow-line"></div>
          <div class="workflow-step"><span>03</span><div><b>Transfer Learning Classification</b><small>Pretrained ImageNet MobileNetV2 feature extractor with GlobalAveragePooling2D, Dropout (0.2), and 4-unit Softmax output head saved at models/best_model.keras.</small></div></div>
          <div class="workflow-line"></div>
          <div class="workflow-step"><span>04</span><div><b>Evaluation & Audit Verification</b><small>Compute accuracy, weighted/macro F1, precision, recall, per-class report, and confusion matrix on the unseen test split (test_unseen.csv).</small></div></div>
          <div class="workflow-line"></div>
          <div class="workflow-step"><span>05</span><div><b>Human-in-the-Loop Review</b><small>Display class probability scores, AI review summary, reviewer status, notes, and downloadable JSON audit record. A clinician always decides.</small></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Classification Categories</div>', unsafe_allow_html=True)
    c_cols = st.columns(4)
    accents = ("purple", "cyan", "purple", "cyan")
    for idx, (col, name, accent) in enumerate(zip(c_cols, CLASS_NAMES, accents)):
        with col:
            feature_card(
                f"CLASS {idx}",
                name,
                CLASS_DESCRIPTIONS[name],
                accent,
            )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    t_left, t_right = st.columns(2, gap="large")
    with t_left:
        st.markdown('<div class="panel-title">Technologies Used</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="info-card">
              <div><span>Python</span><b>{platform.python_version()} ({sys.implementation.name})</b></div>
              <div><span>Web Dashboard</span><b>Streamlit {st.__version__}</b></div>
              <div><span>Deep Learning</span><b>TensorFlow / Keras {tf.__version__}</b></div>
              <div><span>Numerical & Data</span><b>NumPy {np.__version__} · Pandas {pd.__version__}</b></div>
              <div><span>Image Processing</span><b>Pillow {PILImage.__version__}</b></div>
              <div><span>ML Metrics</span><b>scikit-learn {sklearn.__version__}</b></div>
              <div><span>Visualization</span><b>Plotly {plotly.__version__}</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with t_right:
        st.markdown('<div class="panel-title">Model Limitations & Safety</div>', unsafe_allow_html=True)
        st.markdown(
            """
            <div class="prose-card">
              • Trained exclusively on 2D JPG images from a single curated dataset — does not
              process 3D DICOM/NIfTI volumes or perform tumor segmentation.<br>
              • May not generalize across different MRI scanners, sequences, hospitals, or
              patient demographics.<br>
              • Softmax probabilities represent uncalibrated model scores, not clinical certainty.<br>
              • Does not provide treatment, medication, or diagnostic recommendations.<br>
              • Uploaded images remain in memory during the session and are not written to disk.
            </div>
            """,
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    render()
