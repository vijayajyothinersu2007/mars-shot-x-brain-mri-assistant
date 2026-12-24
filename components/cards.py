"""Reusable card and metric components."""

from __future__ import annotations

import streamlit as st


def metric_card(
    label: str,
    value: str,
    detail: str,
    accent: str = "purple",
) -> None:
    """Render a compact metric card."""
    st.markdown(
        f"""
        <div class="metric-card {accent}">
          <div class="metric-label">{label}</div>
          <div class="metric-value">{value}</div>
          <div class="metric-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def status_card(
    title: str,
    status: str,
    detail: str,
    tone: str = "purple",
) -> None:
    """Render a status card."""
    st.markdown(
        f"""
        <div class="status-card {tone}">
          <div class="status-card-title">{title}</div>
          <div class="status-card-value">{status}</div>
          <div class="status-card-detail">{detail}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def feature_card(
    tag: str,
    title: str,
    description: str,
    accent: str = "purple",
) -> None:
    """Render a styled feature highlight card."""
    st.markdown(
        f"""
        <div class="feature-card {accent}">
          <div class="feature-tag">{tag}</div>
          <div class="feature-title">{title}</div>
          <div class="feature-desc">{description}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
