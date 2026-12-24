"""Mars Shot X – NeuroLens sidebar branding and system status chrome.

Note: Page navigation is handled exclusively by `st.navigation()` in `app.py`
to avoid duplicate navigation systems.
"""

from __future__ import annotations

import streamlit as st

from config.settings import APP_BRAND, APP_SUBTITLE, APP_TITLE


def render_sidebar_brand() -> None:
    """Render branded Mars Shot X header inside the sidebar."""
    with st.sidebar:
        st.markdown(
            f"""
            <div class="neurolens-brand">
              <div class="brand-mark">M</div>
              <div>
                <div class="brand-eyebrow">{APP_BRAND}</div>
                <div class="brand-title">{APP_TITLE}</div>
                <div class="brand-subtitle">{APP_SUBTITLE}</div>
              </div>
            </div>
            <div class="sidebar-divider"></div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar_status(
    model_available: bool,
    load_error: str | None = None,
) -> None:
    """Render the system status card and disclaimer footer inside the sidebar."""
    status = "MODEL CONNECTED" if model_available else "MODEL NOT CONNECTED"
    status_class = "connected" if model_available else "disconnected"
    detail = (
        "MobileNetV2 · 160×160 · CPU"
        if model_available
        else "Check models/best_model.keras"
    )
    with st.sidebar:
        st.markdown('<div class="sidebar-divider"></div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="system-card">
              <div class="system-label">SYSTEM STATUS</div>
              <div class="system-status {status_class}">
                <span class="status-dot"></span>{status}
              </div>
              <div class="system-detail">{detail}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not model_available and load_error:
            st.caption(f"Load issue: {load_error[:140]}")
        st.markdown(
            '<div class="sidebar-footer">Educational AI research prototype · Not for diagnosis</div>',
            unsafe_allow_html=True,
        )
