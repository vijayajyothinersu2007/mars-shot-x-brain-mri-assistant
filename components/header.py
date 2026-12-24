"""Page header components."""

from __future__ import annotations

import streamlit as st


def render_header(
    eyebrow: str,
    title: str,
    subtitle: str,
) -> None:
    """Render a consistent premium page header."""
    st.markdown(
        f"""
        <div class="page-header">
          <div class="eyebrow">{eyebrow}</div>
          <h1>{title}</h1>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
