"""Dataset Explorer page: live verified counts, charts, splits, and real MRI samples."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from components.charts import (
    distribution_chart,
    donut_distribution_chart,
    split_distribution_chart,
)
from components.header import render_header
from config.settings import CLASS_KEYS, CLASS_NAMES, DISPLAY_TO_KEY
from services.dataset import (
    get_sample_image_paths,
    get_split_counts,
    load_sample_image_info,
    scan_dataset_stats,
)


def render() -> None:
    render_header(
        "DATASET EXPLORER",
        "Four-Class 2D Brain MRI Dataset",
        "Live-verified image counts, class distribution, split breakdown, and real "
        "sample MRI slices inspected directly from the read-only local dataset.",
    )

    stats = scan_dataset_stats()
    split_counts = get_split_counts()

    if not stats["available"]:
        st.markdown(
            f'<div class="unavailable-card"><b>Dataset unavailable.</b><br>'
            f'{stats["error"] or "Could not locate dataset folders."}<br>'
            f'Expected path: <code>{stats["root"]}</code></div>',
            unsafe_allow_html=True,
        )
        return

    counts = stats["counts"]
    total = stats["total"]
    extensions_text = ", ".join(
        f"{ext.upper().lstrip('.')} ({cnt:,})"
        for ext, cnt in sorted(stats["extensions"].items())
    )

    # Class-wise KPI cards
    cols = st.columns(len(counts))
    for col, (label, count) in zip(cols, counts.items()):
        with col:
            st.markdown(
                f"""
                <div class="dataset-card">
                  <div class="dataset-label">{label}</div>
                  <div class="dataset-value">{count:,}</div>
                  <div class="dataset-detail">{count / total:.1%} of {total:,} images</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Visual charts
    chart_left, chart_right = st.columns([1.25, 1], gap="large")
    with chart_left:
        st.markdown('<div class="panel-title">Class-Wise Image Counts</div>', unsafe_allow_html=True)
        st.plotly_chart(
            distribution_chart(counts),
            use_container_width=True,
            config={"displayModeBar": False},
        )
    with chart_right:
        st.markdown('<div class="panel-title">Class Share Distribution</div>', unsafe_allow_html=True)
        st.plotly_chart(
            donut_distribution_chart(counts),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Split breakdown from actual CSVs
    if split_counts:
        st.markdown('<div class="panel-title">Verified Train / Validation / Test Split Breakdown</div>', unsafe_allow_html=True)
        st.plotly_chart(
            split_distribution_chart(split_counts),
            use_container_width=True,
            config={"displayModeBar": False},
        )

        split_rows = []
        for split_name, cmap in split_counts.items():
            row = {"Split": split_name}
            row.update(cmap)
            row["Total"] = sum(cmap.values())
            row["Share"] = f"{row['Total'] / total:.1%}" if total else "—"
            split_rows.append(row)
        st.dataframe(pd.DataFrame(split_rows), use_container_width=True, hide_index=True)
        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Dataset metadata & folder tree
    info_left, info_right = st.columns(2, gap="large")
    with info_left:
        st.markdown('<div class="panel-title">Dataset Summary</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="info-card">
              <div><span>Total verified images</span><b>{total:,}</b></div>
              <div><span>Supported classes</span><b>{len(counts)}</b></div>
              <div><span>File formats found</span><b>{extensions_text or 'N/A'}</b></div>
              <div><span>Source mode</span><b>Local read-only folder</b></div>
              <div><span>Modality note</span><b>2D MRI slices (no 3D volumes/masks)</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with info_right:
        st.markdown('<div class="panel-title">Folder Structure</div>', unsafe_allow_html=True)
        st.code(
            """Mars-Shot-X-Dataset--main/
└── Training/
    ├── glioma/
    ├── meningioma/
    ├── notumor/
    └── pituitary/""",
            language="text",
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Real Sample MRI Images
    st.markdown('<div class="panel-title">Sample MRI Images (Live from Dataset)</div>', unsafe_allow_html=True)
    ctrl_left, ctrl_right = st.columns([1.2, 1])
    with ctrl_left:
        selected_view = st.selectbox(
            "Filter by class",
            options=["All Classes", *CLASS_NAMES],
            index=0,
        )
    with ctrl_right:
        samples_per_class = st.slider(
            "Samples per class",
            min_value=1,
            max_value=4,
            value=2 if selected_view == "All Classes" else 4,
        )

    target_classes = list(CLASS_NAMES) if selected_view == "All Classes" else [selected_view]
    for class_name in target_classes:
        class_key = DISPLAY_TO_KEY[class_name]
        sample_paths = get_sample_image_paths(class_key, limit=samples_per_class)
        st.markdown(f"**{class_name}** (`{class_key}/` — {counts.get(class_name, 0):,} images)")
        if not sample_paths:
            st.caption(f"No sample images found for {class_name}.")
            continue
        img_cols = st.columns(len(sample_paths))
        for img_col, path_str in zip(img_cols, sample_paths):
            with img_col:
                img, meta = load_sample_image_info(path_str)
                if img is not None:
                    st.image(img, use_container_width=True)
                    st.caption(
                        f"`{meta['name']}` · {meta['width']}×{meta['height']} · "
                        f"{meta['mode']} · {meta['size_kb']} KB"
                    )
                else:
                    st.warning(f"Could not read `{meta['name']}`: {meta.get('error', '')}")

    st.info(
        "This explorer reads actual 2D JPG files from disk in read-only mode. "
        "It does not modify the dataset or claim to contain 3D MRI volumes or segmentation masks."
    )


if __name__ == "__main__":
    render()
