"""MRI Analysis page: upload, validate, preprocess, infer, flag slices, summarize & export."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime

import pandas as pd
import streamlit as st

from components.charts import probability_chart
from components.header import render_header
from config.settings import CLASS_DESCRIPTIONS, MEDICAL_DISCLAIMER
from services.image_processor import (
    build_preprocessing_details,
    preprocess_image,
    validate_upload,
)
from services.model_loader import get_cached_model
from services.prediction import predict_image


def _render_flag_group(title: str, items: list[dict], badge_color: str) -> None:
    """Render a Flagged or Unflagged slice list with transparent classification rationale."""
    st.markdown(f'<div class="panel-title">{title} ({len(items)})</div>', unsafe_allow_html=True)
    if not items:
        st.caption("None in the current analyzed batch.")
        return
    for item in items:
        st.markdown(
            f"""
            <div class="info-card" style="margin-bottom:.6rem; border-left:3px solid {badge_color};">
              <div><span>Slice / Image ID</span><b>{item['file_name']}</b></div>
              <div><span>Predicted Class</span><b>{item['predicted_label']}</b></div>
              <div><span>Prediction Confidence</span><b>{item['confidence']:.2%}</b></div>
              <div><span>Flag Status</span><b style="color:{badge_color}">{item['flag_status']}</b></div>
              <div><span>Flagging Basis</span><span>{item['flag_reason']}</span></div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render() -> None:
    render_header(
        "MRI ANALYSIS",
        "Image-to-Evidence MRI Review",
        "Upload 2D JPG/JPEG brain MRI slice(s), inspect MobileNetV2 preprocessing, "
        "run the existing trained model, flag potentially abnormal slices, and document a radiologist review.",
    )
    st.markdown(
        f'<div class="disclaimer-banner">{MEDICAL_DISCLAIMER}</div>',
        unsafe_allow_html=True,
    )

    model, contract, load_error = get_cached_model()
    if model is None or contract is None:
        st.markdown(
            f'<div class="unavailable-card"><b>Model not connected.</b><br>'
            f'No prediction can be generated. Verify <code>models/best_model.keras</code> '
            f'and <code>models/class_indices.json</code>.<br>'
            f'Details: {load_error or "Unknown load error"}</div>',
            unsafe_allow_html=True,
        )
        return

    left, right = st.columns([1, 1.18], gap="large")

    valid_uploads: list[dict] = []

    with left:
        st.markdown('<div class="panel-title">1 · Image Upload & Preview</div>', unsafe_allow_html=True)
        uploaded_files = st.file_uploader(
            "Upload 2D JPG/JPEG brain MRI image(s)",
            type=["jpg", "jpeg"],
            accept_multiple_files=True,
            help="Maximum 10 MB, 4096×4096 pixels, single-frame JPG/JPEG only.",
        )

        if uploaded_files:
            for uploaded in uploaded_files:
                try:
                    image, dimensions, raw_bytes = validate_upload(uploaded)
                    file_id = hashlib.sha256(raw_bytes).hexdigest()[:16]
                    valid_uploads.append(
                        {
                            "file_id": file_id,
                            "file_name": getattr(uploaded, "name", "uploaded.jpg"),
                            "image": image,
                            "dimensions": dimensions,
                            "raw_bytes": raw_bytes,
                        }
                    )
                except ValueError as exc:
                    st.error(f"Invalid image upload ({getattr(uploaded, 'name', 'file')}): {exc}")
                except Exception as exc:
                    st.error(f"Unexpected error reading image ({getattr(uploaded, 'name', 'file')}): {exc}")

        if valid_uploads:
            primary = valid_uploads[0]
            st.image(
                primary["image"],
                caption=f"Uploaded: {primary['file_name']}"
                + (f" (+{len(valid_uploads) - 1} more)" if len(valid_uploads) > 1 else ""),
                use_container_width=True,
            )
            st.caption(
                f"Validated 2D JPG · {primary['dimensions'][0]} × {primary['dimensions'][1]} px · "
                f"{len(primary['raw_bytes']) / 1024:.1f} KB"
            )

        run_clicked = st.button(
            "Run MRI Classification",
            type="primary",
            use_container_width=True,
            disabled=len(valid_uploads) == 0,
        )

        if valid_uploads:
            primary = valid_uploads[0]
            st.markdown('<div style="height:.75rem"></div>', unsafe_allow_html=True)
            with st.expander("2 · Image Preprocessing Details", expanded=False):
                tensor_preview = st.session_state.get("last_tensor_meta")
                resized_preview, prep_details = build_preprocessing_details(
                    primary["image"], primary["dimensions"], contract.input_shape
                )
                if tensor_preview and tensor_preview.get("file_id") == primary["file_id"]:
                    prep_details["Tensor range"] = tensor_preview["range"]
                p_img_col, p_meta_col = st.columns([0.85, 1.15])
                with p_img_col:
                    st.image(
                        resized_preview,
                        caption=f"Model input ({contract.input_shape[0]}×{contract.input_shape[1]})",
                        use_container_width=True,
                    )
                with p_meta_col:
                    rows_html = "".join(
                        f"<div><span>{k}</span><b>{v}</b></div>"
                        for k, v in prep_details.items()
                    )
                    st.markdown(f'<div class="info-card">{rows_html}</div>', unsafe_allow_html=True)

    current_ids = [item["file_id"] for item in valid_uploads]
    if not current_ids:
        st.session_state.pop("active_prediction", None)
        st.session_state.pop("batch_predictions", None)
        st.session_state.pop("last_tensor_meta", None)
    elif (
        st.session_state.get("active_prediction", {}).get("file_id") not in current_ids
        and not run_clicked
    ):
        st.session_state.pop("active_prediction", None)
        st.session_state.pop("batch_predictions", None)

    if run_clicked and valid_uploads:
        try:
            batch_results: list[dict] = []
            with st.spinner("Preprocessing and running local MobileNetV2 inference..."):
                for item in valid_uploads:
                    tensor = preprocess_image(item["raw_bytes"], contract.input_shape)
                    arr = tensor.numpy()
                    tensor_range = f"[{float(arr.min()):.3f}, {float(arr.max()):.3f}]"
                    result = predict_image(
                        model,
                        tensor,
                        contract.class_indices,
                        image_id=item["file_name"],
                    )
                    timestamp = datetime.now().isoformat(timespec="seconds")
                    pred_record = {
                        "file_id": item["file_id"],
                        "file_name": item["file_name"],
                        "timestamp": timestamp,
                        "dimensions": list(item["dimensions"]),
                        "tensor_range": tensor_range,
                        "predicted_label": result.predicted_label,
                        "confidence": result.confidence,
                        "probabilities": result.probabilities,
                        "abnormal_flag": result.abnormal_flag,
                        "flag_status": result.flag_status,
                        "flag_reason": result.flag_reason,
                        "summary": result.summary,
                    }
                    batch_results.append(pred_record)
                    history = st.session_state.setdefault("analysis_history", [])
                    history.append(
                        {
                            "timestamp": timestamp,
                            "file_name": item["file_name"],
                            "predicted_label": result.predicted_label,
                            "confidence": result.confidence,
                            "flag_status": result.flag_status,
                        }
                    )

            st.session_state["batch_predictions"] = batch_results
            st.session_state["last_tensor_meta"] = {
                "file_id": batch_results[0]["file_id"],
                "range": batch_results[0]["tensor_range"],
            }
            st.session_state["active_prediction"] = batch_results[0]
        except Exception as exc:
            st.error(f"Inference failed: {exc}")

    with right:
        st.markdown('<div class="panel-title">3 · Model Prediction & Evidence</div>', unsafe_allow_html=True)
        batch_preds = st.session_state.get("batch_predictions") or []
        if len(batch_preds) > 1:
            selected_name = st.selectbox(
                "Select slice to inspect in detail",
                options=[p["file_name"] for p in batch_preds],
            )
            for p in batch_preds:
                if p["file_name"] == selected_name:
                    st.session_state["active_prediction"] = p
                    break

        pred = st.session_state.get("active_prediction")
        if not pred:
            st.markdown(
                '<div class="empty-state">Upload valid 2D JPG/JPEG MRI image(s) on the left '
                'and click <b>Run MRI Classification</b> to view predicted class, confidence, '
                'abnormal slice flag status, probability distribution, and review export options.</div>',
                unsafe_allow_html=True,
            )
            return

        flag_badge_color = "#FF6B81" if pred["abnormal_flag"] == 1 else "#42E8E0"
        st.markdown(
            f"""
            <div class="prediction-card">
              <div class="prediction-label">AI-GENERATED EXPERIMENTAL PREDICTION · REQUIRES PROFESSIONAL REVIEW</div>
              <div class="prediction-value">{pred["predicted_label"]}</div>
              <div class="prediction-confidence">
                {pred["confidence"]:.2%} model confidence ·
                <span style="color:{flag_badge_color}"><b>{pred["flag_status"]}</b></span> ·
                File: {pred["file_name"]}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Probability chart
        st.plotly_chart(
            probability_chart(pred["probabilities"]),
            use_container_width=True,
            config={"displayModeBar": False},
        )

        # Ranked class probability table
        st.markdown('<div class="panel-title">Class Probability Scores</div>', unsafe_allow_html=True)
        sorted_probs = sorted(
            pred["probabilities"].items(), key=lambda kv: kv[1], reverse=True
        )
        prob_df = pd.DataFrame(
            [
                {
                    "Rank": rank,
                    "Category": label,
                    "Probability": f"{score:.4f}",
                    "Percentage": f"{score:.2%}",
                }
                for rank, (label, score) in enumerate(sorted_probs, start=1)
            ]
        )
        st.dataframe(prob_df, use_container_width=True, hide_index=True)

        # Structured Radiologist Summary
        st.markdown('<div class="panel-title">Short Radiologist Summary</div>', unsafe_allow_html=True)
        category_note = CLASS_DESCRIPTIONS.get(pred["predicted_label"], "")
        radiologist_recommendation = (
            "Consult a qualified radiologist for professional evaluation and final clinical decision."
        )
        st.markdown(
            f'<div class="summary-card">{pred["summary"]}<br><br>'
            f'<span style="color:#A8AEC7"><b>Category reference:</b> {category_note}</span><br><br>'
            f'<span style="color:#42E8E0"><b>Recommendation:</b> {radiologist_recommendation}</span></div>',
            unsafe_allow_html=True,
        )

        # Radiologist review controls
        st.markdown('<div class="panel-title">Radiologist Review & Export</div>', unsafe_allow_html=True)
        review_status = st.radio(
            "Review status",
            ("Pending review", "Reviewed - agrees", "Reviewed - differs"),
            horizontal=True,
            key=f"review_status_{pred['file_id']}",
        )
        reviewer_notes = st.text_area(
            "Reviewer notes",
            placeholder="Document radiologist observations, clinical context, or follow-up notes...",
            key=f"reviewer_notes_{pred['file_id']}",
        )

        export_record = {
            "timestamp": pred["timestamp"],
            "file_name": pred["file_name"],
            "input_dimensions": pred["dimensions"],
            "prediction_type": "AI-generated experimental prediction requiring professional review",
            "predicted_category": pred["predicted_label"],
            "confidence": pred["confidence"],
            "class_scores": pred["probabilities"],
            "abnormal_flag": pred["abnormal_flag"],
            "flag_status": pred["flag_status"],
            "flag_reason": pred["flag_reason"],
            "analysis_summary": pred["summary"],
            "recommendation": radiologist_recommendation,
            "review_status": review_status,
            "reviewer_notes": reviewer_notes,
            "disclaimer": MEDICAL_DISCLAIMER,
        }
        st.download_button(
            "Export JSON Review Record",
            data=json.dumps(export_record, indent=2),
            file_name="neurolens_review.json",
            mime="application/json",
            use_container_width=True,
        )

    # Separate Flagged vs Unflagged Slice View
    batch_preds = st.session_state.get("batch_predictions") or []
    if batch_preds:
        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        st.caption(
            "Abnormal slice flagging is derived from image-level classification labels "
            "(Glioma, Meningioma, Pituitary = Potentially Abnormal; No Tumor = Not Flagged). "
            "It is not pixel-level abnormality localization or clinical confirmation."
        )
        flagged = [p for p in batch_preds if p["abnormal_flag"] == 1]
        unflagged = [p for p in batch_preds if p["abnormal_flag"] == 0]
        f_col, u_col = st.columns(2, gap="large")
        with f_col:
            _render_flag_group("Flagged Slices · Potentially Abnormal", flagged, "#FF6B81")
        with u_col:
            _render_flag_group("Unflagged Slices · Not Flagged", unflagged, "#42E8E0")
