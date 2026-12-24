"""Model Evaluation page: architecture inspection, metrics, confusion matrix, report, and curves."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from components.cards import metric_card
from components.charts import confusion_matrix_chart, training_history_chart
from components.header import render_header
from config.settings import CLASS_NAMES, PROJECT_ROOT
from services.evaluation import (
    evaluate_test_split,
    load_audit_report,
    load_saved_test_metrics,
    load_saved_val_metrics,
    load_training_history,
    normalize_saved_metrics,
)
from services.model_loader import get_cached_model, get_model_architecture_summary
from services.summary_evaluator import (
    RUBRIC_CRITERIA,
    compare_manual_vs_judge,
    evaluate_unseen_summary_sample,
    is_gemini_configured,
    load_manual_reviews,
    load_summary_evaluation,
    save_manual_reviews,
)


def _build_classification_report_df(metrics: dict) -> pd.DataFrame:
    """Create a clean pandas classification report table from real metrics."""
    rows = []
    for name in CLASS_NAMES:
        item = metrics["per_class"].get(name)
        if not item:
            continue
        rows.append(
            {
                "Class": name,
                "Precision": f"{item['precision']:.4f} ({item['precision']:.1%})",
                "Recall": f"{item['recall']:.4f} ({item['recall']:.1%})",
                "F1-Score": f"{item['f1']:.4f} ({item['f1']:.1%})",
                "Support": int(item["support"]),
            }
        )
    total_support = int(metrics["test_samples"])
    rows.append(
        {
            "Class": "Accuracy",
            "Precision": "—",
            "Recall": "—",
            "F1-Score": f"{metrics['accuracy']:.4f} ({metrics['accuracy']:.1%})",
            "Support": total_support,
        }
    )
    rows.append(
        {
            "Class": "Macro Avg F1",
            "Precision": "—",
            "Recall": "—",
            "F1-Score": f"{metrics['macro_f1']:.4f} ({metrics['macro_f1']:.1%})",
            "Support": total_support,
        }
    )
    rows.append(
        {
            "Class": "Weighted Avg",
            "Precision": f"{metrics['precision']:.4f} ({metrics['precision']:.1%})",
            "Recall": f"{metrics['recall']:.4f} ({metrics['recall']:.1%})",
            "F1-Score": f"{metrics['weighted_f1']:.4f} ({metrics['weighted_f1']:.1%})",
            "Support": total_support,
        }
    )
    return pd.DataFrame(rows)


def render() -> None:
    render_header(
        "MODEL EVALUATION",
        "Architecture & Held-Out Performance",
        "Verified Keras model architecture, training history, confusion matrix, "
        "and actual classification metrics computed from real evaluation splits.",
    )

    model, contract, load_error = get_cached_model()

    # Section 1: Model Architecture Information
    st.markdown('<div class="panel-title">Model Architecture</div>', unsafe_allow_html=True)
    if model is not None and contract is not None:
        arch = get_model_architecture_summary(model, contract)
        a_cols = st.columns(4)
        arch_kpis = (
            ("BACKBONE", "MobileNetV2", arch["backbone"], "purple"),
            ("TOTAL PARAMS", f"{arch['total_params']:,}", f"{arch['trainable_params']:,} trainable", "cyan"),
            ("INPUT SHAPE", f"{contract.input_shape[0]}×{contract.input_shape[1]}×{contract.input_shape[2]}", "RGB float32 [-1, 1]", "purple"),
            ("OUTPUT HEAD", f"{contract.output_size} Classes", f"Activation: {arch['output_activation']}", "cyan"),
        )
        for col, (label, val, detail, accent) in zip(a_cols, arch_kpis):
            with col:
                metric_card(label, val, detail, accent)

        with st.expander("View layer-by-layer architecture & class mapping", expanded=False):
            st.dataframe(pd.DataFrame(arch["layers"]), use_container_width=True, hide_index=True)
            st.markdown(
                f"""
                <div class="info-card">
                  <div><span>Model artifact</span><b>models/{arch['model_file']}</b></div>
                  <div><span>Non-trainable parameters</span><b>{arch['non_trainable_params']:,}</b></div>
                  <div><span>Preprocessing</span><b>{arch['preprocessing']}</b></div>
                  <div><span>Class mapping</span><b>{arch['class_indices']}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.markdown(
            f'<div class="unavailable-card"><b>Trained model unavailable.</b><br>'
            f'Live architecture inspection requires <code>models/best_model.keras</code>.<br>'
            f'Reason: {load_error or "Unknown error"}</div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)

    # Section 2: Split Selector & Evaluation Metrics
    st.markdown('<div class="panel-title">Evaluation Report Selection</div>', unsafe_allow_html=True)
    sel_col, btn_col = st.columns([2, 1])
    with sel_col:
        split_choice = st.radio(
            "Dataset split report",
            ("Unseen Test Split (test_unseen.csv)", "Validation Split (val.csv)"),
            horizontal=True,
        )
    with btn_col:
        recalculate = st.button(
            "Recalculate Test Metrics",
            type="primary",
            use_container_width=True,
            disabled=(model is None or contract is None),
        )

    is_test_view = split_choice.startswith("Unseen Test")
    metrics = None

    if recalculate and model is not None and contract is not None:
        with st.spinner("Evaluating held-out test_unseen.csv with existing trained model..."):
            try:
                recomputed = evaluate_test_split(
                    model,
                    contract.class_indices,
                    contract.input_shape,
                )
                st.session_state["recomputed_test_metrics"] = recomputed
                st.success("Test metrics recalculated directly from splits/test_unseen.csv.")
            except Exception as exc:
                st.error(f"Failed to recalculate test metrics: {exc}")

    if is_test_view:
        if "recomputed_test_metrics" in st.session_state:
            metrics = st.session_state["recomputed_test_metrics"]
            report_source = "Live recomputed evaluation on splits/test_unseen.csv"
        else:
            raw = load_saved_test_metrics()
            metrics = normalize_saved_metrics(raw)
            report_source = "Saved report: reports/metrics_test.json"
    else:
        raw = load_saved_val_metrics()
        metrics = normalize_saved_metrics(raw)
        report_source = "Saved report: reports/metrics_val.json"

    if metrics is None:
        st.markdown(
            '<div class="unavailable-card"><b>Evaluation data unavailable.</b><br>'
            'No saved evaluation report was found for this split. '
            'Click <i>Recalculate Test Metrics</i> (requires trained model and test CSV) '
            'or generate the report using <code>src/eval_flags.py</code>.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.caption(f"Source: `{report_source}` · Total evaluated images: **{metrics['test_samples']:,}**")
        m_cols = st.columns(5)
        kpis = (
            ("Accuracy", metrics["accuracy"], "cyan"),
            ("Precision (W)", metrics["precision"], "purple"),
            ("Recall (W)", metrics["recall"], "cyan"),
            ("F1-Score (W)", metrics["weighted_f1"], "purple"),
            ("Macro F1", metrics["macro_f1"], "cyan"),
        )
        for col, (label, val, accent) in zip(m_cols, kpis):
            with col:
                metric_card(
                    label,
                    f"{val:.2%}",
                    f"{metrics['test_samples']} images",
                    accent,
                )

        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        left, right = st.columns([1.15, 1], gap="large")
        with left:
            st.markdown('<div class="panel-title">Confusion Matrix</div>', unsafe_allow_html=True)
            st.plotly_chart(
                confusion_matrix_chart(metrics["confusion_matrix"], list(CLASS_NAMES)),
                use_container_width=True,
                config={"displayModeBar": False},
            )
        with right:
            st.markdown('<div class="panel-title">Per-Class Performance</div>', unsafe_allow_html=True)
            for name, values in metrics["per_class"].items():
                st.markdown(
                    f"""
                    <div class="class-performance">
                      <div><b>{name}</b><span>{values["support"]} samples</span></div>
                      <div class="performance-grid">
                        <span>Precision <b>{values["precision"]:.1%}</b></span>
                        <span>Recall <b>{values["recall"]:.1%}</b></span>
                        <span>F1 <b>{values["f1"]:.1%}</b></span>
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            if metrics.get("binary_abnormal_flag"):
                bf = metrics["binary_abnormal_flag"]
                st.markdown(
                    f"""
                    <div class="info-card" style="margin-top:.75rem">
                      <div><span>Binary Abnormal Flag F1</span><b>{bf['f1']:.2%}</b></div>
                      <div><span>Abnormal Precision / Recall</span><b>{bf['precision']:.1%} / {bf['recall']:.1%}</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Classification Report</div>', unsafe_allow_html=True)
        st.dataframe(
            _build_classification_report_df(metrics),
            use_container_width=True,
            hide_index=True,
        )

        # Binary Abnormal Flag Evaluation against Dataset Labels
        bf = metrics.get("binary_abnormal_flag")
        if bf and "correctly_flagged_tp" in bf:
            st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="panel-title">Abnormal Slice Flag Evaluation (Dataset-Derived Mapping)</div>',
                unsafe_allow_html=True,
            )
            st.caption(
                "Derived from image-level dataset labels (`glioma`, `meningioma`, `pituitary` = Potentially Abnormal [1]; "
                "`notumor` = Not Flagged [0]). Not pixel-level or clinical slice-level annotation."
            )
            bf_cols = st.columns(5)
            bf_kpis = (
                ("Total Images", f"{bf['total_images']:,}", "Held-out split", "purple"),
                ("Correctly Flagged (TP)", f"{bf['correctly_flagged_tp']:,}", "True abnormal flagged", "cyan"),
                ("False Positives (FP)", f"{bf['incorrectly_flagged_fp']:,}", "Normal flagged", "purple"),
                ("Missed Abnormal (FN)", f"{bf['missed_abnormal_fn']:,}", "Abnormal not flagged", "purple"),
                ("Correctly Unflagged (TN)", f"{bf['correctly_unflagged_tn']:,}", "True normal unflagged", "cyan"),
            )
            for col, (label, val, detail, accent) in zip(bf_cols, bf_kpis):
                with col:
                    metric_card(label, val, detail, accent)

            bf_left, bf_right = st.columns([1.1, 1], gap="large")
            with bf_left:
                st.plotly_chart(
                    confusion_matrix_chart(bf["confusion_matrix"], bf["labels"]),
                    use_container_width=True,
                    config={"displayModeBar": False},
                )
            with bf_right:
                st.markdown(
                    f"""
                    <div class="info-card" style="margin-top:1rem">
                      <div><span>Binary Flag Accuracy</span><b>{bf['accuracy']:.2%}</b></div>
                      <div><span>Binary Flag Precision</span><b>{bf['precision']:.2%}</b></div>
                      <div><span>Binary Flag Recall</span><b>{bf['recall']:.2%}</b></div>
                      <div><span>Binary Flag F1-Score</span><b>{bf['f1']:.2%}</b></div>
                      <div><span>Abnormal Ground-Truth Support</span><b>{bf['support']:,} images</b></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    # Section 3: Training History (actual JSON)
    history_payload = load_training_history()
    if history_payload and history_payload.get("history"):
        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Training History (Saved Checkpoint Log)</div>', unsafe_allow_html=True)
        cfg = history_payload.get("config", {})
        st.caption(
            f"Best epoch: **{history_payload.get('best_epoch', '—')}** · "
            f"Epochs: **{cfg.get('epochs', '—')}** · "
            f"Batch size: **{cfg.get('batch_size', '—')}** · "
            f"Image size: **{cfg.get('img_size', '—')}px** · "
            f"Train rows: **{cfg.get('train_rows', '—')}** · "
            f"Val rows: **{cfg.get('val_rows', '—')}**"
        )
        st.plotly_chart(
            training_history_chart(history_payload["history"]),
            use_container_width=True,
            config={"displayModeBar": False},
        )

    # Section 4: Data Leakage Audit (actual JSON)
    audit = load_audit_report()
    if audit:
        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        st.markdown('<div class="panel-title">Data Integrity & Leakage Audit</div>', unsafe_allow_html=True)
        checks = audit.get("checks", {})
        leakage = checks.get("leakage", {})
        st.markdown(
            f"""
            <div class="info-card">
              <div><span>Overall Audit Status</span><b>{'PASS' if audit.get('overall_pass') else 'CHECK REQUIRED'}</b></div>
              <div><span>Train / Val Overlap</span><b>{leakage.get('train_val_overlap_count', '—')} files</b></div>
              <div><span>Train / Test Overlap</span><b>{leakage.get('train_test_overlap_count', '—')} files</b></div>
              <div><span>Val / Test Overlap</span><b>{leakage.get('val_test_overlap_count', '—')} files</b></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Section 5: Summary Evaluation (Gemini LLM Judge / Non-LLM Fallback)
    st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-title">Radiologist Summary Evaluation (LLM Judge / Rubric)</div>',
        unsafe_allow_html=True,
    )
    sum_col1, sum_col2 = st.columns([2.2, 1])
    with sum_col1:
        gemini_ready = is_gemini_configured()
        mode_hint = (
            "Configured: **Gemini LLM Judge (`google-genai`)** — falls back to Non-LLM Rubric-Based Evaluator on API/quota error."
            if gemini_ready
            else "Configured: **Non-LLM Rubric-Based Evaluator (Fallback)** — add `GEMINI_API_KEY` to `.env` to enable Gemini LLM Judge."
        )
        st.caption(mode_hint)
    with sum_col2:
        run_sum_eval = st.button(
            "Run Summary Evaluation",
            use_container_width=True,
            disabled=(model is None or contract is None),
        )

    if run_sum_eval and model is not None and contract is not None:
        with st.spinner("Generating and evaluating unseen test summaries..."):
            try:
                evaluate_unseen_summary_sample(
                    model, contract.class_indices, contract.input_shape
                )
                st.success("Summary evaluation completed on unseen test samples.")
            except Exception as exc:
                st.error(f"Summary evaluation failed: {exc}")

    summary_eval = load_summary_evaluation()
    if not summary_eval or not summary_eval.get("items"):
        st.markdown(
            '<div class="unavailable-card">No summary evaluation report found yet. '
            "Click <i>Run Summary Evaluation</i> to evaluate a sample of unseen test summaries.</div>",
            unsafe_allow_html=True,
        )
    else:
        ev_label = summary_eval.get("evaluator_type", "Unknown")
        short_ev = (
            "Gemini LLM Judge"
            if ev_label.startswith("Gemini LLM Judge")
            else ("Mixed Judge + Fallback" if ev_label.startswith("Mixed") else "Non-LLM Fallback")
        )
        s_cols = st.columns(3)
        with s_cols[0]:
            metric_card("Evaluated Summaries", str(summary_eval["sample_count"]), "Unseen test sample", "purple")
        with s_cols[1]:
            metric_card(
                "Average Score",
                f"{summary_eval['average_overall_score']:.2f} / 5.0",
                "5-criterion mean",
                "cyan",
            )
        with s_cols[2]:
            metric_card("Evaluator Used", short_ev, ev_label[:48], "purple")

        with st.expander("Inspect evaluated sample summaries & criterion scores", expanded=False):
            for item in summary_eval["items"]:
                ref = item["reference_output"]
                ev = item["evaluation"]
                st.markdown(
                    f"**{item['sample_id']}** · Ground truth: `{ref['ground_truth_label']}` · "
                    f"Predicted: `{ref['predicted_label']}` ({ref['confidence']:.2%}) · "
                    f"Flag: `{ref['flag_status']}` · Overall Score: **{ev['overall_score']:.2f}/5.0** · "
                    f"Evaluator: `{ev['evaluator_type']}`"
                )
                st.markdown(f'<div class="summary-card">{item["generated_summary"]}</div>', unsafe_allow_html=True)
                crit_rows = [
                    {
                        "Criterion": label,
                        "Score (1-5)": ev["criteria"][key]["score"],
                        "Explanation": ev["criteria"][key]["explanation"],
                    }
                    for key, label, _desc in RUBRIC_CRITERIA
                ]
                st.dataframe(pd.DataFrame(crit_rows), use_container_width=True, hide_index=True)
                st.caption(f"Judge feedback: {ev['feedback']}")
                st.divider()

        # Section 6: Manual Review of Sample Summaries
        st.markdown('<div class="section-gap"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="panel-title">Manual Review of Sample Summaries</div>',
            unsafe_allow_html=True,
        )
        manual_data = load_manual_reviews()
        reviews_map = manual_data.get("reviews", {})
        sample_items = summary_eval["items"]
        sample_ids = [it["sample_id"] for it in sample_items]

        reviewed_count = sum(1 for sid in sample_ids if sid in reviews_map)
        st.caption(
            f"Manually reviewed: **{reviewed_count} / {len(sample_ids)}** samples "
            "(manual review requires explicit human submission; never auto-marked)."
        )

        selected_id = st.selectbox("Select sample summary to review", options=sample_ids)
        selected_item = next(it for it in sample_items if it["sample_id"] == selected_id)
        ref = selected_item["reference_output"]
        judge_ev = selected_item["evaluation"]
        existing_review = reviews_map.get(selected_id)

        rev_left, rev_right = st.columns([1.05, 1], gap="large")
        with rev_left:
            img_rel = ref.get("image_path")
            if img_rel:
                img_file = PROJECT_ROOT / img_rel
                if img_file.is_file():
                    st.image(str(img_file), caption=f"Sample MRI: {ref['image_id']}", width=220)
            st.markdown("**Reference Model Output**")
            st.markdown(
                f"""
                <div class="info-card">
                  <div><span>Image ID</span><b>{ref['image_id']}</b></div>
                  <div><span>Ground Truth</span><b>{ref['ground_truth_label']} ({ref['ground_truth_flag']})</b></div>
                  <div><span>Predicted Class</span><b>{ref['predicted_label']}</b></div>
                  <div><span>Confidence</span><b>{ref['confidence']:.2%}</b></div>
                  <div><span>Flag Status</span><b>{ref['flag_status']}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown("**Generated Summary**")
            st.markdown(
                f'<div class="summary-card">{selected_item["generated_summary"]}</div>',
                unsafe_allow_html=True,
            )

        with rev_right:
            st.markdown("**Human Reviewer Assessment (1–5)**")
            human_scores: dict[str, int] = {}
            for key, label, desc in RUBRIC_CRITERIA:
                default_val = (
                    int(existing_review["scores"][key])
                    if existing_review and key in existing_review.get("scores", {})
                    else 5
                )
                human_scores[key] = st.slider(
                    f"{label} — {desc}",
                    min_value=1,
                    max_value=5,
                    value=default_val,
                    key=f"manual_score_{selected_id}_{key}",
                )
            reviewer_comment = st.text_area(
                "Human reviewer comments",
                value=existing_review.get("comments", "") if existing_review else "",
                placeholder="Record observations on accuracy, completeness, safety, or clarity...",
                key=f"manual_comment_{selected_id}",
            )
            if st.button("Save Manual Review", type="primary", use_container_width=True):
                reviews_map[selected_id] = {
                    "scores": human_scores,
                    "overall_score": round(sum(human_scores.values()) / len(human_scores), 2),
                    "comments": reviewer_comment,
                }
                manual_data["reviews"] = reviews_map
                save_manual_reviews(manual_data)
                st.success(f"Saved manual review for {selected_id}.")
                existing_review = reviews_map[selected_id]

        if existing_review:
            st.markdown("**Manual vs. Rubric Judge Comparison**")
            comp_rows = compare_manual_vs_judge(existing_review["scores"], judge_ev["criteria"])
            st.dataframe(pd.DataFrame(comp_rows), use_container_width=True, hide_index=True)
            disagreements = [r["Criterion"] for r in comp_rows if r["Disagreement"] == "Yes"]
            if disagreements:
                st.warning(f"Disagreement(s) highlighted on: {', '.join(disagreements)}")
            else:
                st.info("No score disagreements between human reviewer and rubric judge.")

        rubric_notes = st.text_area(
            "Documented rubric improvements from disagreements",
            value=manual_data.get("rubric_improvements", ""),
            placeholder="Document any rubric refinements made after comparing manual reviews with judge scores...",
            key="rubric_improvement_notes",
        )
        if st.button("Save Rubric Improvement Notes"):
            manual_data["rubric_improvements"] = rubric_notes
            save_manual_reviews(manual_data)
            st.success("Saved rubric improvement notes.")


if __name__ == "__main__":
    render()
