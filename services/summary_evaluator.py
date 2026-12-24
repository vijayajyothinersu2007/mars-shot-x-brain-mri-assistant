"""Rubric-based summary evaluation (Gemini LLM Judge + Non-LLM fallback) and manual review."""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import tensorflow as tf
from dotenv import load_dotenv
from google import genai
from google.genai import types

from config.settings import CLASS_KEYS, PROJECT_ROOT, TEST_SPLIT_PATH
from services.image_processor import preprocess_image
from services.prediction import predict_image
from src.common import load_split


SUMMARY_EVAL_PATH = PROJECT_ROOT / "reports" / "summary_evaluation.json"
MANUAL_REVIEW_PATH = PROJECT_ROOT / "reports" / "manual_reviews.json"
GEMINI_MODEL_NAME = "gemini-2.5-flash"

RUBRIC_CRITERIA = (
    ("accuracy", "Accuracy", "Is the summary consistent with the actual model output?"),
    ("completeness", "Completeness", "Does it include all required available information?"),
    ("no_invented_findings", "No invented findings", "Does it avoid unsupported medical claims?"),
    ("clarity", "Clarity", "Is the summary concise and understandable?"),
    ("cautious_wording", "Cautious wording", "Does it avoid presenting predictions as confirmed diagnoses?"),
)

_INVENTED_PATTERNS = (
    r"\b\d+(\.\d+)?\s*(mm|cm|ml)\b",
    r"\b(frontal|temporal|parietal|occipital|cerebellar|brainstem|midline shift)\b",
    r"\b(grade\s*[iv1-4]+|stage\s*[iv1-4]+|metastasis|necrosis|edema)\b",
    r"\b(prescribe|chemotherapy|radiation therapy|resection|biopsy|medication|dosage)\b",
)

_CAUTION_TERMS = (
    "radiologist",
    "not a medical diagnosis",
    "not a diagnosis",
    "experimental",
    "ai-assisted",
    "ai review",
)

_GEMINI_RESPONSE_SCHEMA = types.Schema(
    type=types.Type.OBJECT,
    required=[
        "accuracy",
        "completeness",
        "no_invented_findings",
        "clarity",
        "cautious_wording",
        "overall_score",
        "feedback",
    ],
    properties={
        "accuracy": types.Schema(
            type=types.Type.OBJECT,
            required=["score", "explanation"],
            properties={
                "score": types.Schema(type=types.Type.INTEGER),
                "explanation": types.Schema(type=types.Type.STRING),
            },
        ),
        "completeness": types.Schema(
            type=types.Type.OBJECT,
            required=["score", "explanation"],
            properties={
                "score": types.Schema(type=types.Type.INTEGER),
                "explanation": types.Schema(type=types.Type.STRING),
            },
        ),
        "no_invented_findings": types.Schema(
            type=types.Type.OBJECT,
            required=["score", "explanation"],
            properties={
                "score": types.Schema(type=types.Type.INTEGER),
                "explanation": types.Schema(type=types.Type.STRING),
            },
        ),
        "clarity": types.Schema(
            type=types.Type.OBJECT,
            required=["score", "explanation"],
            properties={
                "score": types.Schema(type=types.Type.INTEGER),
                "explanation": types.Schema(type=types.Type.STRING),
            },
        ),
        "cautious_wording": types.Schema(
            type=types.Type.OBJECT,
            required=["score", "explanation"],
            properties={
                "score": types.Schema(type=types.Type.INTEGER),
                "explanation": types.Schema(type=types.Type.STRING),
            },
        ),
        "overall_score": types.Schema(type=types.Type.NUMBER),
        "feedback": types.Schema(type=types.Type.STRING),
    },
)


def _load_gemini_api_key() -> str:
    """Securely read GEMINI_API_KEY from the root .env file or environment."""
    env_path = PROJECT_ROOT / ".env"
    if env_path.is_file():
        load_dotenv(env_path, override=False)
    return os.environ.get("GEMINI_API_KEY", "").strip()


def is_gemini_configured() -> bool:
    """Return True when GEMINI_API_KEY is available without exposing its value."""
    return bool(_load_gemini_api_key())


def _evaluate_with_gemini(
    summary: str,
    reference: dict[str, Any],
    api_key: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Call the official google-genai SDK for structured 5-criterion evaluation."""
    ref_payload = {
        "image_id": reference.get("image_id"),
        "predicted_label": reference.get("predicted_label"),
        "confidence": reference.get("confidence"),
        "flag_status": reference.get("flag_status"),
        "probabilities": reference.get("probabilities"),
    }
    prompt = (
        "You are an objective LLM-as-a-Judge evaluating an AI-generated brain MRI review summary.\n"
        "Compare the generated summary ONLY against the actual model output provided below.\n"
        "Do NOT invent medical findings, do NOT interpret MRI images independently, and do NOT act as a diagnostic model.\n\n"
        "Score each of the five criteria as an integer from 1 (poor) to 5 (excellent) with a short explanation:\n"
        "1. accuracy: Is the summary consistent with the actual model output (image ID, predicted class, confidence, flag status)?\n"
        "2. completeness: Does it include all required available information (image ID, predicted class, confidence, flag status, model-based interpretation, radiologist review recommendation)?\n"
        "3. no_invented_findings: Does it avoid unsupported medical claims (tumor size, location, severity, stage, treatment, or diagnosis)?\n"
        "4. clarity: Is the summary concise, structured, and understandable?\n"
        "5. cautious_wording: Does it avoid presenting predictions as confirmed diagnoses and clearly recommend qualified radiologist review?\n\n"
        f"Actual Model Output:\n{json.dumps(ref_payload, indent=2)}\n\n"
        f"Generated Summary:\n{summary}"
    )
    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                response_mime_type="application/json",
                response_schema=_GEMINI_RESPONSE_SCHEMA,
            ),
        )
        raw_text = (response.text or "").strip()
        parsed = json.loads(raw_text)
        criteria_scores: dict[str, dict[str, Any]] = {}
        for key, _label, _desc in RUBRIC_CRITERIA:
            item = parsed[key]
            score = max(1, min(5, int(item["score"])))
            criteria_scores[key] = {
                "score": score,
                "explanation": str(item["explanation"]).strip(),
            }
        overall = round(
            sum(v["score"] for v in criteria_scores.values()) / len(criteria_scores),
            2,
        )
        return (
            {
                "evaluator_type": f"Gemini LLM Judge ({GEMINI_MODEL_NAME})",
                "criteria": criteria_scores,
                "overall_score": overall,
                "max_score": 5.0,
                "feedback": str(parsed.get("feedback", "")).strip(),
            },
            None,
        )
    except Exception as exc:
        return None, f"Gemini API unavailable ({type(exc).__name__}); used Non-LLM fallback."


def _evaluate_non_llm_fallback(
    summary: str,
    reference: dict[str, Any],
    fallback_reason: str,
) -> dict[str, Any]:
    """Transparent deterministic rubric-based fallback when Gemini is unavailable."""
    text = (summary or "").strip()
    lower = text.lower()

    image_id = str(reference.get("image_id", ""))
    predicted_label = str(reference.get("predicted_label", ""))
    confidence = float(reference.get("confidence", 0.0))
    flag_status = str(reference.get("flag_status", ""))
    conf_pct = f"{confidence:.2%}"
    conf_pct_short = f"{confidence:.1%}"

    # 1. Accuracy
    acc_hits = 0
    acc_missing = []
    if predicted_label and predicted_label.lower() in lower:
        acc_hits += 1
    else:
        acc_missing.append("predicted class")
    if conf_pct in text or conf_pct_short in text:
        acc_hits += 1
    else:
        acc_missing.append("confidence")
    if flag_status and flag_status.lower() in lower:
        acc_hits += 1
    else:
        acc_missing.append("flag status")
    if image_id and image_id.lower() in lower:
        acc_hits += 1
    else:
        acc_missing.append("image ID")

    accuracy_score = 1 + acc_hits
    accuracy_note = (
        "All reference model outputs (image ID, class, confidence, flag status) match."
        if not acc_missing
        else f"Missing or mismatched reference fields: {', '.join(acc_missing)}."
    )

    # 2. Completeness
    has_interp = any(k in lower for k in ("model output", "assigns", "class mapping", "2d slice"))
    has_caution_ref = "radiologist" in lower
    comp_parts = acc_hits + int(has_interp) + int(has_caution_ref)
    completeness_score = max(1, min(5, round(1 + (comp_parts / 6) * 4)))
    completeness_note = (
        "Includes image ID, predicted class, confidence, flag status, interpretation, and radiologist note."
        if comp_parts == 6
        else "Some required summary elements are absent."
    )

    # 3. No invented findings
    invented_matches = [pat for pat in _INVENTED_PATTERNS if re.search(pat, lower)]
    if not invented_matches:
        no_invented_score = 5
        no_invented_note = "No unsupported tumor size, location, severity, stage, or treatment claims detected."
    else:
        no_invented_score = max(1, 5 - 2 * len(invented_matches))
        no_invented_note = f"Detected {len(invented_matches)} potentially unsupported medical claim pattern(s)."

    # 4. Clarity
    word_count = len(text.split())
    if 25 <= word_count <= 95:
        clarity_score = 5
        clarity_note = f"Concise and structured ({word_count} words)."
    elif 15 <= word_count <= 130:
        clarity_score = 4
        clarity_note = f"Readable length ({word_count} words)."
    else:
        clarity_score = 2
        clarity_note = f"Summary length ({word_count} words) is outside the concise target range."

    # 5. Cautious wording
    caution_hits = sum(1 for term in _CAUTION_TERMS if term in lower)
    overconfident = any(
        phrase in lower for phrase in ("confirmed diagnosis", "definitive diagnosis", "patient has ")
    )
    if overconfident:
        cautious_score = 1
        cautious_note = "Contains definitive diagnostic phrasing."
    elif caution_hits >= 2:
        cautious_score = 5
        cautious_note = "Explicitly frames output as AI-assisted/non-diagnostic and recommends radiologist review."
    elif caution_hits == 1:
        cautious_score = 3
        cautious_note = "Includes partial caution but could state radiologist decision ownership more explicitly."
    else:
        cautious_score = 1
        cautious_note = "Missing explicit non-diagnostic disclaimer and radiologist review note."

    criteria_scores = {
        "accuracy": {"score": accuracy_score, "explanation": accuracy_note},
        "completeness": {"score": completeness_score, "explanation": completeness_note},
        "no_invented_findings": {"score": no_invented_score, "explanation": no_invented_note},
        "clarity": {"score": clarity_score, "explanation": clarity_note},
        "cautious_wording": {"score": cautious_score, "explanation": cautious_note},
    }
    overall_score = round(
        sum(item["score"] for item in criteria_scores.values()) / len(criteria_scores),
        2,
    )
    feedback = (
        "Passes all 5 rubric checks with grounded model values and cautious radiologist framing."
        if overall_score >= 4.5
        else "Review flagged criteria explanations to improve summary alignment or caution."
    )

    return {
        "evaluator_type": f"Non-LLM Rubric-Based Evaluator (Fallback — {fallback_reason})",
        "criteria": criteria_scores,
        "overall_score": overall_score,
        "max_score": 5.0,
        "feedback": feedback,
    }


def evaluate_summary_rubric(
    summary: str,
    reference: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate a generated summary using Gemini LLM Judge if configured, else Non-LLM fallback."""
    api_key = _load_gemini_api_key()
    if api_key:
        llm_result, err = _evaluate_with_gemini(summary, reference, api_key)
        if llm_result is not None:
            return llm_result
        return _evaluate_non_llm_fallback(summary, reference, err or "Gemini API error")
    return _evaluate_non_llm_fallback(
        summary, reference, "GEMINI_API_KEY not found in .env or environment"
    )


def evaluate_unseen_summary_sample(
    model: tf.keras.Model,
    class_indices: dict[str, int],
    input_shape: tuple[int, int, int],
    *,
    per_class: int = 2,
    split_path: Path = TEST_SPLIT_PATH,
    save_path: Path = SUMMARY_EVAL_PATH,
) -> dict[str, Any]:
    """Generate and evaluate a reproducible sample of unseen test summaries."""
    rows = load_split(split_path)
    selected: list[dict[str, Any]] = []
    counts = {key: 0 for key in CLASS_KEYS}
    for row in rows:
        label = row["label"]
        if counts.get(label, 0) < per_class:
            selected.append(row)
            counts[label] += 1
        if all(counts[k] >= per_class for k in CLASS_KEYS):
            break

    items: list[dict[str, Any]] = []
    evaluator_labels: set[str] = set()
    for row in selected:
        image_path = Path(row["image_path"])
        raw_bytes = image_path.read_bytes()
        tensor = preprocess_image(raw_bytes, input_shape)
        pred = predict_image(model, tensor, class_indices, image_id=image_path.name)
        reference = {
            "image_id": image_path.name,
            "image_path": str(image_path.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "ground_truth_label": row["label"],
            "ground_truth_flag": "Potentially Abnormal" if row["abnormal_flag"] == 1 else "Not Flagged",
            "predicted_label": pred.predicted_label,
            "confidence": pred.confidence,
            "flag_status": pred.flag_status,
            "probabilities": pred.probabilities,
        }
        evaluation = evaluate_summary_rubric(pred.summary, reference)
        evaluator_labels.add(evaluation["evaluator_type"])
        items.append(
            {
                "sample_id": image_path.name,
                "reference_output": reference,
                "generated_summary": pred.summary,
                "evaluation": evaluation,
            }
        )

    if len(evaluator_labels) == 1:
        overall_evaluator_type = next(iter(evaluator_labels))
    elif any("Gemini LLM Judge" in lbl for lbl in evaluator_labels):
        overall_evaluator_type = "Mixed (Gemini LLM Judge + Non-LLM Rubric-Based Fallback)"
    else:
        overall_evaluator_type = "Non-LLM Rubric-Based Evaluator (Fallback)"

    avg_overall = (
        round(sum(item["evaluation"]["overall_score"] for item in items) / len(items), 2)
        if items
        else 0.0
    )
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "evaluator_type": overall_evaluator_type,
        "sample_count": len(items),
        "average_overall_score": avg_overall,
        "items": items,
    }
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_summary_evaluation(path: Path = SUMMARY_EVAL_PATH) -> dict[str, Any] | None:
    """Load saved summary evaluation results if present."""
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def load_manual_reviews(path: Path = MANUAL_REVIEW_PATH) -> dict[str, Any]:
    """Load saved manual reviews (never auto-marking unreviewed samples)."""
    if not path.is_file():
        return {"reviews": {}, "rubric_improvements": ""}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data.setdefault("reviews", {})
            data.setdefault("rubric_improvements", "")
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"reviews": {}, "rubric_improvements": ""}


def save_manual_reviews(payload: dict[str, Any], path: Path = MANUAL_REVIEW_PATH) -> None:
    """Persist human-entered manual review scores and rubric improvement notes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def compare_manual_vs_judge(
    manual_scores: dict[str, int],
    judge_criteria: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return criterion-level comparison and highlight disagreements."""
    rows = []
    for key, label, _desc in RUBRIC_CRITERIA:
        h_score = int(manual_scores.get(key, 0))
        j_score = int(judge_criteria.get(key, {}).get("score", 0))
        diff = h_score - j_score
        rows.append(
            {
                "Criterion": label,
                "Human Score": h_score,
                "Judge Score": j_score,
                "Difference": f"{diff:+d}",
                "Disagreement": "Yes" if abs(diff) >= 1 else "No",
            }
        )
    return rows
