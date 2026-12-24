<<<<<<< HEAD
# NeuroLens – Brain MRI Review Assistant

NeuroLens is a premium Streamlit dashboard for reviewing 2D brain MRI images
across four categories: Glioma, Meningioma, No Tumor, and Pituitary.

> **Medical disclaimer:** This application is an educational AI research
> prototype and is not a medical diagnostic device. Predictions must not
> replace professional radiologist evaluation or clinical judgment.

## What is included

- Premium black, purple, and cyan dashboard
- Overview, MRI Analysis, Dataset Explorer, Model Evaluation, and About & Safety
- Verified existing Keras model integration
- JPG/JPEG validation and 2D image preprocessing
- Real four-class probability inference
- Radiologist review status, notes, and JSON export
- Actual held-out test metrics and confusion matrix
- Local model status and graceful unavailable-model handling

## Existing model contract

The application inspects and uses the existing model:

- Model: `models/best_model.keras`
- Input: `(None, 160, 160, 3)`
- Output: `(None, 4)`
- Mapping: `glioma=0`, `meningioma=1`, `notumor=2`, `pituitary=3`
- Preprocessing: MobileNetV2 preprocessing after RGB resize

The app does not retrain or overwrite the model.

## Install and run on Windows PowerShell

Run from `C:\Users\Nvija\OneDrive\Desktop\BRAIN`.

```powershell
python -m venv .venv
Set-ExecutionPolicy -Scope Process Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Verify the application

```powershell
python -m compileall -q app.py config components services pages
python -c "import tensorflow as tf; m=tf.keras.models.load_model('models/best_model.keras',compile=False); print(m.input_shape,m.output_shape)"
streamlit run app.py --server.headless true --server.port 8501
```

## Project structure

```text
app.py
config/
  settings.py
components/
  sidebar.py
  header.py
  cards.py
  charts.py
services/
  model_loader.py
  image_processor.py
  prediction.py
  evaluation.py
pages/
  overview.py
  mri_analysis.py
  dataset_explorer.py
  model_evaluation.py
  about.py
models/
  best_model.keras
  class_indices.json
reports/
  metrics_test.json
splits/
  test_unseen.csv
```

## Input limits

- 2D JPG/JPEG only
- Maximum 10 MB
- Maximum 4096x4096 pixels
- One frame only
- Uploaded data stays in Streamlit memory and is not written to disk

## Evaluation behavior

The Model Evaluation page loads the existing actual test report when available.
The `Recalculate Test Metrics` button evaluates `splits/test_unseen.csv` with
the existing model and calculates accuracy, weighted precision, recall,
weighted F1, macro F1, per-class metrics, and the confusion matrix.

No performance values are fabricated. If the model or test split is unavailable,
the page displays an unavailable status.

## Dataset

The raw dataset is read-only:

- Glioma: 1,321
- Meningioma: 1,339
- No Tumor: 1,595
- Pituitary: 1,457
- Total: 5,712

The dataset explorer describes 2D JPG files only. It does not claim the dataset
contains 3D volumes or segmentation masks.

## Model unavailable

If `models/best_model.keras` is missing, the app remains runnable and displays
the model-not-connected status. Place the existing trained checkpoint at
`models/best_model.keras` and ensure `models/class_indices.json` exists.

## GitHub upload notes

Do not upload the raw dataset, virtual environment, or large model/cache files
unless the repository's intended distribution explicitly requires them.
Before committing, confirm `git status` does not include
`Mars-Shot-X-Dataset--main`, `.venv`, or cache directories.

## Hackathon PDF Requirements: Flagging, Summary & Evaluation

### Abnormal Slice Flagging (Classification-Derived)
- Uploaded 2D JPG/JPEG MRI slices are validated (`services/image_processor.py`), preprocessed to `(160, 160, 3)` RGB using MobileNetV2 `preprocess_input`, and classified by `models/best_model.keras`.
- **Binary mapping:** `glioma`, `meningioma`, and `pituitary` map to **Potentially Abnormal (`1`)**; `notumor` maps to **Not Flagged (`0`)**.
- `views/mri_analysis.py` supports single or multi-slice uploads and displays **Flagged Slices · Potentially Abnormal** and **Unflagged Slices · Not Flagged** separately with slice ID, predicted class, confidence, flag status, and flagging basis.
- **Limitation:** The dataset contains image-level class labels only, not pixel-level tumor masks or clinical slice-level abnormality annotations. Flagging is classification-derived and is not localization or clinical confirmation.

### Short Radiologist Summary
- `services/prediction.py` (`build_radiologist_summary`) generates a concise summary containing strictly: image ID, predicted class, confidence, flag status, a model-output-only interpretation (explicitly noting that size, location, and severity are unavailable), and a cautious recommendation for radiologist review.

### Unseen Test Set & Flag Evaluation (Executed Results)
- `splits/test_unseen.csv` holds **861** stratified unseen test images (15% of 5,712 total), with zero overlap against `train.csv` and `val.csv` verified by `reports/judge_audit.json`.
- Executed results on `splits/test_unseen.csv` (`reports/metrics_test.json`):
  - **4-Class Metrics:** Accuracy `90.24%`, Macro F1 `89.58%`, Weighted F1 `89.96%`
  - **Binary Abnormal Flagging (`[[TN, FP], [FN, TP]] = [[235, 5], [14, 607]]`):**
    - Total images: `861`
    - Correctly flagged (TP): `607`
    - Incorrectly flagged / False positives (FP): `5`
    - Missed abnormal / False negatives (FN): `14`
    - Correctly unflagged (TN): `235`
    - Binary Accuracy: `97.79%`, Precision: `99.18%`, Recall: `97.75%`, F1-Score: `98.46%`

### Summary Rubric Evaluation (Non-LLM Fallback)
- Because no external LLM API key is configured, `services/summary_evaluator.py` provides a transparent **Non-LLM Rubric-Based Evaluator** scoring 5 criteria (1–5): **Accuracy**, **Completeness**, **No invented findings**, **Clarity**, and **Cautious wording**.
- Executed on 8 unseen test samples (2 per class, saved in `reports/summary_evaluation.json`): Average Overall Score **`5.00 / 5.00`**.

### Manual Review Workflow
- Integrated into `views/model_evaluation.py` (`Manual Review of Sample Summaries`): reviewers inspect each sample summary alongside its reference model output, score the 5 rubric criteria, add comments, and explicitly click **Save Manual Review** (summaries are never auto-marked as reviewed).
- Human scores are compared against rubric judge scores with criterion-level disagreements highlighted, and rubric improvement notes are persisted to `reports/manual_reviews.json`.
=======
# mars-shot-x-brain-mri-assistant
>>>>>>> 1051edba8aeb74c8516c693c22d4916886c1bbb1
