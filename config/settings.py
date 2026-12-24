"""Centralized Mars Shot X – NeuroLens configuration and metadata."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = PROJECT_ROOT / "Mars-Shot-X-Dataset--main" / "Training"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.keras"
CLASS_MAP_PATH = PROJECT_ROOT / "models" / "class_indices.json"
TRAINING_HISTORY_PATH = PROJECT_ROOT / "models" / "training_history.json"
TRAIN_SPLIT_PATH = PROJECT_ROOT / "splits" / "train.csv"
VAL_SPLIT_PATH = PROJECT_ROOT / "splits" / "val.csv"
TEST_SPLIT_PATH = PROJECT_ROOT / "splits" / "test_unseen.csv"
TEST_METRICS_PATH = PROJECT_ROOT / "reports" / "metrics_test.json"
VAL_METRICS_PATH = PROJECT_ROOT / "reports" / "metrics_val.json"
AUDIT_REPORT_PATH = PROJECT_ROOT / "reports" / "judge_audit.json"

APP_BRAND = "MARS SHOT X"
APP_TITLE = "NeuroLens"
APP_SUBTITLE = "Brain MRI Assistant"
APP_FULL_TITLE = "Mars Shot X – Brain MRI Assistant"
MEDICAL_DISCLAIMER = (
    "AI-assisted MRI review: Predictions are intended to support radiologist review only. "
    "Final interpretation and clinical decisions must be made by a qualified radiologist."
)

CLASS_NAMES = ("Glioma", "Meningioma", "No Tumor", "Pituitary")
CLASS_KEYS = ("glioma", "meningioma", "notumor", "pituitary")
KEY_TO_DISPLAY = dict(zip(CLASS_KEYS, CLASS_NAMES))
DISPLAY_TO_KEY = dict(zip(CLASS_NAMES, CLASS_KEYS))

CLASS_DESCRIPTIONS = {
    "Glioma": (
        "A group of tumors originating in the glial cells that support and "
        "surround neurons in the brain and spinal cord."
    ),
    "Meningioma": (
        "A tumor arising from the meninges, the protective membranes that "
        "cover the brain and spinal cord."
    ),
    "No Tumor": (
        "No tumor-class visual pattern was flagged in the 2D MRI slice by "
        "the reference dataset labeling."
    ),
    "Pituitary": (
        "A tumor or abnormal growth developing in the pituitary gland near "
        "the base of the brain."
    ),
}

CLASS_COUNTS = {
    "Glioma": 1321,
    "Meningioma": 1339,
    "No Tumor": 1595,
    "Pituitary": 1457,
}
TOTAL_IMAGES = 5712
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096

COLORS = {
    "background": "#080910",
    "surface": "#11121D",
    "surface_alt": "#161827",
    "purple": "#9B5CFF",
    "cyan": "#42E8E0",
    "text": "#FFFFFF",
    "muted": "#A8AEC7",
    "border": "#2A2542",
    "danger": "#FF6B81",
}
