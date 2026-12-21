"""Shared constants and paths for the Real-Time Mood & Alert Pulse project."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = ROOT_DIR / "data" / "raw"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"
REPORT_DIR = ROOT_DIR / "report"

SUBGROUP = "3P13"
TEAM_MEMBERS = [
    {"role": "Member 1 — Data & Core Engineering Lead", "name": "Utkarsh Choudhary", "roll_no": "1024160079", "subgroup": SUBGROUP},
    {"role": "Member 2 — Image Preprocessing & Report Co-Lead", "name": "Prerna Garg", "roll_no": "1024160066", "subgroup": SUBGROUP},
    {"role": "Member 3 — Modeling & Evaluation Lead", "name": "Abhinav", "roll_no": "1024160080", "subgroup": SUBGROUP},
    {"role": "Member 4 — Deployment, Experiments & QA Lead", "name": "Rohin", "roll_no": "TBD", "subgroup": SUBGROUP},
]
FACULTY_FACILITATORS = [
    "Dr. Jinee Goyal",
    "Dr. Vijay Kumari",
    "Dr. Ashish Bajaj",
]

# Verified Hugging Face dataset identifier and class mapping
# Source: https://huggingface.co/datasets/dair-ai/emotion ("split" config)
# Splits: train=16,000 | validation=2,000 | test=2,000 (total=20,000)
DATASET_NAME = "dair-ai/emotion"
DATASET_CONFIG = "split"

LABEL_ID_TO_NAME = {
    0: "sadness",
    1: "joy",
    2: "love",
    3: "anger",
    4: "fear",
    5: "surprise",
}
LABEL_NAME_TO_ID = {name: idx for idx, name in LABEL_ID_TO_NAME.items()}

PIPELINE_PATH = MODELS_DIR / "emotion_pipeline.joblib"
METRICS_PATH = OUTPUTS_DIR / "m4_metrics.json"
LATENCY_LOG_PATH = OUTPUTS_DIR / "m5_latency_log.csv"
EXPERIMENTS_LOG_PATH = OUTPUTS_DIR / "m6_experiments.csv"
