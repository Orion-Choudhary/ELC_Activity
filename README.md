# Real-Time Mood & Alert Pulse — ELC Assessment (`dair-ai/emotion`)

3-member repository scaffold for the **Real-Time Data Analysis** ELC assignment (Modules 1–6), based on `Assessment Module ELC.pdf`.

- **Primary modality:** Textual Data (`dair-ai/emotion` on Hugging Face, `"split"` config: `train` 16,000 / `validation` 2,000 / `test` 2,000; 6 classes: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`).
- **Module 2 note:** Preprocessing is required for **all four modalities** (Text, Image, Audio, EEG/ECG — any 2 techniques each).

## 3-Way Ownership (SubGroup: `3P13`)

| Member | Name & Roll No. | Modules Owned | Files to Implement |
|---|---|---|---|
| **Member 1** (Data & Report Lead) | **Utkarsh Choudhary** (`1024160079`) | Module 1 (EDA), Module 2 (**Text** + **Image**), PDF Cover Page & Consolidation | `src/m1_eda.py`, `src/preprocess_text.py`, `src/m2_image.py`, `report/ELC_Final_Report.pdf` |
| **Member 2** (Modeling & Eval Lead) | **Abhinav** (`1024160080`) | Module 2 (**Audio**), Module 3A (TF-IDF + ML), Module 4 (Metrics + Curve + Errors) | `src/m2_audio.py`, `src/m3_train.py`, `src/m4_evaluate.py` |
| **Member 3** (Deployment, Experiments & QA) | **Prerna Garg** (`1024160066`) | Module 2 (**EEG/ECG**), Module 5 (Streamlit Live Pulse), Module 6 (3 Experiments), Final QA | `src/m2_ecg.py`, `app/streamlit_app.py`, `src/m6_experiments.py` |

## Quick Setup (Each Teammate)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_setup.py
```

## Module 2 Sample Files Contract

Place the three tiny secondary-modality samples in `data/raw/` and log every source in `data/raw/README.md`:
- `data/raw/sample_image.jpg` (or `.png`) — Utkarsh
- `data/raw/sample_audio.wav` — Abhinav
- `data/raw/sample_ecg.csv` — Prerna

## Folder Layout

```text
ELC_Activity/
├── Assessment Module ELC.pdf   # Original assignment handout (do not modify)
├── README.md                   # This file
├── requirements.txt            # CPU-only dependencies
├── .gitignore
├── scripts/
│   └── check_setup.py          # One-command environment & folder verifier
├── data/
│   ├── raw/                    # Tiny sample files for Module 2 (Image/Audio/ECG) + README.md
│   └── processed/              # Cleaned train/val/test CSVs from preprocess_text.py
├── models/                     # Saved emotion_pipeline.joblib
├── outputs/                    # Generated plots, CSV logs, metrics JSON, screenshots
├── src/
│   └── config.py               # Shared team metadata, dataset name, label map, paths
├── app/                        # Module 5 Streamlit dashboard
└── report/
    └── cover_page_template.md  # Pre-filled Page 1 template (names, roll nos, subgroup)
```

## Guardrails

1. Both `src/m3_train.py` and `app/streamlit_app.py` **must** import `preprocess_text()` from `src/preprocess_text.py` (prevents train/serving skew).
2. Fit vectorizers/models **only** on the `train` split (prevents data leakage).
3. Record all metrics, class counts, and latencies straight from script outputs in `outputs/` — never estimate or hardcode.
4. Confirm 5 fixed rows from `data/processed/test.csv` produce identical predictions in `m4_evaluate.py` and `app/streamlit_app.py`.
