# Real-Time Mood & Alert Pulse — ELC Assessment (`dair-ai/emotion`)

4-member repository for the **Real-Time Data Analysis** ELC assignment (Modules 1–6), based on `Assessment Module ELC.pdf` (group limit: maximum 5 members).

- **Primary modality:** Textual Data (`dair-ai/emotion` on Hugging Face, `"split"` config: `train` 16,000 / `validation` 2,000 / `test` 2,000; 6 classes: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`).
- **Module 2 note:** Preprocessing is required for **all four modalities** (Text, Image, Audio, EEG/ECG — any 2 techniques each).

## 4-Way Ownership (SubGroup: `3P13`)

| Member | Name & Roll No. | Modules Owned | Files to Implement | Role Guide |
|---|---|---|---|---|
| **Member 1** (Data & Core Engineering Lead) | **Utkarsh Choudhary** (`1024160079`) | Module 1 (EDA ✅), Module 2 (**Text** ✅), Report Technical Assembly *(shared system with Prerna)* | `src/m1_eda.py`, `src/preprocess_text.py`, `report/ELC_Final_Report.pdf` | — |
| **Member 2** (Image Preprocessing & Report Co-Lead) | **Prerna Garg** (`1024160066`) | Module 2 (**Image**), Report Writing/Formatting & PDF Consolidation *(shared system with Utkarsh)* | `src/m2_image.py`, `report/ELC_Final_Report.pdf` | [`docs/GUIDE_MEMBER2_PRERNA.md`](docs/GUIDE_MEMBER2_PRERNA.md) |
| **Member 3** (Modeling & Evaluation Lead) | **Abhinav** (`1024160080`) | Module 2 (**Audio**), Module 3A (TF-IDF + ML), Module 4 (Metrics + Curve + Errors) | `src/m2_audio.py`, `src/m3_train.py`, `src/m4_evaluate.py` | [`docs/GUIDE_MEMBER3_ABHINAV.md`](docs/GUIDE_MEMBER3_ABHINAV.md) |
| **Member 4** (Deployment, Experiments & QA Lead) | **Rohin** (`TBD`) | Module 2 (**EEG/ECG**), Module 5 (Streamlit Live Pulse), Module 6 (3 Experiments), Final PDF QA | `src/m2_ecg.py`, `app/streamlit_app.py`, `src/m6_experiments.py` | [`docs/GUIDE_MEMBER4_ROHIN.md`](docs/GUIDE_MEMBER4_ROHIN.md) |

## Quick Setup (Each Machine)

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_setup.py
```

## Module 2 Sample Files Contract

Place the three tiny secondary-modality samples in `data/raw/` and log every source in `data/raw/README.md`:
- `data/raw/sample_image.jpg` (or `.png`) — **Prerna** *(shared workstation with Utkarsh)*
- `data/raw/sample_audio.wav` — **Abhinav**
- `data/raw/sample_ecg.csv` — **Rohin** *(auto-generated via `python scripts/prepare_ecg_sample.py`)*

## Folder Layout

```text
ELC_Activity/
├── Assessment Module ELC.pdf   # Original assignment handout (do not modify)
├── README.md                   # This file
├── TEAM_HANDOFF.md             # Shared data/model/CSV contracts
├── requirements.txt            # CPU-only dependencies
├── .gitignore
├── docs/
│   ├── GUIDE_MEMBER2_PRERNA.md # Role guide & checklist for Prerna
│   ├── GUIDE_MEMBER3_ABHINAV.md# Role guide & checklist for Abhinav
│   └── GUIDE_MEMBER4_ROHIN.md  # Role guide & checklist for Rohin
├── scripts/
│   ├── check_setup.py          # One-command environment & folder verifier
│   └── prepare_ecg_sample.py   # Reproducible MIT-BIH record 208 ECG generator
├── data/
│   ├── raw/                    # Tiny sample files for Module 2 (Image/Audio/ECG) + README.md
│   └── processed/              # Cleaned train/val/test CSVs from preprocess_text.py
├── models/                     # Saved emotion_pipeline.joblib
├── outputs/                    # Generated plots, CSV logs, metrics JSON, screenshots
├── src/
│   ├── config.py               # Shared team metadata, dataset name, label map, paths
│   ├── m1_eda.py               # Module 1 EDA (completed)
│   └── preprocess_text.py      # Module 2 Text reusable preprocessor (completed)
├── app/                        # Module 5 Streamlit dashboard (Rohin)
└── report/
    └── cover_page_template.md  # Pre-filled Page 1 template (all 4 members)
```

## Guardrails

1. Both `src/m3_train.py` (Abhinav) and `app/streamlit_app.py` (Rohin) **must** import `preprocess_text()` from `src/preprocess_text.py` (prevents train/serving skew).
2. Fit vectorizers/models **only** on the `train` split (prevents data leakage).
3. Record all metrics, class counts, and latencies straight from script outputs in `outputs/` — never estimate or hardcode.
4. Confirm 5 fixed rows from `data/processed/test.csv` produce identical predictions in `m4_evaluate.py` (Abhinav) and `app/streamlit_app.py` (Rohin).
