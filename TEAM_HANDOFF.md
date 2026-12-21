# Phase 0 Team Handoff — SubGroup `3P13`

Project: **Real-Time Mood & Alert Pulse** (`dair-ai/emotion`)

> **Detailed Role Guides & Agent Briefs (Start Here!):**
> - **Member 2 — Abhinav (`1024160080`):** read [`docs/GUIDE_MEMBER2_ABHINAV.md`](docs/GUIDE_MEMBER2_ABHINAV.md)
> - **Member 3 — Prerna Garg (`1024160066`):** read [`docs/GUIDE_MEMBER3_PRERNA.md`](docs/GUIDE_MEMBER3_PRERNA.md)
>
> **Status:** `src/m1_eda.py` (Module 1) and `src/preprocess_text.py` (Module 2 Text) are **implemented, verified, and pushed on `main`**. Both Abhinav and Prerna are completely unblocked for their Module 2 scripts, and Abhinav is unblocked to build Modules 3A & 4 immediately after running `python src/preprocess_text.py`.

Every file path, column name, and artifact below matches `src/config.py` so Utkarsh, Abhinav, and Prerna can work in parallel with zero merge or integration surprises.

## 1. Environment Setup (All 3 Members)

On Utkarsh's laptop, an existing Conda environment `ELC` (Python `3.11.15`) already exists. Abhinav and Prerna should create a Python 3.11 virtual environment (or Conda env) and install `requirements.txt`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_setup.py
```

## 2. Shared Data & Model Contracts

### A. Processed Dataset (`Utkarsh` → `Abhinav` & `Prerna`)
- **Files:** `data/processed/train.csv`, `data/processed/val.csv`, `data/processed/test.csv`
- **Columns:**
  - `text` — original raw tweet string
  - `clean_text` — output of `preprocess_text(text)`
  - `label` — integer `0`..`5` matching `src/config.py` (`LABEL_ID_TO_NAME`)
  - `label_name` — string emotion (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`)
- **Reusable function:** `from src.preprocess_text import preprocess_text`
  - Signature: `preprocess_text(text: str) -> str`
  - **Rule:** Both `src/m3_train.py` (Abhinav) and `app/streamlit_app.py` (Prerna) must call this exact function — do not copy-paste regexes.

### B. Trained Pipeline (`Abhinav` → `Prerna`)
- **Model file:** `models/emotion_pipeline.joblib`
- **Expected interface:** `scikit-learn` `Pipeline([("tfidf", TfidfVectorizer(...)), ("clf", LogisticRegression(...))])`
  - Input: iterable of `clean_text` strings (e.g., `[preprocess_text(raw_text)]`)
  - Output: `.predict(...)` returns integer class IDs `0`..`5`; `.predict_proba(...)` returns 6-column probabilities aligned with `LABEL_ID_TO_NAME`
- **Evaluation outputs:** `outputs/m4_metrics.json`, `outputs/m4_confusion_matrix.png`, `outputs/m4_learning_curve.png`, `outputs/m4_misclassifications.csv`
- **Written note:** Module 3A requires a **6–8 line short note** (features extracted, why they help, actual accuracy).

### C. Live App & Exploration (`Prerna` → `Utkarsh` for PDF)
- **App entrypoint:** `app/streamlit_app.py` (`streamlit run app/streamlit_app.py`)
- **Latency log:** `outputs/m5_latency_log.csv` with columns:
  `timestamp,source,raw_len_chars,preprocess_ms,infer_ms,total_ms,predicted_label,confidence`
- **Experiments log:** `outputs/m6_experiments.csv` covering all 3 Module 6 experiments (collect at least 1–2 real-world/tricky inputs from Utkarsh, Abhinav, and Prerna each)
- **Parity test (before final PDF):** run 5 fixed rows from `data/processed/test.csv` through both `m4_evaluate.py` and `app/streamlit_app.py` — predictions and probabilities must match.
- **Written note:** Module 5 requires a **6–8 line analysis** covering speed, lag/delay, stability in real-time, and deployment challenges.

## 3. Module 2 Secondary Sample Files (in `data/raw/`)

| Modality | Filename | Owner | Script | Output Plot |
|---|---|---|---|---|
| **Text** (primary) | _(auto-loaded via `dair-ai/emotion`)_ | Utkarsh | `src/preprocess_text.py` | `outputs/m2_text_before_after.png` |
| **Image** | `sample_image.jpg` (or `.png`) | Utkarsh | `src/m2_image.py` | `outputs/m2_image_before_after.png` |
| **Audio** | `sample_audio.wav` | Abhinav | `src/m2_audio.py` | `outputs/m2_audio_before_after.png` |
| **EEG/ECG** | `sample_ecg.csv` | Prerna | `src/m2_ecg.py` | `outputs/m2_ecg_before_after.png` |

> Log the source/license of each sample file inside `data/raw/README.md`.

## 4. What Each Member Sends Back to Utkarsh for `report/ELC_Final_Report.pdf`
1. Working script(s) under `src/` or `app/`
2. Clean before/after plots & screenshots in `outputs/`
3. Actual printed metrics/tables (never estimated)
4. Their own short written observations (in their own words) + required 6–8 line notes (Module 3A: Abhinav; Module 5: Prerna)
5. Page 1 details already pre-filled in `report/cover_page_template.md`
