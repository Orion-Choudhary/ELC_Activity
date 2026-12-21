# Team Handoff & Shared Contracts — SubGroup `3P13` (4 Members)

Project: **Real-Time Mood & Alert Pulse** (`dair-ai/emotion`)

> **Detailed Role Guides & Agent Briefs (Start Here!):**
> - **Member 1 — Utkarsh Choudhary (`1024160079`):** Module 1 EDA ✅, Module 2 Text ✅, Report Technical Assembly *(shared system with Prerna)*.
> - **Member 2 — Prerna Garg (`1024160066`):** read [`docs/GUIDE_MEMBER2_PRERNA.md`](docs/GUIDE_MEMBER2_PRERNA.md) *(shared system with Utkarsh — zero cross-machine dependency)*.
> - **Member 3 — Abhinav (`1024160080`):** read [`docs/GUIDE_MEMBER3_ABHINAV.md`](docs/GUIDE_MEMBER3_ABHINAV.md)
> - **Member 4 — Rohin (`TBD`):** read [`docs/GUIDE_MEMBER4_ROHIN.md`](docs/GUIDE_MEMBER4_ROHIN.md)
>
> **Current Status:** `src/m1_eda.py` (Module 1) and `src/preprocess_text.py` (Module 2 Text) are **implemented, verified, and pushed on `main`**. Prerna, Abhinav, and Rohin are all unblocked to start immediately.

Every file path, column name, and artifact below matches `src/config.py` so Utkarsh, Prerna, Abhinav, and Rohin can work in parallel with zero merge or integration surprises.

## 1. Environment Setup

- **Utkarsh & Prerna** share the same workstation using the existing Conda environment `ELC` (Python `3.11.15`, all `14/14` packages already installed and verified).
- **Abhinav & Rohin** should create a Python 3.11 virtual environment (or Conda env) on their own machines and install `requirements.txt`:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/check_setup.py
```

## 2. Shared Data & Model Contracts

### A. Processed Dataset (`Utkarsh` → `Abhinav` & `Rohin`)
- **Files:** `data/processed/train.csv` (`16,000`), `data/processed/val.csv` (`2,000`), `data/processed/test.csv` (`2,000`) — generated locally via `python src/preprocess_text.py`.
- **Columns:**
  - `text` — original raw tweet string
  - `clean_text` — output of `preprocess_text(text)`
  - `label` — integer `0`..`5` matching `src/config.py` (`LABEL_ID_TO_NAME`)
  - `label_name` — string emotion (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`)
- **Reusable function:** `from src.preprocess_text import preprocess_text`
  - Signature: `preprocess_text(text: str) -> str`
  - **Rule:** Both `src/m3_train.py` (Abhinav) and `app/streamlit_app.py` (Rohin) must call this exact function — do not copy-paste regexes.

### B. Trained Pipeline (`Abhinav` → `Rohin`)
- **Model file:** `models/emotion_pipeline.joblib`
- **Expected interface:** `scikit-learn` `Pipeline([("tfidf", TfidfVectorizer(...)), ("clf", LogisticRegression(...))])`
  - Input: iterable of `clean_text` strings (e.g., `[preprocess_text(raw_text)]`)
  - Output: `.predict(...)` returns integer class IDs `0`..`5`; `.predict_proba(...)` returns 6-column probabilities aligned with `LABEL_ID_TO_NAME`
- **Evaluation outputs:** `outputs/m4_metrics.json`, `outputs/m4_confusion_matrix.png`, `outputs/m4_learning_curve.png`, `outputs/m4_misclassifications.csv`, `outputs/m4_parity_check.json`
- **Written note:** Module 3A requires a **6–8 line short note** (`outputs/m3_short_note.md`).

### C. Live App & Exploration (`Rohin` → `Utkarsh & Prerna` for PDF)
- **App entrypoint:** `app/streamlit_app.py` (`streamlit run app/streamlit_app.py`)
- **Latency log:** `outputs/m5_latency_log.csv` with columns:
  `timestamp,source,raw_len_chars,preprocess_ms,infer_ms,total_ms,predicted_label,confidence`
- **Experiments log:** `outputs/m6_experiments.csv` covering all 3 Module 6 experiments (collect at least 2 real-world sentences from Utkarsh, Prerna, Abhinav, and Rohin each)
- **Parity test (before final PDF):** run the first 5 rows of `data/processed/test.csv` through `preprocess_text()` + `emotion_pipeline.joblib` and verify exact match against Abhinav's `outputs/m4_parity_check.json`.
- **Written note:** Module 5 requires a **6–8 line analysis** (`outputs/m5_deployment_note.md`) covering speed, lag/delay, stability in real-time, and deployment challenges.

## 3. Module 2 Four-Modality Ownership

| Modality | Sample File in `data/raw/` | Owner | Script | Output Plot |
|---|---|---|---|---|
| **Text** (primary) | _(auto-loaded via `dair-ai/emotion`)_ | **Utkarsh** ✅ | `src/preprocess_text.py` ✅ | `outputs/m2_text_before_after.png` ✅ |
| **Image** | `sample_image.jpg` (or `.png`) | **Prerna** *(shared system w/ Utkarsh)* | `src/m2_image.py` | `outputs/m2_image_before_after.png` |
| **Audio** | `sample_audio.wav` | **Abhinav** | `src/m2_audio.py` | `outputs/m2_audio_before_after.png` |
| **EEG/ECG** | `sample_ecg.csv` | **Rohin** | `src/m2_ecg.py` | `outputs/m2_ecg_before_after.png` |

> Log the source/license of each sample file inside `data/raw/README.md`.

## 4. What Everyone Delivers for `report/ELC_Final_Report.pdf` (Compiled by Utkarsh & Prerna, QA by Rohin)
1. Working script(s) under `src/` or `app/`
2. Clean before/after plots & screenshots in `outputs/`
3. Actual printed metrics/tables in `outputs/*.json` / `outputs/*.csv` (never estimated)
4. Original written observations + required 6–8 line notes (Module 3A: Abhinav; Module 5: Rohin)
5. Page 1 cover details in `report/cover_page_template.md` (add Rohin's roll number before final PDF export)
