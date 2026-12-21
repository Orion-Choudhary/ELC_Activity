# Role Guide & Agent Brief — Member 3: Abhinav (`1024160080`)
## Project: Real-Time Mood & Alert Pulse (`dair-ai/emotion`) | SubGroup `3P13`

> **For Abhinav & your AI agent:** Read this entire file before writing a single line of code. Follow the goals strictly in order (`Goal 0 → Goal 4`). Do **not** invent numbers, do **not** change shared contracts, and do **not** spiral into deep learning/BERT or extra datasets.

---

## 1. Full Project Context (4-Member Roster, SubGroup `3P13`)

We are completing **Assessment Modules 1–6** from `Assessment Module ELC.pdf` (Faculty Facilitators: Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj; max group size 5):
- **Member 1 — Utkarsh Choudhary (`1024160079`):** Module 1 (EDA) ✅, Module 2 Text ✅, Report Technical Assembly *(shared workstation with Prerna)*.
- **Member 2 — Prerna Garg (`1024160066`):** Module 2 (**Image**), Report Writing/Formatting & PDF Consolidation *(shared workstation with Utkarsh)*.
- **Member 3 — Abhinav (`1024160080`):** Module 2 (**Audio**), Module 3A (**ML Feature Extraction & Model Building**), Module 4 (**Model Evaluation & Performance Analysis**).
- **Member 4 — Rohin (`TBD`):** Module 2 (**EEG/ECG**), Module 5 (**Streamlit Real-Time Deployment**), Module 6 (**AI Exploration Experiments**), Final PDF QA.

### Verified Dataset Facts (`dair-ai/emotion`, `"split"` config)
- **Splits:** `train = 16,000` | `validation = 2,000` | `test = 2,000` (Total = `20,000` rows; `0` nulls; `0` empty rows after cleaning).
- **6 Emotion Classes (`src/config.py` → `LABEL_ID_TO_NAME`):**
  `0: sadness` (`29.16%`), `1: joy` (`33.51%`), `2: love` (`8.15%`), `3: anger` (`13.49%`), `4: fear` (`12.11%`), `5: surprise` (`3.58%`).
- **Imbalance:** `9.37x` max/min ratio in `train` (`10.53x` in `test`), Shannon entropy $H(Y) = 2.2723$ bits ($H_{\text{norm}} = 0.8791$). Because of this imbalance, **Macro F1** and per-class Precision/Recall/F1 are mandatory alongside Accuracy.
- **Already Proven Text Preprocessing (`src/preprocess_text.py`):**
  - Lowercases, strips live URLs/mentions/hashtags, unifies apostrophes, expands contractions (`didnt`/`didn't` → `did not`), preserves negations (`not`, `no`, `never`, `but`, etc.), strips NLTK stopwords + 201-row HTML scraper artifacts (`href`, `http`, `www`, `src`, `img`).
  - Proven via 5-fold Stratified CV on `train` (`LogisticRegression(C=2.0)` + `(1,2)`-gram sublinear TF-IDF): **`Acc = 0.8894 ± 0.0022`**, **`Macro F1 = 0.8404 ± 0.0075`** (beating naive stopword removal, beating keeping all stopwords by `+7.95` pts Macro F1, and beating verb+noun lemmatization by `+2.32` pts Macro F1).

---

## 2. Hard Rules & Do-Not-Touch Boundaries (Prevent Inconsistencies)

1. **DO NOT edit** `src/config.py`, `src/preprocess_text.py`, `src/m1_eda.py`, `src/m2_image.py`, or any `outputs/m1_*` / `outputs/m2_text_*` / `outputs/m2_image_*` files.
2. **DO NOT rewrite text preprocessing.** Use the `clean_text` column produced by `python src/preprocess_text.py` (or call `from src.preprocess_text import preprocess_text`).
3. **Zero Data Leakage:** Fit `TfidfVectorizer` and your classifier **only** on `data/processed/train.csv`. Never `.fit()` on `val.csv` or `test.csv`. Select hyperparameters using `train` CV or `val.csv`, and touch `test.csv` **once** for final unseen evaluation.
4. **Frozen Model Contract (Rohin depends on this!):**
   - Save your final `scikit-learn` `Pipeline` to `PIPELINE_PATH` (`models/emotion_pipeline.joblib`, imported from `src/config.py`).
   - Pipeline steps **must** be named `("tfidf", TfidfVectorizer(...))` and `("clf", LogisticRegression(...))` (so Rohin can inspect `pipe.named_steps["tfidf"]` and `pipe.named_steps["clf"].coef_` to show **top contributing words** live in Streamlit!).
   - Input to `pipe.predict(X)` and `pipe.predict_proba(X)`: list/Series of `clean_text` strings (already passed through `preprocess_text()`).
   - Output: integer class IDs `0..5` matching `LABEL_ID_TO_NAME`, and 6-column probabilities from `.predict_proba()`.
5. **No invented numbers, no scope creep:** Do not add BERT/PyTorch/transformers or extra datasets. Every number in your JSON/notes must come directly from your script outputs.

---

## 3. Mini Goal-Based Checklist (Follow Strictly in Order)

### Goal 0 — Local Sync & Data Generation
- [ ] Pull latest `main`: `git pull origin main`
- [ ] Create/activate `.venv` (Python 3.11 recommended), install `requirements.txt`, and verify:
  ```powershell
  python scripts/check_setup.py
  ```
- [ ] Download NLTK stopwords if needed (`python -c "import nltk; nltk.download('stopwords')"`) and generate the shared processed splits locally:
  ```powershell
  python src/preprocess_text.py
  ```
- [ ] Confirm `data/processed/train.csv` (`16,000`), `val.csv` (`2,000`), and `test.csv` (`2,000`) exist.

### Goal 1 — Module 2 (Audio Preprocessing) → `src/m2_audio.py`
*PDF p. 5 requires **any two** of: noise reduction using filters, trimming/slicing audio clips, extracting MFCCs or spectrograms, converting stereo to mono & resampling.*
- [ ] Place a short `.wav` clip (e.g., 5–10 s of your own voice with a little start/end silence, or a CC0 `.wav`) at `data/raw/sample_audio.wav` (Windows Sound Recorder saves `.m4a`, so convert to `.wav`).
- [ ] Log exact source/license in `data/raw/README.md`.
- [ ] Build `src/m2_audio.py` applying **at least 2** (recommended 3) clean techniques using `librosa` + `scipy.signal`:
  1. Convert to mono & resample to `16,000 Hz` + trim leading/trailing silence (`librosa.effects.trim`).
  2. Apply a bandpass / high-pass noise-reduction filter (e.g., Butterworth bandpass `80–7500 Hz`).
  3. Extract Mel-spectrogram & MFCCs (`n_mfcc=13`).
- [ ] Save a clear multi-panel before/after plot to `outputs/m2_audio_before_after.png` (raw waveform vs. trimmed/filtered waveform + spectrogram/MFCCs) and summary stats to `outputs/m2_audio_summary.json` (original vs. new sample rate, duration, RMS energy, MFCC shape).

### Goal 2 — Module 3A (Feature Extraction & ML Model) → `src/m3_train.py`
*PDF p. 6 requires: (1) extract 1 meaningful feature set (TF-IDF), (2) apply 1 simple ML model (Logistic Regression / SVM / Decision Tree), (3) write a **6–8 line short note**.*
- [ ] Build `src/m3_train.py` loading `data/processed/train.csv` and `data/processed/val.csv`.
- [ ] Use `Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)), ("clf", LogisticRegression(...))])`.
- [ ] **Mathematically justify one small tuning choice on `train` CV only** (e.g., compare `C` in `[0.5, 1.0, 2.0, 4.0]` and `class_weight=None` vs `class_weight="balanced"` via 5-fold Stratified CV on `train`, optimizing **Macro F1** vs **Accuracy**, and log the full CV table to `outputs/m3_cv_ablation.json`).
  - *Watch-out:* `class_weight="balanced"` often boosts minority Recall (`surprise`, `love`) at the cost of overall Accuracy/Precision — document that exact trade-off honestly and pick the best-balanced winner!
- [ ] Refit the winning pipeline on full `train.csv` (`16,000` rows) and save to `models/emotion_pipeline.joblib`.
- [ ] Export the top 15 positive-weight TF-IDF features per emotion class to `outputs/m3_top_features.csv` (gives interpretability for the report!).
- [ ] Draft your **6–8 line short note** in `outputs/m3_short_note.md` answering the 3 exact PDF prompts: (a) what features were extracted, (b) why they help in learning, (c) actual validation/test accuracy & Macro F1.

### Goal 3 — Module 4 (Model Evaluation & Performance Analysis) → `src/m4_evaluate.py`
*PDF p. 7 requires: (1) Classification metrics (Accuracy, Precision, Recall, F1-Score, Confusion Matrix), (2) Training vs. Validation plot + overfitting/underfitting/well-balanced diagnosis, (3) Test on small unseen test set + generalization + misclassifications.*
- [ ] Build `src/m4_evaluate.py` loading `models/emotion_pipeline.joblib`, `train.csv`, `val.csv`, and `test.csv`.
- [ ] Compute and save to `outputs/m4_metrics.json`:
  - `validation` and `test`: Accuracy, Precision (macro & weighted), Recall (macro & weighted), F1-Score (macro & weighted), plus per-class classification report.
  - Also report a **leakage-clean check**: metrics on `test.csv` *excluding* the 11 rows that overlap with `train.csv` (documented in Module 1) so the report proves zero inflated generalization!
- [ ] Save normalized + raw-count **Confusion Matrix** heatmap on `test.csv` → `outputs/m4_confusion_matrix.png`.
- [ ] Generate **Training vs. Validation Learning Curve** using `sklearn.model_selection.learning_curve` (varying training fraction across 5-fold Stratified CV on `train`, plotting both Train & Val Accuracy/Macro-F1 with `±1 std` shaded bands) → `outputs/m4_learning_curve.png`. Diagnose clearly whether the model is **overfitting, underfitting, or well-balanced** based on the actual train–val gap.
- [ ] Export the top 20 high-confidence misclassifications from `test.csv` (`text`, `clean_text`, `true_label`, `pred_label`, `pred_confidence`) → `outputs/m4_misclassifications.csv`, and save **5 fixed parity rows** (first 5 rows of `test.csv` with predicted label + all 6 probabilities) → `outputs/m4_parity_check.json` so **Rohin** can verify exact parity in Streamlit.

### Goal 4 — Self-Check, Commit & Push (So Rohin Can Deploy!)
- [ ] Run end-to-end verification:
  ```powershell
  python src/m2_audio.py
  python src/m3_train.py
  python src/m4_evaluate.py
  ```
- [ ] Confirm all expected files exist:
  - `src/m2_audio.py`, `src/m3_train.py`, `src/m4_evaluate.py`
  - `models/emotion_pipeline.joblib` *(note: `.gitignore` ignores `models/*` — share `emotion_pipeline.joblib` directly with Rohin OR he can run `python src/m3_train.py` to reproduce it identically with `random_state=42`)*
  - `outputs/m2_audio_before_after.png`, `outputs/m2_audio_summary.json`
  - `outputs/m3_cv_ablation.json`, `outputs/m3_top_features.csv`, `outputs/m3_short_note.md`
  - `outputs/m4_metrics.json`, `outputs/m4_confusion_matrix.png`, `outputs/m4_learning_curve.png`, `outputs/m4_misclassifications.csv`, `outputs/m4_parity_check.json`
- [ ] Check `git status` (no `.venv/`, no `data/raw/*.wav`, no edits to Utkarsh's or Prerna's files), commit, and push to `origin/main`.
- [ ] Send **Rohin** **2–3 of your own real-world sentences** for Module 6 Experiment #2!
