# Role Guide & Agent Brief — Member 4: Rohin (`TBD`)
## Project: Real-Time Mood & Alert Pulse (`dair-ai/emotion`) | SubGroup `3P13`

> **For Rohin & your AI agent:** Read this entire file before writing a single line of code. Follow the goals strictly in order (`Goal 0 → Goal 5`). You can complete **Goals 0, 1, and the UI skeleton of Goal 2 immediately** without waiting for Abhinav's trained model.

---

## 1. Full Project Context (4-Member Roster, SubGroup `3P13`)

We are completing **Assessment Modules 1–6** from `Assessment Module ELC.pdf` (Faculty Facilitators: Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj; max group size 5):
- **Member 1 — Utkarsh Choudhary (`1024160079`):** Module 1 (EDA) ✅, Module 2 Text ✅, Report Technical Assembly *(shared workstation with Prerna)*.
- **Member 2 — Prerna Garg (`1024160066`):** Module 2 (**Image**), Report Writing/Formatting & PDF Consolidation *(shared workstation with Utkarsh)*.
- **Member 3 — Abhinav (`1024160080`):** Module 2 (**Audio**), Module 3A (**ML Feature Extraction & Model Building**), Module 4 (**Model Evaluation & Performance Analysis**).
- **Member 4 — Rohin (`TBD` — please share your roll number with Utkarsh & Prerna for Page 1!):** Module 2 (**EEG/ECG**), Module 5 (**Streamlit Real-Time Deployment**), Module 6 (**AI Exploration Experiments**), Final PDF QA.

### Verified Dataset & Shared Contracts
- **Dataset:** `dair-ai/emotion` (`"split"` config: `train = 16,000`, `val = 2,000`, `test = 2,000`; 6 classes in `src/config.py` → `LABEL_ID_TO_NAME`: `0: sadness`, `1: joy`, `2: love`, `3: anger`, `4: fear`, `5: surprise`).
- **Important dataset quirk (gold for Module 5 & Module 6!):** There is **NO `neutral` class** in `dair-ai/emotion`, so every factual/dry sentence is forced into one of the 6 emotions. Highlighting low-confidence predictions in the UI and testing neutral sentences in Module 6 is a major analytical win!
- **Shared Text Preprocessor (`src/preprocess_text.py`):**
  - Import and call `from src.preprocess_text import preprocess_text` on **every** live input before passing it to the model.
  - It handles live apostrophes (`"I didn't feel happy!!"` → `"not feel happy"`), strips URLs/mentions/hashtags/emojis/punctuation, preserves negations, and removes HTML artifacts.
- **Shared Trained Model (`models/emotion_pipeline.joblib`, built by Abhinav):**
  - `scikit-learn` `Pipeline([("tfidf", TfidfVectorizer(...)), ("clf", LogisticRegression(...))])`
  - Takes `[preprocess_text(raw_text)]`, returns `.predict(...)` (class ID `0..5`) and `.predict_proba(...)` (6 probabilities).
  - You can extract **top contributing words** for any live prediction directly from `tfidf.transform([clean])` multiplied by `clf.coef_[pred_class]` — super interpretable, fast, and zero extra libraries!

---

## 2. Hard Rules & Do-Not-Touch Boundaries (Prevent Inconsistencies)

1. **DO NOT edit** `src/config.py`, `src/preprocess_text.py`, `src/m1_eda.py`, `src/m2_image.py`, `src/m2_audio.py`, `src/m3_train.py`, or `src/m4_evaluate.py`.
2. **DO NOT copy-paste text cleaning regexes into Streamlit.** Always call `preprocess_text(raw_text)` from `src/preprocess_text.py`.
3. **Measure real latency — never estimate:** Use `time.perf_counter()` to time `preprocess_ms` and `infer_ms` separately on every live prediction and append them to `outputs/m5_latency_log.csv`.
4. **No scope creep:** Do not set up Kafka, Docker, cloud servers, or deep learning models. A crisp, local Streamlit real-time dashboard (`app/streamlit_app.py`) with simulated streaming + live user input + rolling-window alert satisfies PDF p. 8 completely and runs cleanly on CPU.
5. **No invented numbers:** Every latency stat, confidence score, and experiment output in the report must come directly from `outputs/m5_latency_log.csv` and `outputs/m6_experiments.csv`.

---

## 3. Mini Goal-Based Checklist (Follow Strictly in Order)

### Goal 0 — Local Sync & Sample Generation (Start Immediately!)
- [ ] Pull latest `main`: `git pull origin main`
- [ ] Create/activate `.venv` (Python 3.11 recommended), install `requirements.txt`, and verify:
  ```powershell
  python scripts/check_setup.py
  ```
- [ ] Generate your verified MIT-BIH ECG sample CSV (21,600 samples, 60 s at 360 Hz, PhysioNet record 208 via SciPy) and the processed text splits:
  ```powershell
  python scripts/prepare_ecg_sample.py
  python src/preprocess_text.py
  ```
- [ ] Share your **full name & roll number** with Utkarsh & Prerna so they can update `src/config.py` and `report/cover_page_template.md`.

### Goal 1 — Module 2 (EEG/ECG Preprocessing) → `src/m2_ecg.py` *(Unblocked Right Now!)*
*PDF p. 5 requires **any two** of: filtering noise (bandpass or notch filters), normalizing raw signal values, smoothing using moving averages, segmenting the signal into fixed-length windows.*
- [ ] Build `src/m2_ecg.py` loading `data/raw/sample_ecg.csv` (`time_s`, `ecg_mv`, `fs = 360.0 Hz`).
- [ ] Apply **at least 2** (recommended 3) clean signal-processing techniques using `scipy.signal`:
  1. **Bandpass + 60 Hz Notch filter** (e.g., 4th-order zero-phase Butterworth bandpass `0.5–40 Hz` via `filtfilt` to remove baseline wander & 60 Hz mains noise — *SciPy's docstring explicitly confirms 60 Hz mains noise in this record!*).
  2. **Z-score normalization** (`(x - mean) / std`) or **moving-average smoothing**.
  3. **Fixed-length window segmentation** (e.g., non-overlapping 2-second windows = `720` samples per window; report total windows created).
- [ ] Save a multi-panel before/after plot to `outputs/m2_ecg_before_after.png` (e.g., 0–10 s raw vs. filtered+normalized ECG + Welch power spectral density showing 60 Hz mains suppression + segmented window overlay) and summary stats to `outputs/m2_ecg_summary.json` (mean, std, RMS, peak-to-peak before/after, window count).

### Goal 2 — Module 5 (Streamlit Live Mood & Alert Pulse) → `app/streamlit_app.py`
*PDF p. 8 requires: (1) choose 1 deployment method (Streamlit web app / live dashboard), (2) simulate real-time data input + explain how data is received & processed, (3) run live & record latency, speed, response quality, (4) write a **6–8 line evaluation**.*
- [ ] Build `app/streamlit_app.py` (loads `models/emotion_pipeline.joblib` via `@st.cache_resource`; if the model file isn't present yet, display a clear message pointing to `python src/m3_train.py`).
- [ ] Include **two live input modes**:
  1. **Live Single-Message Analyzer:** user types any sentence → displays predicted emotion, all 6 class probabilities (bar chart), **low-confidence warning** if max probability `< 0.50` (handling the missing `neutral` class honestly), **top 5 contributing TF-IDF words** (`tfidf_val * clf.coef_[pred_class]`), and measured `preprocess_ms` / `infer_ms`.
  2. **Simulated Real-Time Stream:** replays unseen rows from `data/processed/test.csv` at a configurable pace (e.g., 0.1–1.0 s/event) into a **rolling window** (e.g., last 10 or 20 events), plotting live emotion counts over time and firing a visible **Spike Alert Banner** when `anger + fear` exceeds a configurable window threshold (demonstrating PDF p. 1 concepts: *ingestion, windowing, throughput, latency, anomaly detection*).
- [ ] Log every live/stream prediction to `outputs/m5_latency_log.csv` with exact columns:
  `timestamp,source,raw_len_chars,preprocess_ms,infer_ms,total_ms,predicted_label,confidence`
- [ ] **Run the Mandatory 5-Row Parity Check** once Abhinav's `models/emotion_pipeline.joblib` and `outputs/m4_parity_check.json` are ready: verify that running the first 5 rows of `data/processed/test.csv` through `preprocess_text()` + `emotion_pipeline.joblib` matches Abhinav's saved labels and probabilities to `1e-6`.
- [ ] Capture **2–3 clean screenshots** of the running dashboard (single prediction + live stream with rolling window & alert) into `outputs/m5_screenshot_*.png`.
- [ ] Compute summary latency stats (`count`, `min`, `median`, `p95`, `max`, `mean` in ms, plus events/sec throughput) and write your **6–8 line evaluation** in `outputs/m5_deployment_note.md` answering all 4 PDF prompts: (1) how fast does it respond, (2) any lag/delay (note Streamlit rerun overhead vs. pure model latency), (3) are predictions stable in real-time, (4) deployment challenges faced.

### Goal 3 — Module 6 (AI Exploration Experiments) → `src/m6_experiments.py`
*PDF p. 9 requires all **3** experiments with clear explanations of **why** the model behaved that way:*
- [ ] Build `src/m6_experiments.py` (calling `preprocess_text()` + `models/emotion_pipeline.joblib`) to run and log all 3 experiments cleanly to `outputs/m6_experiments.csv`:
  1. **Experiment 1 — Unexpected Inputs:** Test inputs outside `dair-ai/emotion`'s training distribution — e.g., dry neutral sentences (*"The meeting starts at 4 PM"*), sarcasm (*"Oh wonderful, another 3-hour power cut right before my deadline"*), technical error logs (*"NullPointerException at line 42"*), and mixed emotions. Analyze how it responds, whether predictions change, and **why** (no `neutral` class, lexical bag-of-words blindness to sarcasm).
  2. **Experiment 2 — Real-World Inputs From Your Environment:** Collect **at least 2 original sentences written by each of the 4 teammates** (Utkarsh, Prerna, Abhinav, Rohin — ~8–12 total) with each author's intended emotion as ground truth. Compare accuracy on teammate sentences vs. `dair-ai/emotion` test accuracy and note generalization gaps.
  3. **Experiment 3 — Modify One Condition & Observe Changes:** Take 5–6 clean base sentences and perturb **one condition at a time**:
     - Add emojis (`😭`, `🔥`, `😂`)
     - Add internet slang / Hinglish (`lowkey`, `fr`, `bruh`, `yaar`)
     - Change casing / punctuation (`ALL CAPS!!!`)
     - Flip negation (`"i feel happy"` → `"i do not feel happy"`)
     - Add minor typos (`"happpy"`, `"terrifed"`)
     Log base vs. perturbed prediction & confidence shift, and tie the *why* directly back to `src/preprocess_text.py` (e.g., emojis stripped → zero shift; typos become OOV → confidence drop; negation preserved → polarity flip!).
- [ ] Save a summary visual (e.g., confidence-shift bar chart) to `outputs/m6_perturbation_shifts.png` and brief written observations to `outputs/m6_observations.md`.

### Goal 4 — Commit & Push Your Work
- [ ] Run and verify:
  ```powershell
  python src/m2_ecg.py
  python src/m6_experiments.py
  streamlit run app/streamlit_app.py
  ```
- [ ] Check `git status` (no `.venv/`, no `data/raw/*.csv`, no edits to Utkarsh's, Prerna's, or Abhinav's files), commit, and push to `origin/main`.

### Goal 5 — Final PDF Quality Audit (Before Upload)
Once Utkarsh & Prerna compile `report/ELC_Final_Report.pdf`, verify every item before submission:
- [ ] Page 1 has **all 4 full names, roll numbers, and SubGroup `3P13`**: Utkarsh Choudhary (`1024160079`), Prerna Garg (`1024160066`), Abhinav (`1024160080`), Rohin (`<confirmed roll no.>`).
- [ ] All 6 modules are present and clearly labeled.
- [ ] Module 2 includes **all 4 modalities** (Text, Image, Audio, EEG/ECG), **≥2 techniques each**, with before/after plots.
- [ ] Module 3A includes the **6–8 line short note**.
- [ ] Module 4 includes classification metrics, Confusion Matrix, train-vs-val learning curve + fit diagnosis, and unseen `test` misclassifications.
- [ ] Module 5 includes live screenshots, architecture diagram, measured latency table, and the **6–8 line evaluation**.
- [ ] Module 6 includes all 3 experiments with *why* explanations.
- [ ] PDF renders cleanly with zero clipped code/images and original team-written prose.
