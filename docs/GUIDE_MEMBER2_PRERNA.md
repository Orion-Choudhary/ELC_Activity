# Role Guide & Agent Brief — Member 2: Prerna Garg (`1024160066`)
## Project: Real-Time Mood & Alert Pulse (`dair-ai/emotion`) | SubGroup `3P13`

> **For Prerna & your AI agent:** Read this entire file before writing code. You share the same workstation and `ELC` Conda environment (`Python 3.11.15`) as Utkarsh, so there are zero cross-machine sync issues between Member 1 and Member 2. Follow the goals strictly in order (`Goal 0 → Goal 3`).

---

## 1. Full Project Context (4-Member Roster, SubGroup `3P13`)

We are completing **Assessment Modules 1–6** from `Assessment Module ELC.pdf` (Faculty Facilitators: Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj; max group size 5):
- **Member 1 — Utkarsh Choudhary (`1024160079`):** Module 1 EDA ✅, Module 2 Text ✅, Report Technical Assembly *(shared workstation with Prerna)*.
- **Member 2 — Prerna Garg (`1024160066`):** Module 2 (**Image**), Report Writing/Formatting/Visuals & Consolidated PDF Export *(shared workstation with Utkarsh)*.
- **Member 3 — Abhinav (`1024160080`):** Module 2 (**Audio**), Module 3A (**ML Feature Extraction & Model Building**), Module 4 (**Model Evaluation & Performance Analysis**).
- **Member 4 — Rohin (`TBD`):** Module 2 (**EEG/ECG**), Module 5 (**Streamlit Real-Time Deployment**), Module 6 (**AI Exploration Experiments**), Final PDF QA.

---

## 2. Hard Rules & Do-Not-Touch Boundaries

1. **DO NOT edit** `src/config.py`, `src/preprocess_text.py`, `src/m1_eda.py`, `src/m2_audio.py`, `src/m3_train.py`, `src/m4_evaluate.py`, `src/m2_ecg.py`, `app/streamlit_app.py`, or `src/m6_experiments.py`.
2. **No invented numbers:** Every image dimension, pixel mean/std, SNR/PSNR, or dataset statistic placed in the report must come directly from `outputs/*.json` or `outputs/*.csv`.
3. **Keep Image preprocessing clean & interpretable:** One crisp script `src/m2_image.py` operating on one real sample image in `data/raw/sample_image.jpg` (or `.png`). Do not download large image datasets.

---

## 3. Mini Goal-Based Checklist (Follow Strictly in Order)

### Goal 0 — Shared Workstation Check (Ready Right Now!)
- [ ] Verify the shared `ELC` Conda environment (`Python 3.11.15` — already has `pillow`, `opencv-python-headless`, `matplotlib`, `numpy`, `scipy`):
  ```powershell
  & "C:\Users\utkbu\.conda\envs\ELC\python.exe" scripts/check_setup.py
  ```
- [ ] Place a real sample image (e.g., an original phone photo or open-licensed image — slightly colorful or low-light/noisy works great to showcase denoising) at `data/raw/sample_image.jpg` (or `.png`).
- [ ] Record its exact source/license in `data/raw/README.md`.

### Goal 1 — Module 2 (Image Preprocessing) → `src/m2_image.py`
*PDF p. 5 requires **any two** of: resizing and normalization of pixel values, converting to grayscale, removing noise using filters (Gaussian/Median), image augmentation (rotation, flip, brightness adjustments).*
- [ ] Build `src/m2_image.py` loading `data/raw/sample_image.(jpg/jpeg/png)` via OpenCV / Pillow.
- [ ] Apply **at least 2** (recommended all 4 cleanly in a 2×3 visual grid) techniques:
  1. **Resize & normalize** pixels to a standard target (e.g., `256 × 256`, scaled to `[0.0, 1.0]`).
  2. **Convert to grayscale** (explicit luminance channel).
  3. **Denoise** with Gaussian & Median filters (compare kernel smoothing and quantify pixel variance / Laplacian sharpness before vs. after).
  4. **Data augmentation** (horizontal flip + small rotation / brightness shift).
- [ ] Save a clean multi-panel before/after figure to `outputs/m2_image_before_after.png` and exact quantitative stats (original vs. resized shape, channels, dtype, min/max/mean/std before & after normalization, Laplacian variance before & after filtering) to `outputs/m2_image_summary.json`.
- [ ] Send **2–3 of your own real-world text sentences** (with intended emotion label) to **Rohin** for Module 6 Experiment #2.

### Goal 2 — Report Co-Lead: Structure & Visual Assembly (With Utkarsh)
- [ ] Start from `report/cover_page_template.md` — confirm **Page 1** clearly lists all **4 members' names, roll numbers (add Rohin's roll number once confirmed), SubGroup `3P13`**, and Faculty Facilitators.
- [ ] Assemble the consolidated report draft covering all 6 modules in order, pulling verified numbers strictly from `outputs/*.json` and `outputs/*.csv` and embedding plots/screenshots from `outputs/*.png`:
  - **Module 1:** Utkarsh's `outputs/m1_eda_summary.json` + 4 `m1_*.png` plots.
  - **Module 2 (All 4 Modalities):** Text (`m2_text_*`, Utkarsh) + Image (`m2_image_*`, Prerna) + Audio (`m2_audio_*`, Abhinav) + EEG/ECG (`m2_ecg_*`, Rohin).
  - **Module 3A:** Abhinav's `m3_cv_ablation.json`, `m3_top_features.csv`, and required **6–8 line short note** (`m3_short_note.md`).
  - **Module 4:** Abhinav's `m4_metrics.json`, `m4_confusion_matrix.png`, `m4_learning_curve.png`, `m4_misclassifications.csv`.
  - **Module 5:** Rohin's live screenshots (`m5_screenshot_*.png`), architecture diagram, `m5_latency_log.csv` summary table, and required **6–8 line evaluation** (`m5_deployment_note.md`).
  - **Module 6:** Rohin's `m6_experiments.csv`, `m6_perturbation_shifts.png`, and `m6_observations.md`.
- [ ] Export the final clean PDF to `report/ELC_Final_Report.pdf` and hand off to **Rohin** for Goal 5 Final QA.

### Goal 3 — Verify & Push (On Shared Workstation With Utkarsh)
- [ ] Run `python src/m2_image.py` and confirm `outputs/m2_image_before_after.png` and `outputs/m2_image_summary.json` are generated cleanly.
- [ ] Commit & push `src/m2_image.py`, `data/raw/README.md`, `outputs/m2_image_*`, and final report assets to `origin/main`.
