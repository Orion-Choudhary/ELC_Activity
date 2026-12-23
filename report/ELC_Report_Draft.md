# Real-Time Data Analysis — ELC Assessment Report

## Real-Time Mood & Alert Pulse (Streaming Textual Emotion Analysis)

- **Activity Title:** Real-Time Data Analysis (Assessment Modules 1–6)
- **Primary Modality:** Textual Data (`dair-ai/emotion`, Hugging Face)
- **SubGroup:** `3P13`
- **Faculty Facilitators:** Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj
- **Repository:** `https://github.com/Orion-Choudhary/ELC_Activity.git`

### Group Members

| S. No. | Name | Roll Number | SubGroup | Role & Assigned Modules |
|---:|---|---|---|---|
| 1 | **Utkarsh Choudhary** | `1024160079` | `3P13` | Member 1 — Data & Core Engineering Lead (Module 1 EDA, Module 2: Text, Report Technical Assembly) |
| 2 | **Prerna Garg** | `1024160066` | `3P13` | Member 2 — Image Preprocessing & Report Co-Lead (Module 2: Image, Report Formatting & PDF Assembly) |
| 3 | **Abhinav** | `1024160080` | `3P13` | Member 3 — Modeling & Evaluation Lead (Module 2: Audio, Module 3A, Module 4) |
| 4 | **Rohin** | `[TODO: Add Roll No.]` | `3P13` | Member 4 — Deployment, Experiments & QA Lead (Module 2: EEG/ECG, Module 5, Module 6, Final PDF QA) |

> **Draft Status Note:** Sections for **Module 1**, **Module 2 (Text, Image, Audio)**, **Module 3A**, and **Module 4** are complete and populated strictly from verified repository outputs. Sections marked `[PENDING — ROHIN]` will be filled in immediately after Rohin pushes `src/m2_ecg.py`, `app/streamlit_app.py`, `src/m6_experiments.py`, and confirms his roll number for Page 1.

---

<div style="page-break-after: always;"></div>

## Table of Contents & System Architecture

1. System Architecture & Real-Time Context
2. Module 1 — Exploration & Analysis of Real-Time Data Modalities (`dair-ai/emotion`)
3. Module 2 — Preprocessing Data for All Four Modalities (Text, Image, Audio, EEG/ECG)
4. Module 3A — Feature Extraction & Machine Learning Model Building
5. Module 4 — Model Evaluation & Performance Analysis
6. Module 5 — Deployment & Real-Time Implementation *(Pending — Rohin)*
7. Module 6 — AI Exploration Experiments *(Pending — Rohin)*
8. Conclusion, Limitations & References

### System Architecture

Our system processes incoming social-media-style text messages through one shared preprocessing module (`src/preprocess_text.py`) and one frozen `scikit-learn` pipeline (`models/emotion_pipeline.joblib`), keeping training and real-time serving mathematically identical:

```mermaid
flowchart LR
    A["Incoming Stream / User Text\n(Live UI or Test Replay)"] --> B["Shared Preprocessor\nsrc/preprocess_text.py"]
    B --> C["TF-IDF Vectorizer\n(1,2)-gram, sublinear TF\n17,702 features"]
    C --> D["Logistic Regression\nC=4.0, class_weight='balanced'\n6 emotion classes"]
    D --> E["Live Dashboard (Streamlit)\nProbs + Top Words +\nRolling Window & Spike Alert"]
```

**Batch vs. Stream Processing Context:** In Modules 1–4, the `dair-ai/emotion` splits are processed in batch mode for exploratory analysis, cross-validation, and offline evaluation. In Module 5, the exact same preprocessing and linear inference functions operate event-by-event on simulated live streams and interactive user messages, tracking rolling emotion windows, latency (`preprocess_ms` and `infer_ms`), and spike alerts for `anger`/`fear`.

---

## Module 1 — Exploration & Analysis of Real-Time Data Modalities

**Owner:** Utkarsh Choudhary (`1024160079`) | **Code:** `src/m1_eda.py` | **Data Summary:** `outputs/m1_eda_summary.json`

### 1.1 Modality & Dataset Description

| Attribute | Value |
|---|---|
| **Dataset Name** | `dair-ai/emotion` (`"split"` configuration) |
| **Source Link** | https://huggingface.co/datasets/dair-ai/emotion |
| **Data Modality** | Textual Data |
| **Total Records** | **20,000** (`train`: `16,000`, `validation`: `2,000`, `test`: `2,000`) |
| **Key Features** | `text` (string message), `label` (integer `0–5` mapped to `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`) |
| **Problem Domain** | Social media emotion recognition / real-time mood & alert monitoring |

### 1.2 Class Distribution, Entropy & Hygiene Audit

| Emotion Class | Label ID | Train Count (%) | Validation Count (%) | Test Count (%) |
|---|---:|---:|---:|---:|
| `sadness` | `0` | 4,666 (29.16%) | 550 (27.50%) | 581 (29.05%) |
| `joy` | `1` | 5,362 (33.51%) | 704 (35.20%) | 695 (34.75%) |
| `love` | `2` | 1,304 (8.15%) | 178 (8.90%) | 159 (7.95%) |
| `anger` | `3` | 2,159 (13.49%) | 275 (13.75%) | 275 (13.75%) |
| `fear` | `4` | 1,937 (12.11%) | 212 (10.60%) | 224 (11.20%) |
| `surprise` | `5` | 572 (3.57%) | 81 (4.05%) | 66 (3.30%) |
| **Total** | — | **16,000** | **2,000** | **2,000** |

- **Class imbalance & Shannon entropy:** Max/min ratio is **`9.37x`** (`train`), **`8.69x`** (`validation`), and **`10.53x`** (`test`). Train entropy is **`H(Y) = 2.2723` bits** (normalized **`0.8791`** vs. uniform `log2(6) = 2.5850` bits), proving Accuracy alone can mask minority-class failures and motivating **Macro F1** and class weighting.
- **Missing values, duplicates & overlap audit:** `0` nulls and `0` empty strings across all splits. `train` contains `31` duplicate texts (`30` with conflicting labels) and `validation` contains `2` conflicting duplicates (`test` has `0`). Cross-split exact-text overlaps: `train ∩ val = 5`, `train ∩ test = 11`, `val ∩ test = 3` (re-checked explicitly in Module 4).
- **Surface audit (`train`):** `0` rows with uppercase letters, `0` with digits, `0` with punctuation, and **`201` rows** containing stripped HTML/URL artifacts (`http`, `www`, or `href`, e.g., `"a href http twitter"`).

![Class Distribution](../outputs/m1_class_distribution.png)

### 1.3 Word Frequency & Stopword Identification (`train`)

- **Total tokens:** `306,661` (`15,212` unique tokens).
- **NLTK English stopword share:** `157,012` tokens (**`51.2%`** of the corpus).
- **Top 5 stopwords:** `i` (`25,859`), `and` (`9,589`), `to` (`8,972`), `the` (`8,370`), `a` (`6,200`).
- **Top 5 non-stopwords:** `feel` (`11,183`), `feeling` (`5,112`), `like` (`2,908`), `im` (`2,430`), `really` (`942`).

![Word and Stopword Frequency](../outputs/m1_word_and_stopword_freq.png)

### 1.4 Mutual Information Token Analysis (`train`)

Binary-presence Mutual Information $I(w; Y)$ highlights strongly emotion-specific tokens: `amazed` (`0.018945` bits, $\chi^2 = 1671.05$), `impressed` (`0.018062` bits, $\chi^2 = 1589.37$), `weird` (`0.017189` bits), `strange` (`0.016804` bits), `overwhelmed` (`0.016270` bits), `curious` (`0.015037` bits), `surprised` (`0.014285` bits), and `terrified` (`0.012416` bits).

![Mutual Information Tokens](../outputs/m1_mutual_information_tokens.png)

### 1.5 Sample Sentence Analysis (One Representative Per Class, `train`)

| Class | Sample Text | Words | Chars |
|---|---|---:|---:|
| `sadness` | `"i didnt feel humiliated"` | 4 | 23 |
| `joy` | `"i have been with petronas for years i feel that petronas has performed well and made a huge profit"` | 19 | 98 |
| `love` | `"i am ever feeling nostalgic about the fireplace i will know that it is still on the property"` | 18 | 92 |
| `anger` | `"im grabbing a minute to post i feel greedy wrong"` | 10 | 48 |
| `fear` | `"i feel as confused about life as a teenager or as jaded as a year old man"` | 17 | 73 |
| `surprise` | `"ive been taking or milligrams or times recommended amount and ive fallen asleep a lot faster but i also feel like so funny"` | 23 | 122 |

### 1.6 Text Length Distribution (`train`)

- **Word count:** min `2`, p25 `11.0`, median **`17.0`**, mean **`19.17`**, p75 `25.0`, p95 `41.0`, max `66`, std `10.99`, skewness **`0.957`** (moderately right-skewed).
- **Character count:** min `7`, median `86.0`, mean `96.85`, p95 `207.05`, max `300`, std `55.9`.

![Text Length Distribution](../outputs/m1_text_length_distribution.png)

**Observations:** The dataset is compact, well-structured, and free of null values, yet exhibits three subtle properties that directly drive downstream engineering: severe class imbalance (`9.37x` in `train`), `51.2%` stopword volume, and legacy scraping artifacts (apostrophe-less contractions like `im`/`didnt` plus `201` rows of stripped HTML fragments). Crucially, there is **no `neutral` class**, which means downstream predictions always map inputs onto one of six emotions.

---

## Module 2 — Preprocessing Data for All Four Modalities

Per *Assessment Module ELC.pdf* (p. 5), preprocessing is implemented across **all four** modalities (Text, Image, Audio, and EEG/ECG), with at least two listed techniques per modality.

### 2.1 Textual Data (Primary Modality) — Utkarsh Choudhary (`1024160079`)

**Code:** `src/preprocess_text.py` | **Summary:** `outputs/m2_text_summary.json`

**Techniques applied:**
1. **Lowercasing, URL/mention/hashtag stripping, punctuation removal, and apostrophe-unified contraction expansion** (aligning live `"I didn't"` with dataset `"didnt"` → `"did not"`).
2. **Negation-preserving stopword removal + HTML scraper artifact stripping** (keeping `no`, `nor`, `not`, `never`, `against`, `but`, `however`, `without`, `cannot` and stripping `href`, `http`, `www`, `src`, `img`, `rel`, `bookmark`, etc.).

**Empirical Justification (5-Fold Stratified CV on `train`, `LogisticRegression(C=2.0)`):**
- Keeping all stopwords diluted bigram TF-IDF norms (**`0.8356` Acc / `0.7609` Macro F1**).
- Naive NLTK stopword removal achieved `0.8882` Acc / `0.8392` Macro F1 while dropping `"not"`/`"no"`.
- Verb + noun WordNet lemmatization hurt performance (**`0.8745` Acc / `0.8172` Macro F1**) by collapsing emotional adjectives/participles (`terrified`/`terrifying`).
- Our chosen pipeline achieved **`0.8894` Acc / `0.8404` Macro F1** (best accuracy, best Macro F1, lowest variance) with `0` empty rows across all splits.

**Quantitative Effect (`train`):** Mean tokens dropped from **`19.166` → `9.391`** (**`51.0%` token reduction**); unique tokens: `15,212 → 15,025`.

| Raw Input | Preprocessed Output (`preprocess_text()`) |
|---|---|
| `"i didnt feel humiliated"` | `"not feel humiliated"` |
| `"i feel so dazed a href http twitter"` | `"feel dazed twitter"` |
| `"I can't believe this worked!! Check https://example.com #excited"` | `"not believe worked check"` |
| `"i am not happy about what happened yesterday"` | `"not happy happened yesterday"` |

![Module 2 Text Before vs After](../outputs/m2_text_before_after.png)

### 2.2 Image Data — Prerna Garg (`1024160066`)

**Sample:** `data/raw/sample_image.png` via `scripts/prepare_image_sample.py` (`scipy.datasets.face(gray=False)`, derived from https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor) | **Code:** `src/m2_image.py` | **Summary:** `outputs/m2_image_summary.json`

**Techniques applied (all 4 PDF-listed options):**
1. **Resizing & Normalization:** `768×1024×3` (`uint8`, `0–255`, mean `110.163`, std `57.508`) → `256×256×3` (`INTER_AREA`, `float32`, `[0.0, 1.0]`, mean `0.432`, std `0.2184`) — **`91.67%`** element count reduction.
2. **Grayscale Conversion:** `256×256` luminance channel (`Laplacian Var = 3014.88`).
3. **Gaussian (`3×3`, `σ=1.0`) vs. Median (`3×3`) Denoising:**
   - Real image sharpness retention: Gaussian drops Laplacian variance to **`176.75`** (`-94.14%`); Median retains **`593.89`** (`-80.30%`).
   - Controlled `4%` salt-and-pepper noise test (`seed=42`): Noisy = **`19.36 dB`** → Gaussian `3×3` = **`24.31 dB`** vs. Median `3×3` = **`25.98 dB`** (**`+1.67 dB`** edge-preserving advantage). At `5×5`, Median over-smooths high-frequency fur detail (`24.06 dB` vs. Gaussian `24.34 dB`), illustrating the practical importance of kernel sizing.
4. **Augmentation:** Horizontal flip + `+15°` rotation (reflect border) + `1.20×` brightness (`mean = 131.761`, `std = 64.378`).

![Module 2 Image Before vs After](../outputs/m2_image_before_after.png)

### 2.3 Audio Data — Abhinav (`1024160080`)

**Sample:** `data/raw/sample_audio.wav` (LibriSpeech `libri1` / `5703-47212-0000.ogg`, *The Ashiel Mystery* read by Garth Comira, CC-BY-4.0, via `librosa.example('libri1')`) | **Code:** `src/m2_audio.py` | **Summary:** `outputs/m2_audio_summary.json`

**Techniques applied (3 techniques):**
1. **Mono Conversion, Resampling & Silence Trimming (`top_db=25`):** `22,050 Hz` (`10.0 s`, `220,500` samples) → `16,000 Hz` (`9.472 s`, `151,552` samples; trimmed **`0.528 s` / `5.28%`** silence).
2. **4th-Order Zero-Phase Butterworth Bandpass Filter (`80–7500 Hz`):** RMS energy `0.114875 → 0.107196`, peak amplitude `0.778656 → 0.76741`.
3. **Log-Mel Spectrogram & MFCC Extraction:** `n_fft=512`, `hop_length=160` → Mel-spectrogram shape **`(64, 948)`** and MFCC shape **`(13, 948)`**.

![Module 2 Audio Before vs After](../outputs/m2_audio_before_after.png)

### 2.4 EEG/ECG Signal Data — Rohin (`[TODO: Add Roll No.]`)

> **[PENDING — ROHIN]** Sample data is ready (`python scripts/prepare_ecg_sample.py`, MIT-BIH Arrhythmia Database record 208, lead MLII, 360 Hz, 21,600 samples / 60 s). Insert `src/m2_ecg.py` methodology, `outputs/m2_ecg_before_after.png`, `outputs/m2_ecg_summary.json` metrics, and observations here.

---

## Module 3A — Feature Extraction & Machine Learning Model Building

**Owner:** Abhinav (`1024160080`) | **Code:** `src/m3_train.py` | **Outputs:** `outputs/m3_cv_ablation.json`, `outputs/m3_top_features.csv`, `outputs/m3_short_note.md`

### 3.1 Pipeline & Hyperparameter Ablation (`train` 5-Fold Stratified CV Only)

`Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)), ("clf", LogisticRegression(max_iter=2000, random_state=42))])` produces **`17,702` features** fit strictly on `train.csv` (`16,000` rows).

| `C` | `class_weight` | CV Accuracy | CV Macro Precision | CV Macro Recall | CV Macro F1 | CV Weighted F1 |
|---:|---|---:|---:|---:|---:|---:|
| `0.5` | `none` | 0.8312 ± 0.0024 | 0.8821 | 0.6734 | 0.7250 ± 0.0093 | 0.8169 |
| `1.0` | `none` | 0.8739 ± 0.0050 | 0.8898 | 0.7662 | 0.8094 ± 0.0112 | 0.8683 |
| `2.0` | `none` | 0.8894 ± 0.0022 | 0.8894 | 0.8079 | 0.8404 ± 0.0075 | 0.8864 |
| `4.0` | `none` | 0.8954 ± 0.0023 | 0.8869 | 0.8253 | 0.8511 ± 0.0087 | 0.8932 |
| `0.5` | `balanced` | 0.8909 ± 0.0058 | 0.8410 | 0.8975 | 0.8628 ± 0.0062 | 0.8927 |
| `1.0` | `balanced` | 0.8973 ± 0.0063 | 0.8483 | 0.8936 | 0.8666 ± 0.0078 | 0.8989 |
| `2.0` | `balanced` | 0.9011 ± 0.0044 | 0.8544 | 0.8897 | 0.8692 ± 0.0063 | 0.9023 |
| **`4.0`** | **`balanced`** *(selected)* | **0.9037 ± 0.0041** | **0.8601** | **0.8857** | **0.8710 ± 0.0076** | **0.9045** |

Balanced weighting vs. best unweighted (`C=4.0`): **`+0.0083` Accuracy**, **`+0.0199` Macro F1**, **`+0.0604` Macro Recall**, **`-0.0268` Macro Precision**.

### 3.2 Top Positive Weighted Features per Class (Interpretability)

| Emotion | Top 5 Weighted TF-IDF Features (Coefficient) |
|---|---|
| `sadness` | `melancholy` (`5.93`), `punished` (`5.89`), `lethargic` (`5.88`), `disturbed` (`5.71`), `troubled` (`5.66`) |
| `joy` | `pleasant` (`5.25`), `popular` (`5.24`), `innocent` (`5.21`), `resolved` (`5.15`), `successful` (`5.08`) |
| `love` | `caring` (`9.83`), `sympathetic` (`9.75`), `supportive` (`9.37`), `loving` (`9.36`), `longing` (`9.26`) |
| `anger` | `dangerous` (`8.39`), `fucked` (`7.96`), `greedy` (`7.88`), `offended` (`7.85`), `irritable` (`7.79`) |
| `fear` | `terrified` (`9.17`), `shaken` (`9.16`), `reluctant` (`8.53`), `vulnerable` (`8.28`), `pressured` (`8.19`) |
| `surprise` | `amazed` (`13.66`), `impressed` (`13.56`), `curious` (`12.88`), `surprised` (`12.82`), `shocked` (`11.87`) |

*(Note: Full top-15 per class stored in `outputs/m3_top_features.csv`. High `surprise` weights reflect `class_weight="balanced"` amplifying the rare 572-row class — also explaining why `"amazing"` (`+9.37`) triggers `joy → surprise` errors in Module 4.)*

### 3.3 Required Short Note (Module 3A, 7 Lines)

> We extracted sublinear word unigram and bigram TF-IDF features (`ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`) from the cleaned `clean_text` column, producing a 17,702-feature sparse matrix fit strictly on the 16,000-row `train` split.
> TF-IDF upweights emotion-specific keywords (e.g., *melancholy*, *terrified*, *amazed*) while downweighting ubiquitous terms, and bigrams preserve negation cues like `not happy` that flip emotional polarity in linear classifiers.
> Using 5-fold Stratified CV on `train`, we tuned `LogisticRegression` over `C` in `[0.5, 1.0, 2.0, 4.0]` and `class_weight` in `[None, "balanced"]`.
> Balancing class weights directly countered the 9.37x class imbalance, lifting CV Macro Recall by +6.04 points (0.8253 to 0.8857) and CV Macro F1 by +1.99 points (0.8511 to 0.8710) while only trading -2.68 points of Macro Precision.
> The winning model (`C=4.0`, `class_weight="balanced"`) achieved **Validation Accuracy = 0.9100** (**Macro F1 = 0.8805**, Weighted F1 = 0.9107).
> On the unseen 2,000-row `test` split, it achieved **Test Accuracy = 0.8955** (**Macro F1 = 0.8606**, Weighted F1 = 0.8974), and **0.8994 Accuracy / 0.8658 Macro F1** on the 1,989 leakage-clean test rows excluding the 11 train/test overlaps.
> Learning curves show mild variance (final CV train-val gap of 0.0831 Accuracy and 0.1108 Macro F1), and error analysis confirms most mistakes occur between semantically overlapping pairs such as `joy` vs. `love` (49 errors) and `sadness` vs. `anger` (20 errors).

---

## Module 4 — Model Evaluation & Performance Analysis

**Owner:** Abhinav (`1024160080`) | **Code:** `src/m4_evaluate.py` | **Outputs:** `outputs/m4_metrics.json`, `outputs/m4_misclassifications.csv`, `outputs/m4_parity_check.json`

### 4.1 Overall Performance Summary

| Split | Rows | Accuracy | Precision (Macro / Weighted) | Recall (Macro / Weighted) | F1-Score (Macro / Weighted) |
|---|---:|---:|---:|---:|---:|
| **Validation** | 2,000 | **0.9100** | 0.8686 / 0.9128 | 0.8955 / 0.9100 | **0.8805** / 0.9107 |
| **Unseen Test** | 2,000 | **0.8955** | 0.8419 / 0.9025 | 0.8875 / 0.8955 | **0.8606** / 0.8974 |
| **Leakage-Clean Test** *(excl. 11 overlaps)* | 1,989 | **0.8994** | 0.8478 / 0.9059 | 0.8922 / 0.8994 | **0.8658** / 0.9011 |

### 4.2 Per-Class Test Performance (`n = 2,000`)

| Emotion | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| `sadness` | 0.9434 | 0.9174 | 0.9302 | 581 |
| `joy` | 0.9437 | 0.8921 | 0.9172 | 695 |
| `love` | 0.7216 | 0.8805 | 0.7932 | 159 |
| `anger` | 0.8715 | 0.9127 | 0.8917 | 275 |
| `fear` | 0.9043 | 0.8438 | 0.8730 | 224 |
| `surprise` | 0.6667 | 0.8788 | 0.7582 | 66 |

Excluding the 11 `train ∩ test` overlaps **raised** test metrics (`0.8955 → 0.8994` Acc), confirming those overlaps did not inflate generalization.

![Module 4 Confusion Matrix](../outputs/m4_confusion_matrix.png)

### 4.3 Training vs. Validation Learning Curve & Fit Diagnosis

Computed via 5-fold Stratified CV on `train` across sizes `[1920, 4095, 6272, 8448, 10624, 12800]`:
- **Accuracy:** Train `0.9923 → 0.9868`, Val `0.7928 → 0.9037`, final train–val gap **`0.0831`** (*slight overfitting / mild variance*).
- **Macro F1:** Train `0.9910 → 0.9820`, Val `0.7545 → 0.8712`, final train–val gap **`0.1108`** (*moderate overfitting*).
- Validation scores continue rising monotonically up to `12,800` rows, showing the model still benefits from additional data and tighter regularization (`C` tuning) for minority classes.

![Module 4 Learning Curve](../outputs/m4_learning_curve.png)

### 4.4 Unseen Test Misclassification Analysis (`209` Errors / `10.45%`)

- **Top confusion pairs:** `joy → love` (`49`), `sadness → anger` (`20`), `love → joy` (`14`), `fear → surprise` (`14`), `anger → sadness` (`12`), `sadness → joy` (`12`), `joy → surprise` (`11`), `fear → sadness` (`11`), `sadness → fear` (`10`), `fear → anger` (`8`).
- **Notable error examples (`outputs/m4_misclassifications.csv`):**
  1. `"i feel so amazing musicjuzz"` (`joy → surprise`, conf `0.9877`) — balanced class weights give `amazing` a large `surprise` coefficient (`9.37`).
  2. `"i feel that passionate about"` (`joy → love`, conf `0.9764`) — genuine lexical overlap between `joy` and `love`.
  3. `"i didn t mean to get angry with you bommie ..."` (`sadness → anger`, conf `0.8959`) — **data-cleaning edge case discovered in error review:** a subset of raw `dair-ai/emotion` tweets split contractions with a space (`"didn t"`, `"don t"`, `"wasn t"`), bypassing `CONTRACTION_MAP` (`"didnt"`/`"dont"`/`"wasnt"`). NLTK then strips `"didn"` and `"t"`, removing the negation cue.

### 4.5 Local Cross-Machine Parity Verification

Re-running `src/m3_train.py` locally on the Utkarsh/Prerna workstation reproduced all 5 rows in `outputs/m4_parity_check.json` with **identical `clean_text`**, **identical predicted classes**, and maximum probability difference **`4.98e-07`** (below `1e-6`).

---

## Module 5 — Deployment & Real-Time Implementation

> **[PENDING — ROHIN]** Populate from `app/streamlit_app.py`, `outputs/m5_latency_log.csv` (min/median/p95/max/mean `preprocess_ms`, `infer_ms`, `total_ms`, and throughput), `outputs/m5_screenshot_*.png`, architecture notes, and the required **6–8 line evaluation** (`outputs/m5_deployment_note.md`).

---

## Module 6 — AI Exploration Experiments

> **[PENDING — ROHIN + ALL 4 TEAMMATES' SENTENCES]** Populate from `src/m6_experiments.py`, `outputs/m6_experiments.csv`, `outputs/m6_perturbation_shifts.png`, and `outputs/m6_observations.md`:
> - **Experiment 1:** Unexpected inputs (neutral factual sentences, sarcasm, technical logs, mixed emotions).
> - **Experiment 2:** Real-world sentences written by Utkarsh, Prerna, Abhinav, and Rohin.
> - **Experiment 3:** Single-condition perturbations (emojis, slang/Hinglish, ALL CAPS/punctuation, negation flips, typos).

---

## Conclusion, Limitations & References

### Key Verified Limitations (To Expand After Module 5 & 6)
1. **No `neutral` class** in `dair-ai/emotion` — dry/factual messages are forced into one of 6 emotions.
2. **Space-split contractions** (`"don t"`, `"didn t"`, `"wasn t"`) in raw tweets bypass `CONTRACTION_MAP` and lose negation cues.
3. **Emoji & punctuation removal** drops visual sentiment cues on modern live text (tested quantitatively in Module 6).
4. **Moderate variance on minority classes** (`Macro F1` train–val gap `0.1108`, `surprise` test precision `0.6667`).

### References
1. **Primary Dataset:** `dair-ai/emotion` (`"split"` config), Hugging Face Datasets — https://huggingface.co/datasets/dair-ai/emotion
2. **ECG Sample (Module 2):** Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng in Med and Biol 20(3):45–50 (2001), `doi:10.13026/C2F305`, record 208 (lead MLII, via `scipy.datasets.electrocardiogram()`).
3. **Image Sample (Module 2):** `scipy.datasets.face(gray=False)`, derived from https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor
4. **Audio Sample (Module 2):** LibriSpeech excerpt `libri1` (`5703-47212-0000.ogg`, *The Ashiel Mystery* read by Garth Comira, CC-BY-4.0) via `librosa.example('libri1')` — https://librosa.org/data/audio/5703-47212-0000.ogg
5. **Assignment Handout:** `Assessment Module ELC.pdf` (Faculty Facilitators: Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj).
