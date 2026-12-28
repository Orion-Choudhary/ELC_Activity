# Real-Time Data Analysis: ELC Assessment Report

## Mood & Alert Pulse (Real-Time Textual Emotion Stream)

- Activity: Real-Time Data Analysis (Assessment Modules 1 to 6)
- Primary modality: Textual Data (`dair-ai/emotion`, Hugging Face)
- SubGroup: `3P13`
- Faculty Facilitators: Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj
- Repository: https://github.com/Orion-Choudhary/ELC_Activity.git

### Group members

| S. No. | Name | Roll Number | SubGroup | Assigned modules |
|---:|---|---|---|---|
| 1 | Utkarsh Choudhary | `1024160079` | `3P13` | Module 1 EDA, Module 2 (Text), report assembly |
| 2 | Prerna Garg | `1024160066` | `3P13` | Module 2 (Image), report formatting and PDF export |
| 3 | Abhinav | `1024160080` | `3P13` | Module 2 (Audio), Module 3A (ML), Module 4 (Evaluation) |
| 4 | Rohin | `[TODO: Add Roll No.]` | `3P13` | Module 2 (ECG), Module 5 (Streamlit), Module 6 (Experiments), QA |

<div style="page-break-after: always;"></div>

## System architecture

The pipeline processes incoming short text messages through one shared text cleaner (`src/preprocess_text.py`) and one serialized `scikit-learn` pipeline (`models/emotion_pipeline.joblib`). Sharing the same preprocessing function across offline training and live serving prevents train/serve drift.

1. Ingestion: single typed messages, held-out `test.csv` replay, or captured English Bluesky Jetstream posts (`data/bluesky_demo_stream.csv`).
2. Cleaning: lowercasing, URL/mention/hashtag removal, apostrophe and space-split contraction normalization, negation-preserving stopword filtering, and HTML artifact removal.
3. Vectorization and scoring: sublinear word `(1, 2)`-gram TF-IDF (`17,753` features) followed by `CalibratedClassifierCV(LinearSVC(C=0.35, class_weight="balanced"), cv=3)`.
4. Live monitoring: Streamlit dashboard (`app/streamlit_app.py`) showing six-class probabilities, top positive feature weights, rolling window emotion counts, `anger + fear` spike alerts, and per-event `perf_counter()` latency logging.

In Modules 1 to 4, the `dair-ai/emotion` splits run in batch mode for exploration, cross-validation, and offline evaluation. In Module 5, the same cleaner and model score one event at a time with rolling windows and spike alerts.

## Module 1: Exploration and analysis of real-time data modalities

Code: `src/m1_eda.py` | Summary: `outputs/m1_eda_summary.json`

### Dataset overview

| Attribute | Value |
|---|---|
| Dataset name | `dair-ai/emotion` (`"split"` configuration) |
| Source URL | https://huggingface.co/datasets/dair-ai/emotion |
| Modality | Textual Data |
| Total records | 20,000 (`train`: 16,000, `validation`: 2,000, `test`: 2,000) |
| Features | `text` (string), `label` (integer 0 to 5: `sadness`, `joy`, `love`, `anger`, `fear`, `surprise`) |
| Domain | Social media emotion recognition and live alert monitoring |

### Class distribution and hygiene audit

| Emotion | Label ID | Train count (%) | Validation count (%) | Test count (%) |
|---|---:|---:|---:|---:|
| `sadness` | `0` | 4,666 (29.16%) | 550 (27.50%) | 581 (29.05%) |
| `joy` | `1` | 5,362 (33.51%) | 704 (35.20%) | 695 (34.75%) |
| `love` | `2` | 1,304 (8.15%) | 178 (8.90%) | 159 (7.95%) |
| `anger` | `3` | 2,159 (13.49%) | 275 (13.75%) | 275 (13.75%) |
| `fear` | `4` | 1,937 (12.11%) | 212 (10.60%) | 224 (11.20%) |
| `surprise` | `5` | 572 (3.57%) | 81 (4.05%) | 66 (3.30%) |
| Total | | 16,000 | 2,000 | 2,000 |

The class distribution has a max/min imbalance ratio of 9.37x in `train` (8.69x in `validation`, 10.53x in `test`) and a train Shannon entropy of 2.2723 bits (0.8791 normalized against uniform `log2(6) = 2.5850` bits). Because `surprise` makes up only 3.57% of training rows, Macro F1 and per-class metrics must accompany Accuracy.

All three splits have 0 null values and 0 empty strings. Exact duplicate text checks found 31 duplicates in `train` (30 with conflicting labels), 2 conflicting duplicates in `validation`, and 0 in `test`. Cross-split exact-text overlaps are `train ∩ val = 5`, `train ∩ test = 11`, and `val ∩ test = 3`. Surface inspection of `train` showed 0 rows with uppercase letters, 0 with digits, 0 with punctuation, and 201 rows containing stripped HTML/URL fragments such as `a href http twitter`.

![Class distribution](../outputs/m1_class_distribution.png)

### Word frequency, stopwords, and mutual information

The training split contains 306,661 total tokens and 15,212 unique tokens. NLTK English stopwords account for 157,012 tokens (51.2% of the corpus), led by `i` (25,859), `and` (9,589), `to` (8,972), `the` (8,370), and `a` (6,200). The most frequent non-stopwords are `feel` (11,183), `feeling` (5,112), `like` (2,908), `im` (2,430), and `really` (942).

![Word and stopword frequencies](../outputs/m1_word_and_stopword_freq.png)

Binary-presence mutual information $I(w; Y)$ on `train` ranks `amazed` (0.018945 bits, $\chi^2 = 1671.05$), `impressed` (0.018062 bits), `weird` (0.017189 bits), `strange` (0.016804 bits), `overwhelmed` (0.016270 bits), `curious` (0.015037 bits), `surprised` (0.014285 bits), and `terrified` (0.012416 bits) as the strongest single-word cues.

![Top tokens by mutual information](../outputs/m1_mutual_information_tokens.png)

### Sample sentences and text length distribution

| Class | Sample text from `train` | Words | Chars |
|---|---|---:|---:|
| `sadness` | "i didnt feel humiliated" | 4 | 23 |
| `joy` | "i have been with petronas for years i feel that petronas has performed well and made a huge profit" | 19 | 98 |
| `love` | "i am ever feeling nostalgic about the fireplace i will know that it is still on the property" | 18 | 92 |
| `anger` | "im grabbing a minute to post i feel greedy wrong" | 10 | 48 |
| `fear` | "i feel as confused about life as a teenager or as jaded as a year old man" | 17 | 73 |
| `surprise` | "ive been taking or milligrams or times recommended amount and ive fallen asleep a lot faster but i also feel like so funny" | 23 | 122 |

Training tweets range from 2 to 66 words (median 17.0, mean 19.17, std 10.99, p95 41.0, skewness 0.957) and from 7 to 300 characters (median 86.0, mean 96.85). The dataset contains no `neutral` label, so any classifier trained on it must assign one of the six emotion classes to every input.

![Text length distribution](../outputs/m1_text_length_distribution.png)

## Module 2: Preprocessing data for all four modalities

### Textual data (primary modality)

Code: `src/preprocess_text.py` | Summary: `outputs/m2_text_summary.json`

`preprocess_text()` applies lowercasing, URL/mention/hashtag removal, apostrophe unification, space-split contraction repair (`didn t`, `don t`, `can t`, `i m`, matching 1,331 train rows and modifying 835 cleaned rows), contraction expansion, negation-preserving stopword filtering (keeping `not`, `no`, `nor`, `never`, `against`, `but`, `however`, `without`, `cannot`), and HTML artifact stripping (`href`, `http`, `www`, `src`, `img`, `rel`, `bookmark`).

5-fold Stratified CV on `train` guided each step: keeping all stopwords diluted TF-IDF bigram norms (0.8356 Accuracy, 0.7609 Macro F1), and verb+noun WordNet lemmatization dropped Macro F1 to 0.8172 by collapsing emotional participles (`terrified` vs. `terrifying`). Our chosen pipeline lowered mean token length from 19.166 to 9.453 tokens (50.68% reduction) with 0 empty rows across all three splits.

| Raw text | Preprocessed text |
|---|---|
| "i didnt feel humiliated" | "not feel humiliated" |
| "i feel so dazed a href http twitter" | "feel dazed twitter" |
| "I can't believe this worked!! Check https://example.com #excited" | "not believe worked check" |
| "i am not happy about what happened yesterday" | "not happy happened yesterday" |

![Text preprocessing before and after](../outputs/m2_text_before_after.png)

### Image data

Sample: `data/raw/sample_image.png` (`scipy.datasets.face(gray=False)`, derived from https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor) | Code: `src/m2_image.py` | Summary: `outputs/m2_image_summary.json`

We applied all four listed image preprocessing operations:
1. Resizing and pixel normalization: `768x1024x3` (`uint8`, 0 to 255, mean 110.163, std 57.508) resized with `INTER_AREA` to `256x256x3` (`float32`, 0.0 to 1.0, mean 0.432, std 0.2184), cutting element count by 91.67%.
2. Grayscale luminance conversion: `256x256` single-channel image with Laplacian sharpness variance 3014.88.
3. Gaussian (`3x3`, sigma 1.0) vs. Median (`3x3`) denoising: on the clean grayscale image, Gaussian lowered Laplacian variance to 176.75 (-94.14%) while Median kept 593.89 (-80.30%). On a controlled 4% salt-and-pepper noise test (`seed=42`, noisy PSNR 19.36 dB), Median `3x3` reached 25.98 dB vs. Gaussian `3x3` at 24.31 dB (+1.67 dB). At `5x5`, Median dropped to 24.06 dB vs. Gaussian 24.34 dB because the larger window over-smoothed fine fur texture.
4. Augmentation: horizontal flip, +15 degree rotation with reflect borders, and 1.20x brightness scaling (mean pixel 131.761, std 64.378).

![Image preprocessing before and after](../outputs/m2_image_before_after.png)

### Audio data

Sample: `data/raw/sample_audio.wav` (LibriSpeech `libri1` / `5703-47212-0000.ogg`, CC-BY-4.0, via `librosa.example('libri1')`) | Code: `src/m2_audio.py` | Summary: `outputs/m2_audio_summary.json`

We applied three audio preprocessing steps:
1. Mono conversion, resampling from 22,050 Hz to 16,000 Hz, and silence trimming (`top_db=25`), reducing duration from 10.000 s (220,500 samples) to 9.472 s (151,552 samples, 5.28% silence removed).
2. 4th-order zero-phase Butterworth bandpass filtering (80 to 7500 Hz), changing RMS energy from 0.114875 to 0.107196 and peak amplitude from 0.778656 to 0.76741.
3. Log-Mel spectrogram (64 bands, shape `64 x 948`) and MFCC extraction (13 coefficients, shape `13 x 948`, `n_fft=512`, `hop_length=160`).

![Audio preprocessing before and after](../outputs/m2_audio_before_after.png)

### EEG/ECG signal data

Sample: `data/raw/sample_ecg.csv` (MIT-BIH Arrhythmia Database record 208, lead MLII, first 60 s = 21,600 samples at 360 Hz via `scipy.datasets.electrocardiogram()`) | Code: `src/m2_ecg.py` | Summary: `outputs/m2_ecg_summary.json`

We applied three signal preprocessing steps:
1. 4th-order zero-phase Butterworth bandpass filtering (0.5 to 40 Hz) followed by a 60 Hz IIR notch filter (`Q=30`). Raw mean/std/RMS (-0.1775 / 0.6780 / 0.7009 mV, peak-to-peak 5.505 mV) dropped to filtered mean/std/RMS (0.0013 / 0.3686 / 0.3686 mV, peak-to-peak 3.738 mV), and Welch power at 60 Hz fell by 68.48 dB.
2. Z-score standardization (mean `9.21e-18`, std 1.0, RMS 1.0, peak-to-peak 10.14).
3. Fixed-length window segmentation into 30 non-overlapping 2-second windows (720 samples per window).

![ECG preprocessing before and after](../outputs/m2_ecg_before_after.png)

## Module 3A: Feature extraction and machine learning model building

Code: `src/m3_train.py` | Outputs: `outputs/m3_cv_ablation.json`, `outputs/m3_top_features.csv`, `outputs/m3_short_note.md`

### 5-fold Stratified CV ablation (`train` only, `n = 16,000`)

All candidates use `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)` (`17,753` features fit strictly on `train`). We also tested a word + character `char_wb (3, 5)` `FeatureUnion`; equal-weight char n-grams lowered CV Macro F1 to 0.8619 and weighted char n-grams (`w=0.25`) reached 0.8732 at 7x the training cost, so pure word `(1, 2)`-gram TF-IDF stayed the winner.

| Model family | `C` | `class_weight` | CV Accuracy (gap) | CV Macro Prec | CV Macro Rec | CV Macro F1 (gap) |
|---|---:|---|---:|---:|---:|---:|
| `logistic_regression` | 1.0 | `none` | 0.8732 (0.0839) | 0.8891 | 0.7655 | 0.8088 (0.1225) |
| `logistic_regression` | 2.0 | `none` | 0.8896 (0.0948) | 0.8905 | 0.8082 | 0.8410 (0.1354) |
| `logistic_regression` | 4.0 | `none` | 0.8945 (0.0995) | 0.8847 | 0.8239 | 0.8494 (0.1417) |
| `logistic_regression` | 1.0 | `balanced` | 0.8969 (0.0637) | 0.8481 | 0.8940 | 0.8667 (0.0823) |
| `logistic_regression` | 2.0 | `balanced` | 0.9009 (0.0743) | 0.8542 | 0.8898 | 0.8692 (0.0984) |
| `logistic_regression` *(prior)* | 4.0 | `balanced` | 0.9036 (0.0832) | 0.8600 | 0.8857 | 0.8710 (0.1109) |
| `calibrated_linear_svc` | 0.25 | `balanced` | 0.9063 (0.0725) | 0.8796 | 0.8664 | 0.8721 (0.0992) |
| `calibrated_linear_svc` *(selected)* | 0.35 | `balanced` | **0.9078 (0.0757)** | **0.8809** | **0.8683** | **0.8738 (0.1038)** |
| `calibrated_linear_svc` | 0.50 | `balanced` | 0.9079 (0.0795) | 0.8799 | 0.8680 | 0.8731 (0.1097) |
| `calibrated_linear_svc` | 0.50 | `none` | 0.9083 (0.0803) | 0.8831 | 0.8650 | 0.8731 (0.1103) |

Upgrading from `LogisticRegression(C=4.0, balanced)` to `CalibratedClassifierCV(LinearSVC(C=0.35, balanced), cv=3)` raised CV Accuracy by +0.42 points, CV Macro Precision by +2.09 points, and CV Macro F1 by +0.28 points while lowering the Accuracy train-val gap by 0.75 points and the Macro F1 gap by 0.71 points.

### Required short note (Module 3A)

We extracted sublinear word unigram and bigram TF-IDF features (`ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`) from `clean_text`, producing a 17,753-feature sparse matrix fit only on the 16,000-row `train` split.
TF-IDF upweights emotion words like `melancholy`, `terrified`, and `amazed` while downweighting common terms, and bigrams keep negation pairs like `not happy` intact.
Using 5-fold Stratified CV on `train`, we compared `LogisticRegression` (`C` in `[1.0, 2.0, 4.0]`) and `CalibratedClassifierCV(LinearSVC)` (`C` in `[0.25, 0.35, 0.50]`) with unweighted and balanced class weights.
`CalibratedClassifierCV(LinearSVC(C=0.35, class_weight="balanced"), cv=3)` won CV Macro F1 at 0.8738 (CV Accuracy 0.9078, Macro Precision 0.8809), beating our prior `LogisticRegression(C=4.0, balanced)` baseline by +0.42 points in CV Accuracy, +2.09 points in Macro Precision, and +0.28 points in Macro F1 while cutting the CV Accuracy train-validation gap from 0.0832 to 0.0757.
On the 2,000-row validation split, the selected model reached 0.9065 Accuracy (0.8743 Macro F1, 0.9061 Weighted F1).
On the unseen 2,000-row test split, it reached 0.8985 Accuracy (0.8548 Macro F1, 0.8984 Weighted F1, 203 errors vs. 209 previously) and 0.9035 Accuracy (0.8619 Macro F1) on the 1,989 leakage-clean test rows excluding the 11 train/test overlaps.
Learning curves still show mild variance (final CV train-val gap of 0.0770 Accuracy and 0.1056 Macro F1), and remaining errors concentrate in semantically close pairs like `joy` vs. `love` and `sadness` vs. `anger`.

## Module 4: Model evaluation and performance analysis

Code: `src/m4_evaluate.py` | Outputs: `outputs/m4_metrics.json`, `outputs/m4_misclassifications.csv`, `outputs/m4_parity_check.json`

### Split performance and reconciliation against prior baseline

| Split | Rows | Accuracy | Macro Prec / Rec | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|
| Validation | 2,000 | 0.9065 | 0.8798 / 0.8695 | 0.8743 | 0.9061 |
| Unseen test (current `CalibLinearSVC`) | 2,000 | **0.8985** | **0.8623** / 0.8494 | 0.8548 | **0.8984** |
| Unseen test (prior `LogReg C=4.0`) | 2,000 | 0.8955 | 0.8419 / 0.8875 | 0.8606 | 0.8974 |
| Leakage-clean test (excl. 11 overlaps) | 1,989 | **0.9035** | **0.8686** / 0.8565 | 0.8619 | **0.9033** |

Compared with our earlier `LogisticRegression(C=4.0, balanced)` run, `CalibratedClassifierCV(LinearSVC(C=0.35, balanced))` raised unseen Test Accuracy by +0.30 points (203 errors vs. 209), Leakage-Clean Test Accuracy by +0.41 points (0.8994 to 0.9035), and Test Macro Precision by +2.04 points (0.8419 to 0.8623), trading -3.81 points of Test Macro Recall (-0.58 points Test Macro F1) for tighter precision and lower train-validation variance. Excluding the 11 `train ∩ test` overlaps raised test accuracy from 0.8985 to 0.9035, confirming those overlaps did not inflate generalization.

![Test confusion matrix](../outputs/m4_confusion_matrix.png)

### Learning curve and fit diagnosis

Five-fold Stratified CV learning curves over training sizes `[1920, 4095, 6272, 8448, 10624, 12800]` show Accuracy rising steadily with a final train-val gap of 0.0770 (slight overfitting / mild variance) and a Macro F1 gap of 0.1056 (moderate overfitting). Both gaps improved over the prior `LogisticRegression` gaps (0.0831 Accuracy and 0.1108 Macro F1).

![Training vs validation learning curve](../outputs/m4_learning_curve.png)

### Unseen test errors and parity verification

Across all 2,000 unseen test rows, 203 predictions were misclassified (10.15% error rate), mainly between semantically adjacent emotions (`joy` vs. `love`, `sadness` vs. `anger`, and `fear` vs. `surprise`). Running `python -m src.m5_live` verified that live preprocessing plus `models/emotion_pipeline.joblib` matches all 5 reference test labels and all 30 class probabilities in `outputs/m4_parity_check.json` within `1e-6`.

## Module 5: Deployment and real-time implementation

Code: `app/streamlit_app.py`, `app/pulse.html`, `app/pulse-prism.js`, `src/m5_live.py`, `scripts/capture_bluesky_sample.py` | Outputs: `outputs/m5_latency_log.csv`, `outputs/m5_bluesky_capture_summary.json`, `outputs/m5_deployment_note.md`

### Deployment design and hybrid real-time feed

We deployed the trained pipeline as a local Streamlit web application (`app/streamlit_app.py`) paired with a validated `@lucasmarkes/hairline` isometric figure (`hairline-pulse-prism.html`, verified by `validate.mjs`) in the header. The interface exposes three input modes:
1. Single message: scores typed text live and displays six-class probabilities, top 5 positive feature weights (extracted from mean calibrated LinearSVC coefficients), a low-confidence warning below 50%, and separate `preprocess_ms` and `infer_ms` timings.
2. Test stream: replays unseen rows from `data/processed/test.csv` into a configurable 10- or 20-event rolling window with an Altair trend chart and an `anger + fear` spike alert banner.
3. Live social feed (Bluesky Jetstream): replays real English public posts captured beforehand from Bluesky's official public WebSocket (`wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post`). From 1,291 live events (1,127 post creates), automated language, reply, length, and safety filters kept 69 posts, and manual classroom review removed 3 additional posts, leaving 57 safe public posts in `data/bluesky_demo_stream.csv` for reliable offline demo replay.

![Dashboard single message view](../outputs/m5_screenshot_single.png)

![Dashboard live stream and spike alert view](../outputs/m5_screenshot_stream.png)

![Dashboard low-confidence warning view](../outputs/m5_screenshot_uncertain.png)

### Measured latency and throughput (`outputs/m5_latency_log.csv`)

| Subset | Count | `preprocess_ms` (med / mean / max) | `infer_ms` (med / mean / max) | `total_ms` (min / med / p95 / max) |
|---|---:|---:|---:|---:|
| All logged (3 single, 30 test, 30 Bluesky) | 63 | 0.10 / 0.27 / 11.17 | 4.23 / 4.35 / 6.11 | 3.41 / 4.34 / 5.07 / 17.16 |
| Warm calls (excluding row 0 cold start) | 62 | 0.10 / 0.10 / 0.16 | 4.23 / 4.32 / 6.11 | 3.41 / 4.33 / 5.03 / 6.19 |

Pure pipeline throughput measured 197.0 events/s on held-out test rows (0.152 s for 30 rows) and 199.2 events/s on real Bluesky posts (0.151 s for 30 posts). On the 30 replayed Bluesky posts, predictions split into 18 `joy`, 6 `anger`, 4 `sadness`, 1 `love`, and 1 `fear`, with 6 of 30 posts (20%) falling below the 50% confidence threshold.

### Required deployment analysis (Module 5)

- The Streamlit app (`app/streamlit_app.py`) supports three modes: single typed messages, held-out `test.csv` replay, and a curated 57-post Bluesky Jetstream social feed (`data/bluesky_demo_stream.csv`).
- Every mode calls the same `preprocess_text()` function and cached `models/emotion_pipeline.joblib` pipeline, keeping all five reference labels and 30 probabilities within 1e-6 of offline evaluation.
- Across 63 logged predictions (3 single, 30 test stream, 30 Bluesky stream), total preprocessing plus inference took a median of 4.34 ms and a mean of 4.62 ms (min 3.41 ms, p95 5.07 ms, max 17.16 ms on the first cold-start call when NLTK loads stopwords).
- Excluding that single cold start, the 62 warm predictions averaged 4.42 ms total (0.10 ms median preprocessing, 4.23 ms median inference, max 6.19 ms).
- Pure pipeline throughput reached 197.0 events/s on held-out test rows and 199.2 events/s on real Bluesky posts; during interactive dashboard replay, configurable 0.1 s intervals and Altair chart redraws govern visible frame rate.
- Repeating the same positive sentence twice returned `joy` at 98.15% both times (5.07 ms and 5.23 ms), confirming deterministic inference.
- Factual inputs such as "The meeting starts at 4 PM" still receive an emotion label (`sadness`, 34.83%) because `dair-ai/emotion` has no neutral class; the UI flags any prediction under 50% confidence (6 of 30 Bluesky posts triggered this warning).
- Main deployment challenges were handling cold-start NLTK loading latency, filtering unsafe live social posts before classroom replay, and preventing Streamlit reruns from reloading the serialized model on every event.

## Module 6: AI exploration experiments

Code: `src/m6_experiments.py` | Outputs: `outputs/m6_experiments.csv`, `outputs/m6_observations.md`, `outputs/m6_perturbation_shifts.png`

### Experiment 1: Unexpected inputs

| Condition | Input | Predicted | Confidence |
|---|---|---|---:|
| Neutral | "The meeting starts at 4 PM." | `sadness` | 34.8% |
| Sarcasm | "Oh wonderful, another power cut just before my deadline." | `joy` | 93.0% |
| Technical | "NullPointerException at line 42." | `joy` | 60.6% |
| Mixed | "I am excited to graduate but sad to leave my friends." | `sadness` | 58.2% |

Because `dair-ai/emotion` has no neutral class, factual sentences and stack-trace errors are forced into one of six emotions. Lexical TF-IDF weights also miss pragmatic sarcasm: the positive token `wonderful` pushes the power-cut complaint to `joy` at 93.0%.

### Experiment 2: Real-world messages across all four teammates

Across 8 implicit real-world sentences (2 per member), the model matched 2 of 8 intended emotions (25.0% vs. 89.85% on held-out `test.csv`, -64.85 percentage points), with 3 of 8 predictions below 50% confidence:

| Author | Intended | Predicted | Confidence | Strongest feature |
|---|---|---|---:|---|
| Utkarsh | `joy` | `joy` | 51.43% | `breakfast` |
| Utkarsh | `sadness` | `joy` | 47.09% | `number` |
| Prerna | `anger` | `joy` | 60.47% | `read` |
| Prerna | `fear` | `sadness` | 78.33% | `alone` |
| Abhinav | `love` | `sadness` | 34.25% | `heart` |
| Abhinav | `surprise` | `sadness` | 44.08% | `used` |
| Rohin | `sadness` | `sadness` | 82.45% | `alone` |
| Rohin | `love` | `joy` | 65.73% | `piece` |

In `dair-ai/emotion`, tweets frequently name the emotion explicitly ("i feel terrified", "i feel devastated"). When writers imply an emotion through context without naming it (such as someone knocking softly while home alone), bag-of-words features latch onto surface words like `alone` (`sadness`) instead of situational `fear`.

### Experiment 3: Single-condition perturbations

Across six base sentences (`I feel happy`, `terrified`, `furious`, `sad`, `surprised`, `loved`), we changed one condition at a time:
- Caps, Emoji, Punctuation, and Slang: 0/6 label changes and +0.00 percentage points mean confidence shift. Lowercasing removes case differences, punctuation and emojis are stripped by `preprocess_text()` (matching the 0-emoji training corpus), and out-of-vocabulary slang (`yaar`) receives zero TF-IDF weight.
- Negation (`I do not feel ...`): 0/6 label changes and -0.38 percentage points mean shift. Although `not` is preserved by our cleaner, the strong unigram weight on the emotion adjective still outweighs `not` in short three-token sentences.
- Typo (`happpy`, `terrifed`, `furiuos`, `sadd`, `surprisd`, `lovved`): 5/6 label changes and -47.68 percentage points mean confidence drop. Once the emotion adjective becomes out-of-vocabulary, only `feel` remains in the TF-IDF vector, causing all five non-joy sentences to collapse onto the same default prediction.

![Confidence shift across single-condition perturbations](../outputs/m6_perturbation_shifts.png)

## Limitations and references

### Known limitations
1. No `neutral` class exists in `dair-ai/emotion`, forcing factual messages into one of six emotions (mitigated in the UI via a `< 50%` confidence warning).
2. `dair-ai/emotion` contains 0 emoji or punctuation tokens, so live emoji cues are dropped rather than scored.
3. Single-character typos drop content words out of the word-level TF-IDF vocabulary, and adding character n-grams (`char_wb (3, 5)`) lowered CV Macro F1 in controlled testing.
4. Contextual or sarcastic messages without explicit emotion words generalize much worse (2/8 on implicit team sentences) than explicit tweets (89.85% test accuracy).

### References
1. `dair-ai/emotion` (`"split"` config), Hugging Face Datasets: https://huggingface.co/datasets/dair-ai/emotion
2. Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Eng in Med and Biol 20(3):45-50 (2001), `doi:10.13026/C2F305`, record 208 via `scipy.datasets.electrocardiogram()`.
3. `scipy.datasets.face(gray=False)`, derived from https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor
4. LibriSpeech excerpt `libri1` (`5703-47212-0000.ogg`, CC-BY-4.0) via `librosa.example('libri1')`: https://librosa.org/data/audio/5703-47212-0000.ogg
5. Bluesky Public Jetstream WebSocket: `wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post`
6. Assignment guidelines: `Assessment Module ELC.pdf` (Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj).
