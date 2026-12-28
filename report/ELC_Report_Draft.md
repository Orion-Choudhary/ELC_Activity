<!-- INDEX -->

<!-- PAGEBREAK -->

## System architecture

Our system takes short social media messages and predicts one of six emotions (`sadness`, `joy`, `love`, `anger`, `fear`, `surprise`) in real time. Rather than maintaining separate scripts for training and deployment, the entire project shares one text cleaner (`src/preprocess_text.py`) and one serialized `scikit-learn` pipeline (`models/emotion_pipeline.joblib`). That single-source design ensures that a sentence scored inside the live dashboard passes through the exact same normalization and feature space used during offline evaluation.

The pipeline runs in four stages:

1. Ingestion accepts text from three sources: a single message typed into the dashboard, held-out rows replayed from `data/processed/test.csv`, or real public posts captured from Bluesky's Jetstream WebSocket (`data/bluesky_demo_stream.csv`).
2. Cleaning normalizes casing, strips URLs, mentions, hashtags, and HTML fragments, repairs apostrophe-less and space-split contractions, and removes English stopwords while keeping negation words intact.
3. Feature extraction and classification convert the cleaned text into sublinear word unigram and bigram TF-IDF features (`17,753` terms fit strictly on the training split) and score them with a calibrated linear SVM (`CalibratedClassifierCV(LinearSVC(C=0.35, class_weight="balanced"), cv=3)`).
4. Live monitoring displays the six class probabilities, the top words pushing the prediction, a rolling window of recent emotion counts, an `anger + fear` spike alert, and per-event timing logs.

In Modules 1 through 4, the dataset is processed in batch mode so we can inspect distributions, run five-fold cross-validation, and measure generalization on unseen test data. In Module 5, the same cleaner and model operate event by event on a continuous stream.

<!-- PAGEBREAK -->

## Module 1: Exploration and analysis of real-time data modalities

Code: `src/m1_eda.py` | Data summary: `outputs/m1_eda_summary.json`

### Dataset selection

We chose textual data as our primary modality and selected the `dair-ai/emotion` dataset (`"split"` configuration) from Hugging Face (`https://huggingface.co/datasets/dair-ai/emotion`). The corpus contains 20,000 short English social media messages already divided into three partitions: 16,000 rows for training, 2,000 for validation, and 2,000 for final testing. Each record has two fields, `text` and `label`, mapping to six basic emotions.

| Attribute | Value |
|---|---|
| Dataset name | `dair-ai/emotion` (`"split"` configuration) |
| Source URL | https://huggingface.co/datasets/dair-ai/emotion |
| Modality | Textual Data |
| Partition sizes | 16,000 train, 2,000 validation, 2,000 test (20,000 total) |
| Attributes | `text` (string), `label` (0: sadness, 1: joy, 2: love, 3: anger, 4: fear, 5: surprise) |
| Problem domain | Social media emotion recognition and live alert monitoring |

### Class balance and data hygiene

Before building any model, we audited the label distribution and checked for silent data quality issues. Two findings immediately shaped our downstream decisions. First, the dataset is heavily skewed: `joy` and `sadness` together account for more than 62% of training rows, while `surprise` makes up only 3.57% (a 9.37x imbalance ratio in training and 10.53x in test, with a training Shannon entropy of 2.2723 bits compared with 2.5850 bits for a uniform six-class distribution). Relying on overall accuracy alone would hide poor performance on minority classes, so we tracked Macro F1 and per-class recall throughout the project.

Second, while there are zero missing or empty strings in any split, the corpus is not completely clean. The training split contains 31 duplicate messages, 30 of which carry conflicting emotion labels; validation has 2 conflicting duplicates; and 11 exact texts from training reappear inside the test split (along with 5 between train and validation, and 3 between validation and test). We kept the official splits untouched for reproducibility and added an explicit leakage-clean test check in Module 4 to confirm those 11 overlapping rows did not inflate our reported scores.

| Emotion | Label ID | Train count (%) | Validation count (%) | Test count (%) |
|---|---:|---:|---:|---:|
| `sadness` | `0` | 4,666 (29.16%) | 550 (27.50%) | 581 (29.05%) |
| `joy` | `1` | 5,362 (33.51%) | 704 (35.20%) | 695 (34.75%) |
| `love` | `2` | 1,304 (8.15%) | 178 (8.90%) | 159 (7.95%) |
| `anger` | `3` | 2,159 (13.49%) | 275 (13.75%) | 275 (13.75%) |
| `fear` | `4` | 1,937 (12.11%) | 212 (10.60%) | 224 (11.20%) |
| `surprise` | `5` | 572 (3.57%) | 81 (4.05%) | 66 (3.30%) |
| Total | | 16,000 | 2,000 | 2,000 |

![Class distribution in train](../outputs/m1_class_distribution.png)

### Word frequency, stopwords, and discriminative vocabulary

Looking at the surface characters of the training split turned up another surprise: there are zero uppercase letters, zero digits, and zero punctuation marks anywhere in the 16,000 training messages, because the dataset was already stripped before publication. However, 201 rows still contain leftover HTML and URL fragments such as `a href http twitter` and `img src http`.

Across the 306,661 tokens in training (15,212 unique words), slightly more than half (51.2%) are standard NLTK English stopwords like `i`, `and`, `to`, and `the`. Among content words, `feel` (11,183 occurrences) and `feeling` (5,112) dominate because many tweets follow a first-person pattern ("i feel ..."). To see which words actually separate the six emotions, we computed binary-presence mutual information $I(w; Y)$ on the training split. Explicit emotional adjectives sit right at the top: `amazed`, `impressed`, `weird`, `strange`, `overwhelmed`, `curious`, `surprised`, and `terrified`.

![Top stopwords and content tokens](../outputs/m1_word_and_stopword_freq.png)

![Top tokens ranked by mutual information](../outputs/m1_mutual_information_tokens.png)

### Sample sentences and message length

Training messages are short and right-skewed (skewness 0.957): the typical tweet has 17 words (mean 19.17, range 2 to 66 words, 7 to 300 characters), and message length is fairly similar across all six classes. One notable omission in the dataset is that there is no `neutral` category. Every model trained on these labels must map even a completely factual statement onto one of the six emotions, a limitation we examine directly in Modules 5 and 6.

| Class | Representative training sample | Words | Chars |
|---|---|---:|---:|
| `sadness` | "i didnt feel humiliated" | 4 | 23 |
| `joy` | "i have been with petronas for years i feel that petronas has performed well and made a huge profit" | 19 | 98 |
| `love` | "i am ever feeling nostalgic about the fireplace i will know that it is still on the property" | 18 | 92 |
| `anger` | "im grabbing a minute to post i feel greedy wrong" | 10 | 48 |
| `fear` | "i feel as confused about life as a teenager or as jaded as a year old man" | 17 | 73 |
| `surprise` | "ive been taking or milligrams or times recommended amount and ive fallen asleep a lot faster but i also feel like so funny" | 23 | 122 |

![Message length distribution and spread by class](../outputs/m1_text_length_distribution.png)

Relevant implementation (`src/m1_eda.py`):

```python
def compute_entropy(counts: np.ndarray) -> tuple[float, float]:
    p = counts / counts.sum()
    p = p[p > 0]
    h_bits = float(-np.sum(p * np.log2(p)))
    h_norm = float(h_bits / np.log2(len(counts)))
    return h_bits, h_norm

def compute_token_mi_chi2(texts: list[str], labels: np.ndarray) -> pd.DataFrame:
    cv = CountVectorizer(binary=True, min_df=5, token_pattern=r"(?u)\b[a-z]+\b")
    xb = cv.fit_transform(texts)
    vocab = cv.get_feature_names_out()
    chi2_vals, p_vals = chi2(xb, labels)
```

<!-- PAGEBREAK -->

## Module 2: Preprocessing data for all four modalities

Module 2 requires applying at least two preprocessing techniques across all four data modalities: text, image, audio, and physiological signals (EEG/ECG). We implemented one reproducible script per modality so every before-and-after comparison is backed by real code and measured outputs.

### Textual data (primary modality)

Code: `src/preprocess_text.py` | Summary: `outputs/m2_text_summary.json`

Because `dair-ai/emotion` was pre-stripped of punctuation, contractions appear without apostrophes (`didnt`, `cant`, `im`) and in 1,331 training rows as space-split fragments (`didn t`, `don t`, `can t`, `i m`). Meanwhile, live user messages typed into our dashboard contain normal apostrophes, uppercase letters, URLs, and hashtags. Our `preprocess_text()` function unifies both worlds: it lowercases input, removes URLs, mentions, hashtags, and leftover HTML scraper tokens (`href`, `http`, `www`, `src`, `img`), repairs both apostrophe-less and space-split contractions into explicit words (`did not`, `can not`, `i am`), and strips NLTK English stopwords while keeping negation and contrast words (`not`, `no`, `nor`, `never`, `but`, `without`, `cannot`).

We tested each preprocessing choice using five-fold cross-validation on the training split before locking it in. Keeping all stopwords hurt Macro F1 badly (dropping it from 0.8404 to 0.7609) because frequent stopword bigrams like `i feel` and `to be` diluted TF-IDF vector norms. Verb-and-noun lemmatization also hurt (dropping Macro F1 to 0.8172) because it collapsed distinct emotional adjectives like `terrified` and `terrifying` onto the same root. Our final cleaner reduced average tweet length by 50.68% (from 19.17 to 9.45 tokens) while leaving zero empty rows in any split.

| Raw input | Preprocessed output |
|---|---|
| "i didnt feel humiliated" | "not feel humiliated" |
| "i feel so dazed a href http twitter" | "feel dazed twitter" |
| "I can't believe this worked!! Check https://example.com #excited" | "not believe worked check" |
| "i am not happy about what happened yesterday" | "not happy happened yesterday" |

![Text length and vocabulary before and after preprocessing](../outputs/m2_text_before_after.png)

Relevant implementation (`src/preprocess_text.py`):

```python
def preprocess_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    cleaned = text.lower()
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _SOCIAL_TAG_RE.sub(" ", cleaned)
    cleaned = _APOSTROPHE_RE.sub("", cleaned)
    cleaned = _NON_ALPHA_RE.sub(" ", cleaned)
    cleaned = _SPLIT_NEG_RE.sub(r"\1t", cleaned)
    cleaned = _SPLIT_I_RE.sub(r"\1\2", cleaned)
    cleaned = _SPLIT_PRON_RE.sub(r"\1\2", cleaned)
    cleaned = _SPLIT_S_RE.sub(r"\1s", cleaned)
    cleaned = _MULTISPACE_RE.sub(" ", cleaned).strip()
    if not cleaned:
        return ""
    expanded_tokens: list[str] = []
    for tok in cleaned.split():
        expanded = CONTRACTION_MAP.get(tok)
        expanded_tokens.extend(expanded.split() if expanded else [tok])
    sw = get_stopwords()
    return " ".join(tok for tok in expanded_tokens if tok not in sw)
```

### Image data

Code: `src/m2_image.py` | Sample: `data/raw/sample_image.png` (`scipy.datasets.face`, derived from Pixnio)

Using SciPy's standard 1024x768 RGB raccoon sample, we applied all four listed image preprocessing techniques. First, resizing to 256x256 with `INTER_AREA` downsampling and scaling pixel values from `uint8` (0 to 255) to `float32` (0.0 to 1.0) cut total array elements by 91.67% while preserving aspect detail. Second, converting to single-channel grayscale gave a clean luminance baseline (Laplacian sharpness variance 3014.88).

Third, we compared 3x3 Gaussian blur (sigma 1.0) against a 3x3 Median filter. On the clean image, Median filtering preserved noticeably more edge sharpness (Laplacian variance 593.89 vs. 176.75 for Gaussian). On a controlled 4% salt-and-pepper noise test (noisy PSNR 19.36 dB), Median 3x3 recovered 25.98 dB compared with 24.31 dB for Gaussian 3x3 (+1.67 dB). Interestingly, expanding the kernel to 5x5 reversed that advantage (Median 24.06 dB vs. Gaussian 24.34 dB) because the wider median window blurred out fine fur texture. Finally, we generated an augmented variant combining a horizontal flip, a 15-degree rotation with reflected borders, and 1.20x brightness scaling.

![Image preprocessing steps from original RGB to filtered and augmented views](../outputs/m2_image_before_after.png)

Relevant implementation (`src/m2_image.py`):

```python
resized_rgb = cv2.resize(raw_rgb, TARGET_SIZE, interpolation=cv2.INTER_AREA)
normalized_rgb = resized_rgb.astype(np.float32) / 255.0
gray_u8 = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)
gaussian_u8 = cv2.GaussianBlur(gray_u8, GAUSSIAN_KERNEL, sigmaX=GAUSSIAN_SIGMA)
median_u8 = cv2.medianBlur(gray_u8, MEDIAN_KERNEL)
flipped = cv2.flip(resized_rgb, 1)
rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ROTATION_DEG, 1.0)
rotated = cv2.warpAffine(flipped, rot_mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
augmented_rgb = np.clip(rotated.astype(np.float32) * BRIGHTNESS_FACTOR, 0, 255).astype(np.uint8)
```

### Audio data

Code: `src/m2_audio.py` | Sample: `data/raw/sample_audio.wav` (LibriSpeech `libri1`, CC-BY-4.0)

Starting from a 10-second spoken English clip sampled at 22,050 Hz, we resampled the audio to 16,000 Hz mono and trimmed leading and trailing silence (`top_db=25`), removing 0.528 seconds (5.28%) of dead air. We then applied a 4th-order zero-phase Butterworth bandpass filter between 80 Hz and 7,500 Hz to suppress low-frequency rumble and out-of-band hiss, reducing RMS energy slightly from 0.1149 to 0.1072. From the cleaned waveform, we extracted a 64-band Log-Mel spectrogram (`64 x 948` frames) and 13 Mel-Frequency Cepstral Coefficients (`13 x 948` frames) ready for speech modeling.

![Audio waveform before and after filtering with Log-Mel spectrogram and MFCCs](../outputs/m2_audio_before_after.png)

Relevant implementation (`src/m2_audio.py`):

```python
def bandpass_filter(signal: np.ndarray, sr: int, low_hz: float, high_hz: float, order: int):
    nyquist = 0.5 * sr
    low = max(1.0, min(low_hz, nyquist * 0.2))
    high = min(high_hz, nyquist * 0.95)
    sos = butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
    return sosfiltfilt(sos, signal).astype(np.float32), float(low), float(high)

y_resampled = librosa.resample(y_raw_mono, orig_sr=orig_sr, target_sr=TARGET_SR)
y_trimmed, trim_indices = librosa.effects.trim(y_resampled, top_db=TRIM_TOP_DB)
```

### EEG/ECG signal data

Code: `src/m2_ecg.py` | Sample: `data/raw/sample_ecg.csv` (MIT-BIH Arrhythmia Database record 208, lead MLII, 360 Hz)

We extracted the first 60 seconds (21,600 samples) of MIT-BIH record 208 via SciPy, which contains normal sinus rhythm, premature ventricular contractions after 16 seconds, baseline wander, and 60 Hz power-line interference. Applying a 4th-order zero-phase Butterworth bandpass filter (0.5 to 40 Hz) followed by a 60 Hz IIR notch filter (`Q=30`) removed the baseline drift (mean moved from -0.1775 mV to 0.0013 mV) and suppressed 60 Hz mains power by 68.48 dB in the Welch power spectrum. We then standardized the cleaned signal to zero mean and unit variance and segmented the 60-second recording into 30 non-overlapping 2-second windows (720 samples per window).

![ECG raw signal, filtered and standardized windows, and Welch power spectrum](../outputs/m2_ecg_before_after.png)

Relevant implementation (`src/m2_ecg.py`):

```python
sos = signal.butter(4, [0.5, 40], btype="bandpass", fs=FS, output="sos")
band = signal.sosfiltfilt(sos, raw)
b, a = signal.iirnotch(60, Q=30, fs=FS)
filtered = signal.filtfilt(b, a, band)
z = (filtered - filtered.mean()) / filtered.std()
windows = z.reshape(-1, WINDOW)
freq, before = signal.welch(raw, fs=FS, nperseg=4 * FS)
_, after = signal.welch(filtered, fs=FS, nperseg=4 * FS)
reduction = float(10 * np.log10(before[k] / after[k]))
```

<!-- PAGEBREAK -->

## Module 3A: Feature extraction and machine learning model building

Code: `src/m3_train.py` | Outputs: `outputs/m3_cv_ablation.json`, `outputs/m3_top_features.csv`, `outputs/m3_short_note.md`

### Feature representation and model selection

We followed the Machine Learning path (Option 3A) so our pipeline stays lightweight on CPU, runs in single-digit milliseconds during live streaming, and exposes human-readable word weights for every prediction. Using `TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)` fit strictly on the 16,000 training rows produced a sparse matrix of 17,753 unigram and bigram features. Sublinear term frequency (`1 + log(tf)`) dampens repeated words, while bigrams allow linear models to distinguish negated phrases like `not happy` from standalone `happy`.

We also tested adding character n-grams (`char_wb`, lengths 3 to 5) in a `FeatureUnion` to see whether subword features would improve typo resilience and accuracy. Equal-weight character n-grams lowered five-fold CV Macro F1 to 0.8619, and even down-weighted character n-grams (`w=0.25`) slightly trailed pure word TF-IDF (0.8732 vs. 0.8738) while taking roughly seven times longer to train. Keeping pure word `(1, 2)`-gram TF-IDF proved cleaner and stronger.

On that feature set, we ran a ten-configuration five-fold Stratified CV comparison strictly on the training split, comparing `LogisticRegression` against `CalibratedClassifierCV(LinearSVC, cv=3)` across regularization strengths and class weighting. Balancing class weights countered the 9.37x class skew immediately, and switching from `LogisticRegression(C=4.0, balanced)` to `CalibratedClassifierCV(LinearSVC(C=0.35, balanced), cv=3)` improved CV Accuracy (+0.42 points), CV Macro Precision (+2.09 points), and CV Macro F1 (+0.28 points) while shrinking the train-validation gap.

| Model family | `C` | `class_weight` | CV Accuracy (gap) | CV Macro Prec | CV Macro Rec | CV Macro F1 (gap) |
|---|---:|---|---:|---:|---:|---:|
| `logistic_regression` | 1.0 | `none` | 0.8732 (0.0839) | 0.8891 | 0.7655 | 0.8088 (0.1225) |
| `logistic_regression` | 2.0 | `none` | 0.8896 (0.0948) | 0.8905 | 0.8082 | 0.8410 (0.1354) |
| `logistic_regression` | 4.0 | `none` | 0.8945 (0.0995) | 0.8847 | 0.8239 | 0.8494 (0.1417) |
| `logistic_regression` | 1.0 | `balanced` | 0.8969 (0.0637) | 0.8481 | 0.8940 | 0.8667 (0.0823) |
| `logistic_regression` | 2.0 | `balanced` | 0.9009 (0.0743) | 0.8542 | 0.8898 | 0.8692 (0.0984) |
| `logistic_regression` (prior) | 4.0 | `balanced` | 0.9036 (0.0832) | 0.8600 | 0.8857 | 0.8710 (0.1109) |
| `calibrated_linear_svc` | 0.25 | `balanced` | 0.9063 (0.0725) | 0.8796 | 0.8664 | 0.8721 (0.0992) |
| `calibrated_linear_svc` (selected) | 0.35 | `balanced` | 0.9078 (0.0757) | 0.8809 | 0.8683 | 0.8738 (0.1038) |
| `calibrated_linear_svc` | 0.50 | `balanced` | 0.9079 (0.0795) | 0.8799 | 0.8680 | 0.8731 (0.1097) |
| `calibrated_linear_svc` | 0.50 | `none` | 0.9083 (0.0803) | 0.8831 | 0.8650 | 0.8731 (0.1103) |

Relevant implementation (`src/m3_train.py`):

```python
def build_pipeline(model_family: str, c_val: float, class_weight: str | None) -> Pipeline:
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    if model_family == "logistic_regression":
        clf = LogisticRegression(
            C=c_val, class_weight=class_weight, max_iter=2000, random_state=RANDOM_STATE
        )
    elif model_family == "calibrated_linear_svc":
        base = LinearSVC(C=c_val, class_weight=class_weight, random_state=RANDOM_STATE)
        clf = CalibratedClassifierCV(base, cv=3)
    return Pipeline([("tfidf", vec), ("clf", clf)])
```

### Short summary note (Module 3A requirement)

We extracted sublinear word unigram and bigram TF-IDF features (`ngram_range=(1, 2)`, `min_df=2`, `sublinear_tf=True`) from `clean_text`, producing a 17,753-feature sparse matrix fit only on the 16,000-row `train` split.
TF-IDF upweights emotion words like `melancholy`, `terrified`, and `amazed` while downweighting common terms, and bigrams keep negation pairs like `not happy` intact.
Using 5-fold Stratified CV on `train`, we compared `LogisticRegression` (`C` in `[1.0, 2.0, 4.0]`) and `CalibratedClassifierCV(LinearSVC)` (`C` in `[0.25, 0.35, 0.50]`) with unweighted and balanced class weights.
`CalibratedClassifierCV(LinearSVC(C=0.35, class_weight="balanced"), cv=3)` won CV Macro F1 at 0.8738 (CV Accuracy 0.9078, Macro Precision 0.8809), beating our prior `LogisticRegression(C=4.0, balanced)` baseline by +0.42 points in CV Accuracy, +2.09 points in Macro Precision, and +0.28 points in Macro F1 while cutting the CV Accuracy train-validation gap from 0.0832 to 0.0757.
On the 2,000-row validation split, the selected model reached 0.9065 Accuracy (0.8743 Macro F1, 0.9061 Weighted F1).
On the unseen 2,000-row test split, it reached 0.8985 Accuracy (0.8548 Macro F1, 0.8984 Weighted F1, 203 errors vs. 209 previously) and 0.9035 Accuracy (0.8619 Macro F1) on the 1,989 leakage-clean test rows excluding the 11 train/test overlaps.
Learning curves still show mild variance (final CV train-val gap of 0.0770 Accuracy and 0.1056 Macro F1), and remaining errors concentrate in semantically close pairs like `joy` vs. `love` and `sadness` vs. `anger`.

<!-- PAGEBREAK -->

## Module 4: Model evaluation and performance analysis

Code: `src/m4_evaluate.py` | Outputs: `outputs/m4_metrics.json`, `outputs/m4_misclassifications.csv`, `outputs/m4_parity_check.json`

### Performance on validation and unseen test data

After selecting `CalibratedClassifierCV(LinearSVC(C=0.35, class_weight="balanced"), cv=3)` solely from training CV, we evaluated it once on the held-out 2,000-row test split. Overall accuracy reached 89.85% (203 errors out of 2,000), up from 89.55% (209 errors) under our earlier `LogisticRegression` model. Macro Precision rose by 2.04 percentage points (from 84.19% to 86.23%), trading a small drop in Macro Recall (from 88.75% to 84.94%) for fewer false alarms on rare classes.

When we removed the 11 exact texts shared between training and test, test accuracy rose to 90.35% and Macro F1 rose to 86.19%. Those 11 overlapping rows did not inflate our scores; several of them actually carried conflicting labels between splits.

| Evaluation split | Rows | Accuracy | Macro Prec | Macro Rec | Macro F1 | Weighted F1 |
|---|---:|---:|---:|---:|---:|---:|
| Validation | 2,000 | 0.9065 | 0.8798 | 0.8695 | 0.8743 | 0.9061 |
| Unseen test (`CalibLinearSVC`) | 2,000 | 0.8985 | 0.8623 | 0.8494 | 0.8548 | 0.8984 |
| Unseen test (prior `LogReg C=4.0`) | 2,000 | 0.8955 | 0.8419 | 0.8875 | 0.8606 | 0.8974 |
| Leakage-clean test (excl. 11 overlaps) | 1,989 | 0.9035 | 0.8686 | 0.8565 | 0.8619 | 0.9033 |

![Test confusion matrix showing raw counts and row-normalized recall](../outputs/m4_confusion_matrix.png)

### Learning curve and bias-variance diagnosis

Five-fold learning curves across training sizes from 1,920 to 12,800 rows show validation Accuracy and Macro F1 climbing smoothly without plateauing prematurely. At the full fold size, training accuracy sits at 0.9848 against 0.9078 validation accuracy (a 0.0770 gap, indicating mild variance), and Macro F1 shows a 0.1056 gap (moderate overfitting). Both gaps are tighter than our earlier `LogisticRegression` baseline (0.0831 Accuracy and 0.1108 Macro F1), and the upward slope suggests additional labeled examples would keep improving minority classes.

![Five-fold learning curves for Accuracy and Macro F1](../outputs/m4_learning_curve.png)

### Error patterns and serving parity

Inspecting the 203 unseen test errors shows that most mistakes happen between closely related emotions rather than random flips: `joy` vs. `love` (39 `joy` predicted as `love`, 25 `love` predicted as `joy`), `sadness` vs. `anger` (18 and 13), and `fear` vs. `surprise` (7 and 11). Words like `passionate`, `blessed`, and `amazing` legitimately appear across neighboring positive or high-arousal emotions in everyday speech.

Before connecting the model to the live dashboard, we saved the first five unseen test rows and their exact six-class probabilities into `outputs/m4_parity_check.json`. Running `python -m src.m5_live` confirmed that live preprocessing and inference match all five predicted labels and all 30 probabilities within `1e-6`.

Relevant implementation (`src/m4_evaluate.py`):

```python
val_preds = pipe.predict(x_val)
test_preds = pipe.predict(x_test)
test_probs = pipe.predict_proba(x_test)
val_metrics = compute_split_metrics(y_val, val_preds)
test_metrics = compute_split_metrics(y_test, test_preds)

train_raw_texts = set(train_df["text"].astype(str))
overlap_mask = test_df["text"].astype(str).isin(train_raw_texts).to_numpy()
leakage_clean_metrics = compute_split_metrics(y_test[~overlap_mask], test_preds[~overlap_mask])
```

<!-- PAGEBREAK -->

## Module 5: Deployment and real-time implementation

Code: `app/streamlit_app.py`, `app/pulse.html`, `app/mood-dial.js`, `src/m5_live.py`, `scripts/capture_bluesky_sample.py` | Outputs: `outputs/m5_latency_log.csv`, `outputs/m5_bluesky_capture_summary.json`, `outputs/m5_deployment_note.md`

### Real-time architecture and hybrid live social feed

We deployed the model as a local Streamlit application (`app/streamlit_app.py`) with three operating modes:

1. Single message mode lets a user type or pick a sentence and immediately view the predicted emotion, confidence, all six class probabilities, the top five positive TF-IDF word contributions (averaged across the calibrated LinearSVC folds), and separate preprocessing and inference timings. When confidence falls below 50%, the interface shows a clear warning reminding the user that no neutral class exists in the taxonomy.
2. Test stream mode replays unseen rows from `data/processed/test.csv` at a configurable pace (0.1 to 1.0 seconds per event) into a sliding 10- or 20-event window, updating a smooth multi-class trend chart and firing a visible alert banner whenever `anger + fear` exceeds a chosen threshold.
3. Live social feed mode replays real public posts captured from Bluesky's official public Jetstream WebSocket (`wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post`). Out of 1,291 live events received (1,127 new posts), automated language, reply, length, and safety filters retained 69 English posts, and manual classroom review removed 3 more, leaving 57 safe public posts in `data/bluesky_demo_stream.csv`. Capturing and auditing the stream beforehand gives us real modern social text with timestamps while keeping classroom demonstrations reliable even without live Wi-Fi.

We also built an interactive isometric Hairline dial (`app/mood-dial.js`, validated with `validate.mjs`) embedded in the dashboard header that lifts each of the six emotion arcs and shifts its central waveform trace in response to pointer movement.

![Dashboard single message view](../outputs/m5_screenshot_single.png)

![Dashboard live stream and spike alert view](../outputs/m5_screenshot_stream.png)

![Dashboard low-confidence warning view](../outputs/m5_screenshot_uncertain.png)

### Latency, throughput, and live behavior

Every prediction logs its wall-clock `preprocess_ms` and `infer_ms` via `time.perf_counter()` to `outputs/m5_latency_log.csv`. Across 63 benchmarked calls (3 single messages, 30 test stream rows, and 30 real Bluesky posts), the very first call took 17.16 ms total because NLTK loads its stopword list lazily on first use. Across the remaining 62 warm calls, total time averaged 4.42 ms (median 4.33 ms, 95th percentile 5.03 ms, max 6.19 ms), with preprocessing accounting for just 0.10 ms median and inference 4.23 ms median. Pure pipeline throughput reached 197.0 events/s on held-out test rows and 199.2 events/s on Bluesky posts; during interactive viewing, the user's chosen pause interval and Altair redraws govern the visible frame rate.

| Subset | Count | `preprocess_ms` (med / mean / max) | `infer_ms` (med / mean / max) | `total_ms` (min / med / p95 / max) |
|---|---:|---:|---:|---:|
| All logged (3 single, 30 test, 30 Bluesky) | 63 | 0.10 / 0.27 / 11.17 | 4.23 / 4.35 / 6.11 | 3.41 / 4.34 / 5.07 / 17.16 |
| Warm calls (excluding first cold start) | 62 | 0.10 / 0.10 / 0.16 | 4.23 / 4.32 / 6.11 | 3.41 / 4.33 / 5.03 / 6.19 |

On the 30 replayed Bluesky posts, the model predicted 18 `joy`, 6 `anger`, 4 `sadness`, 1 `love`, and 1 `fear`, with 6 posts (20%) triggering the under-50% confidence warning (mostly news headlines and factual announcements).

Relevant implementation (`src/m5_live.py`):

```python
def predict(pipe, text, source=None):
    start = perf_counter()
    clean = preprocess_text(text)
    mid = perf_counter()
    probabilities = pipe.predict_proba([clean])[0]
    end = perf_counter()
    i = int(probabilities.argmax())
    scores = {LABEL_ID_TO_NAME[k]: float(p)
              for k, p in zip(pipe.classes_, probabilities)}
    label = LABEL_ID_TO_NAME[pipe.classes_[i]]
    row = dict(timestamp=datetime.now(timezone.utc).isoformat(), source=source,
               raw_len_chars=len(text), preprocess_ms=(mid - start) * 1000,
               infer_ms=(end - mid) * 1000, total_ms=(end - start) * 1000,
               predicted_label=label, confidence=scores[label])
    return dict(**row, clean=clean, scores=scores)
```

### Deployment evaluation note (Module 5 requirement)

- The Streamlit app (`app/streamlit_app.py`) supports three modes: single typed messages, held-out `test.csv` replay, and a curated 57-post Bluesky Jetstream social feed (`data/bluesky_demo_stream.csv`).
- Every mode calls the same `preprocess_text()` function and cached `models/emotion_pipeline.joblib` pipeline, keeping all five reference labels and 30 probabilities within 1e-6 of offline evaluation.
- Across 63 logged predictions (3 single, 30 test stream, 30 Bluesky stream), total preprocessing plus inference took a median of 4.34 ms and a mean of 4.62 ms (min 3.41 ms, p95 5.07 ms, max 17.16 ms on the first cold-start call when NLTK loads stopwords).
- Excluding that single cold start, the 62 warm predictions averaged 4.42 ms total (0.10 ms median preprocessing, 4.23 ms median inference, max 6.19 ms).
- Pure pipeline throughput reached 197.0 events/s on held-out test rows and 199.2 events/s on real Bluesky posts; during interactive dashboard replay, configurable 0.1 s intervals and Altair chart redraws govern visible frame rate.
- Repeating the same positive sentence twice returned `joy` at 98.15% both times (5.07 ms and 5.23 ms), confirming deterministic inference.
- Factual inputs such as "The meeting starts at 4 PM" still receive an emotion label (`sadness`, 34.83%) because `dair-ai/emotion` has no neutral class; the UI flags any prediction under 50% confidence (6 of 30 Bluesky posts triggered this warning).
- Main deployment challenges were handling cold-start NLTK loading latency, filtering unsafe live social posts before classroom replay, and preventing Streamlit reruns from reloading the serialized model on every event.

<!-- PAGEBREAK -->

## Module 6: AI exploration experiments

Code: `src/m6_experiments.py` | Outputs: `outputs/m6_experiments.csv`, `outputs/m6_observations.md`, `outputs/m6_perturbation_shifts.png`

To test where a bag-of-words linear classifier breaks down outside its comfort zone, we ran three structured experiments on the deployed pipeline.

### Experiment 1: Unexpected inputs

We fed four out-of-distribution inputs that never appear in a clean six-emotion tweet corpus: a dry schedule reminder, a sarcastic complaint, a Java stack-trace error, and a sentence containing two conflicting emotions at once.

| Condition | Input | Predicted | Confidence |
|---|---|---|---:|
| Neutral | "The meeting starts at 4 PM." | `sadness` | 34.8% |
| Sarcasm | "Oh wonderful, another power cut just before my deadline." | `joy` | 93.0% |
| Technical | "NullPointerException at line 42." | `joy` | 60.6% |
| Mixed | "I am excited to graduate but sad to leave my friends." | `sadness` | 58.2% |

Two failure modes stand out immediately. First, without a neutral class, neutral facts and stack traces are forced into an emotion (`sadness` at 34.8% and `joy` at 60.6%). Second, lexical TF-IDF cannot read pragmatic irony: the single word `wonderful` overwhelmed the rest of the power-cut complaint and pushed it to `joy` at 93.0%.

### Experiment 2: Real-world messages from our team

Next, we tested eight real-world sentences (two per team member) where the writer implies an emotion through a concrete situation rather than naming the feeling outright. Performance dropped sharply: the model matched only 2 of 8 intended labels (25.0% compared with 89.85% on held-out `test.csv`), and 3 of the 8 predictions fell below 50% confidence.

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

In `dair-ai/emotion`, tweets usually state the emotion explicitly ("i feel terrified", "i feel devastated"). When a teammate describes persistent knocking on the door while home alone, a human reader recognizes `fear`, whereas the linear model keys on the single token `alone` and predicts `sadness` at 78.33%. Because each message shifts an 8-item sample by 12.5 percentage points, the gap is descriptive rather than a formal benchmark, yet it clearly exposes the boundary between lexical matching and situational understanding.

### Experiment 3: Modifying one condition at a time

Finally, we took six explicit base sentences (`I feel happy`, `terrified`, `furious`, `sad`, `surprised`, `loved`) and applied six single-variable edits to each one: uppercase lettering, an appended laughing emoji, trailing exclamation marks (`!!!`), Hinglish slang (`yaar`), negation (`I do not feel ...`), and a single-character typo (`happpy`, `terrifed`, `furiuos`, `sadd`, `surprisd`, `lovved`).

Case changes, emojis, punctuation, and out-of-vocabulary slang caused 0 label flips and 0.00 percentage points confidence change across all six sentences, directly reflecting `preprocess_text()` (which lowercases text and strips punctuation and emojis to match the 0-emoji training corpus). Adding `not` lowered confidence only slightly (-0.38 percentage points average, 0 flips) because the unigram weight on the emotion adjective still overpowered `not` in a three-word sentence.

Single-character typos were the dramatic failure point: 5 of 6 sentences flipped labels and winning confidence dropped by 47.68 percentage points on average. Once the misspelled emotion word falls out of the 17,753-word vocabulary, only `feel` survives in the feature vector, causing every misspelled sentence to collapse onto the exact same default class (`joy`).

![Confidence shift across single-condition perturbations](../outputs/m6_perturbation_shifts.png)

Relevant implementation (`src/m6_experiments.py`):

```python
for word, typo in BASES:
    text = "I feel " + word
    base = record(3, "Base", text)
    for kind, changed in {
        "Emoji": text + " [emoji]", "Slang": text + " yaar",
        "Caps": text.upper(), "Punctuation": text + "!!!",
        "Negation": "I do not feel " + word, "Typo": "I feel " + typo,
    }.items():
        r = record(3, kind, changed)
        r.update(base_text=text, base_prediction=base["prediction"],
                 base_confidence=base["confidence"],
                 shift_pp=100 * (r["confidence"] - base["confidence"]),
                 flipped=r["prediction"] != base["prediction"])
```

<!-- PAGEBREAK -->

## Limitations and references

### Limitations

Four honest limitations remain in the current system:

1. No `neutral` class exists in `dair-ai/emotion`, so factual text is always forced into one of six emotions (mitigated in the dashboard by flagging predictions under 50% confidence).
2. Because the training corpus contains zero emojis or punctuation, modern emoji cues are stripped rather than interpreted.
3. Word-level TF-IDF is brittle to single-character typos on short sentences, and adding character n-grams (`char_wb (3, 5)`) lowered CV Macro F1 in controlled testing.
4. Contextual, ironic, and implicit everyday messages generalize far worse (2/8 on team sentences) than explicit first-person tweets (89.85% test accuracy).

### References

1. `dair-ai/emotion` (`"split"` configuration), Hugging Face Datasets: https://huggingface.co/datasets/dair-ai/emotion
2. Moody GB, Mark RG. *The impact of the MIT-BIH Arrhythmia Database.* IEEE Engineering in Medicine and Biology Magazine, 20(3):45-50 (2001), doi:10.13026/C2F305, record 208 via `scipy.datasets.electrocardiogram()`.
3. SciPy standard face image via `scipy.datasets.face(gray=False)`, derived from https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor
4. LibriSpeech audio excerpt `libri1` (`5703-47212-0000.ogg`, CC-BY-4.0) via `librosa.example('libri1')`: https://librosa.org/data/audio/5703-47212-0000.ogg
5. Bluesky Public Jetstream WebSocket: `wss://jetstream2.us-east.bsky.network/subscribe?wantedCollections=app.bsky.feed.post`
6. Course handout: `Assessment Module ELC.pdf` (Faculty Facilitators: Dr. Jinee Goyal, Dr. Vijay Kumari, Dr. Ashish Bajaj).
