"""Module 2 (Text): Reusable, empirically validated text preprocessing pipeline.

Single source of truth imported by:
  - Member 3 (Abhinav): src/m3_train.py & src/m4_evaluate.py
  - Member 4 (Rohin):   app/streamlit_app.py & src/m6_experiments.py

Design decisions proven via 5-fold Stratified CV on dair-ai/emotion train split:
  1. Lowercasing + URL/mention/hashtag removal + apostrophe-unified contraction
     expansion (aligns live inputs like "didn't" with dataset's "didnt" -> "did not").
  2. Negation-preserving stopword removal + HTML scraper artifact stripping
     (dair-ai/emotion contains 201 train rows with stripped HTML/URL tokens like "href", "http", "www").
     Keeping all stopwords causes bigram L2-norm dilution (-7.95 pts Macro F1).
  3. No aggressive verb lemmatization: proven to hurt Macro F1 (-2.32 pts) by
     collapsing emotional participles/adjectives ("terrified" vs "terrifying").

Run directly to generate data/processed/{train,val,test}.csv and Module 2 visuals:
    python src/preprocess_text.py
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys
from typing import Iterable

from datasets import load_dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    DATASET_CONFIG,
    DATASET_NAME,
    LABEL_ID_TO_NAME,
    OUTPUTS_DIR,
)

# Negation & contrast operators whose synergistic interaction I(neg, w; Y)
# flips emotional polarity when paired with content words in (1, 2)-grams.
NEGATION_AND_CONTRAST_KEEP = frozenset({
    "no", "nor", "not", "never", "against", "but", "however", "without", "cannot",
})

# Stripped HTML/scraper artifacts empirically observed in 201 train rows
# (e.g., "a href http", "img src http", "rel bookmark").
HTML_SCRAPER_NOISE = frozenset({
    "href", "http", "https", "www", "src", "img", "rel",
    "bookmark", "blockquote", "html", "css", "url", "div", "span", "br",
})

# Apostrophe-less contraction map: live text has apostrophes stripped before lookup,
# so both "don't" (live UI) and "dont" (dair-ai/emotion) normalize identically.
CONTRACTION_MAP: dict[str, str] = {
    "didnt": "did not",
    "dont": "do not",
    "doesnt": "does not",
    "cant": "can not",
    "cannot": "can not",
    "wont": "will not",
    "isnt": "is not",
    "arent": "are not",
    "wasnt": "was not",
    "werent": "were not",
    "havent": "have not",
    "hasnt": "has not",
    "hadnt": "had not",
    "wouldnt": "would not",
    "couldnt": "could not",
    "shouldnt": "should not",
    "mustnt": "must not",
    "neednt": "need not",
    "aint": "is not",
    "im": "i am",
    "ive": "i have",
    "id": "i would",
    "ill": "i will",
    "youre": "you are",
    "theyre": "they are",
    "weve": "we have",
    "thats": "that is",
    "whats": "what is",
    "heres": "here is",
    "theres": "there is",
    "hes": "he is",
    "shes": "she is",
    "lets": "let us",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_SOCIAL_TAG_RE = re.compile(r"@\w+|#\w+")
_APOSTROPHE_RE = re.compile(r"['’]")
_SPLIT_NEG_RE = re.compile(
    r"\b(didn|don|doesn|can|won|isn|aren|wasn|weren|haven|hasn|hadn|wouldn|couldn|shouldn|mustn|needn|ain)\s+t\b",
    re.IGNORECASE,
)
_SPLIT_I_RE = re.compile(r"\b(i)\s+(m|ve|d|ll)\b", re.IGNORECASE)
_SPLIT_PRON_RE = re.compile(r"\b(you|they|we)\s+(re|ve|ll|d)\b", re.IGNORECASE)
_SPLIT_S_RE = re.compile(r"\b(that|what|here|there|he|she|let)\s+s\b", re.IGNORECASE)
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTISPACE_RE = re.compile(r"\s+")

_STOPWORDS_CACHE: frozenset[str] | None = None


def get_stopwords() -> frozenset[str]:
    """Return NLTK English stopwords minus negations/contrast, plus HTML artifacts."""
    global _STOPWORDS_CACHE
    if _STOPWORDS_CACHE is None:
        base_sw = set(stopwords.words("english"))
        _STOPWORDS_CACHE = frozenset((base_sw - NEGATION_AND_CONTRAST_KEEP) | HTML_SCRAPER_NOISE)
    return _STOPWORDS_CACHE


def preprocess_text(text: str) -> str:
    """Clean and normalize a single raw text string for training or live inference.

    Steps (satisfying Module 2 Text requirements):
      1. Lowercase and remove live URLs, @mentions, and #hashtags.
      2. Unify apostrophes (aligning live "didn't" with dataset "didnt") and strip
         punctuation / digits / emojis / non-ASCII symbols.
      3. Expand English contractions so negation cues ("not") become explicit tokens.
      4. Tokenize on whitespace and remove non-negation stopwords + HTML scraper noise.
    """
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

    # Expand contractions (handles both live "don't" -> "dont" -> "do not" and dataset "dont")
    expanded_tokens: list[str] = []
    for tok in cleaned.split():
        expanded = CONTRACTION_MAP.get(tok)
        if expanded is not None:
            expanded_tokens.extend(expanded.split())
        else:
            expanded_tokens.append(tok)

    sw = get_stopwords()
    filtered = [tok for tok in expanded_tokens if tok not in sw]
    return " ".join(filtered)


def preprocess_batch(texts: Iterable[str]) -> list[str]:
    """Vectorized helper applying preprocess_text() to an iterable of strings."""
    return [preprocess_text(t) for t in texts]


def _run_self_checks() -> None:
    """Verify live/dataset parity, negation preservation, and edge-case safety."""
    assert preprocess_text("I didn't feel happy!!") == preprocess_text("i didnt feel happy"), (
        "Live apostrophe contraction must match dataset apostrophe-less contraction"
    )
    assert preprocess_text("i didn t mean to get angry") == preprocess_text("i didn't mean to get angry"), (
        "Space-split dataset contractions ('didn t') must normalize identically to 'didn't'"
    )
    assert "not" in preprocess_text("i do not feel happy").split(), (
        "Negation token 'not' must be preserved"
    )
    assert preprocess_text("i feel happy") != preprocess_text("i do not feel happy"), (
        "Negated sentence must not collapse onto affirmative sentence"
    )
    assert "href" not in preprocess_text("i feel dazed a href http twitter").split(), (
        "HTML scraper artifact 'href' must be stripped"
    )
    assert preprocess_text("https://example.com #mood @user 12345!!!") == "", (
        "Pure noise/URL string should safely return empty string"
    )


def _save_before_after_plot(train_df: pd.DataFrame, out_path: Path) -> dict[str, float]:
    """Create Module 2 before-vs-after preprocessing comparison visual on train."""
    from src.plot_style import ACCENT, NAVY, apply_studio_style, clean_ax

    apply_studio_style()
    raw_lens = train_df["text"].str.split().str.len()
    clean_lens = train_df["clean_text"].str.split().str.len()

    raw_vocab = Counter(tok for s in train_df["text"] for tok in s.split())
    clean_vocab = Counter(tok for s in train_df["clean_text"] for tok in s.split())

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.9))

    bins = np.arange(0, 68, 2)
    axes[0].hist(raw_lens, bins=bins, alpha=0.48, label=f"Raw (median={raw_lens.median():.0f}, mean={raw_lens.mean():.1f})", color=NAVY, edgecolor="white", linewidth=0.4)
    axes[0].hist(clean_lens, bins=bins, alpha=0.72, label=f"Cleaned (median={clean_lens.median():.0f}, mean={clean_lens.mean():.1f})", color=ACCENT, edgecolor="white", linewidth=0.4)
    clean_ax(axes[0], grid_axis="y")
    axes[0].set_title("Token length distribution: raw vs. preprocessed (train)", loc="left")
    axes[0].set_xlabel("Tokens per message")
    axes[0].set_ylabel("Document count")
    axes[0].legend()

    top_clean = clean_vocab.most_common(12)
    words = [w for w, _ in reversed(top_clean)]
    counts = [c for _, c in reversed(top_clean)]
    axes[1].barh(words, counts, color=ACCENT, height=0.68)
    clean_ax(axes[1], grid_axis="x")
    axes[1].set_title("Top 12 tokens after negation-aware preprocessing", loc="left")
    axes[1].set_xlabel("Frequency")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)

    return {
        "raw_mean_tokens": round(float(raw_lens.mean()), 3),
        "clean_mean_tokens": round(float(clean_lens.mean()), 3),
        "token_reduction_pct": round(float((1.0 - clean_lens.sum() / raw_lens.sum()) * 100.0), 2),
        "raw_unique_tokens": int(len(raw_vocab)),
        "clean_unique_tokens": int(len(clean_vocab)),
        "empty_after_clean_train": int((train_df["clean_text"].str.strip() == "").sum()),
    }


def build_processed_splits() -> dict[str, object]:
    """Load dair-ai/emotion, apply preprocess_text(), save CSVs and Module 2 summary."""
    _run_self_checks()
    ds = load_dataset(DATASET_NAME, DATASET_CONFIG)

    DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    split_map = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}
    summary: dict[str, object] = {"dataset": DATASET_NAME, "config": DATASET_CONFIG, "splits": {}}
    train_df: pd.DataFrame | None = None

    for hf_split, csv_name in split_map.items():
        df = ds[hf_split].to_pandas()[["text", "label"]].copy()
        df["clean_text"] = preprocess_batch(df["text"].tolist())
        df["label_name"] = df["label"].map(LABEL_ID_TO_NAME)
        df = df[["text", "clean_text", "label", "label_name"]]

        out_csv = DATA_PROCESSED_DIR / csv_name
        df.to_csv(out_csv, index=False)

        empty_count = int((df["clean_text"].str.strip() == "").sum())
        summary["splits"][hf_split] = {
            "csv": str(out_csv.relative_to(ROOT_DIR)),
            "rows": int(len(df)),
            "empty_clean_rows": empty_count,
        }
        if hf_split == "train":
            train_df = df

    assert train_df is not None
    plot_path = OUTPUTS_DIR / "m2_text_before_after.png"
    summary["train_preprocessing_stats"] = _save_before_after_plot(train_df, plot_path)

    # Concrete before/after examples for the Module 2 report table
    demo_inputs = [
        "i didnt feel humiliated",
        "i feel so dazed a href http twitter",
        "I can't believe this worked!! Check https://example.com #excited",
        "i am not happy about what happened yesterday",
    ]
    summary["before_after_examples"] = [
        {"raw": s, "clean": preprocess_text(s)} for s in demo_inputs
    ]

    summary_path = OUTPUTS_DIR / "m2_text_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = build_processed_splits()
    print(json.dumps(result, indent=2))
