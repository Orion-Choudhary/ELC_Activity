"""Module 1: Exploratory Data Analysis & Information-Theoretic Audit of dair-ai/emotion.

Covers all 4 mandatory Module 1 Textual EDA tasks from Assessment Module ELC.pdf (p. 3):
  1. Word frequency extraction (raw content & overall frequencies)
  2. Stopword identification (share of corpus + chi-squared / Mutual Information proof)
  3. Sample sentence analysis (representative examples across all 6 emotion classes)
  4. Text length distribution (word & character quantiles, skewness, per-class boxplots)

Plus advanced data-science hygiene diagnostics:
  - Class imbalance ratio and normalized Shannon entropy H(Y) / log2(K)
  - Exact duplicate, conflicting-label, and cross-split leakage audit
  - Empirical chi-squared & discrete Mutual Information I(w; Y) of stopwords on train only

Run:
    python src/m1_eda.py
"""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
import sys

from datasets import load_dataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from nltk.corpus import stopwords
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.feature_selection import chi2

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    DATASET_CONFIG,
    DATASET_NAME,
    LABEL_ID_TO_NAME,
    OUTPUTS_DIR,
)
from src.plot_style import ACCENT, CORAL, EMOTION_COLORS, NAVY, apply_studio_style, clean_ax  # noqa: E402


def compute_entropy(counts: np.ndarray) -> tuple[float, float]:
    """Return Shannon entropy H(Y) in bits and normalized entropy H(Y)/log2(K)."""
    p = counts / counts.sum()
    p = p[p > 0]
    h_bits = float(-np.sum(p * np.log2(p)))
    h_norm = float(h_bits / np.log2(len(counts)))
    return h_bits, h_norm


def compute_token_mi_chi2(texts: list[str], labels: np.ndarray) -> pd.DataFrame:
    """Compute binary-presence chi2, p-value, and exact discrete MI I(w; Y) in bits on train."""
    cv = CountVectorizer(binary=True, min_df=5, token_pattern=r"(?u)\b[a-z]+\b")
    xb = cv.fit_transform(texts)
    vocab = cv.get_feature_names_out()
    chi2_vals, p_vals = chi2(xb, labels)

    n_docs = len(labels)
    classes, class_counts = np.unique(labels, return_counts=True)
    p_y = class_counts / n_docs

    doc_freq = np.asarray(xb.sum(axis=0)).ravel()
    p_x1 = doc_freq / n_docs
    p_x0 = 1.0 - p_x1
    mi_bits = np.zeros(len(vocab), dtype=np.float64)

    for c_idx, c in enumerate(classes):
        mask = labels == c
        n_c = int(mask.sum())
        n_x1_c = np.asarray(xb[mask].sum(axis=0)).ravel()
        n_x0_c = n_c - n_x1_c
        p1c = n_x1_c / n_docs
        p0c = n_x0_c / n_docs
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = np.where(p1c > 0, p1c * np.log2(p1c / (p_x1 * p_y[c_idx])), 0.0)
            t0 = np.where(p0c > 0, p0c * np.log2(p0c / (p_x0 * p_y[c_idx])), 0.0)
        mi_bits += t1 + t0

    sw = set(stopwords.words("english"))
    return pd.DataFrame({
        "token": vocab,
        "doc_freq": doc_freq.astype(int),
        "chi2": chi2_vals,
        "p_value": p_vals,
        "mi_bits": mi_bits,
        "is_nltk_stopword": [t in sw for t in vocab],
    })


def run_eda() -> dict[str, object]:
    """Run full Module 1 EDA and save summary JSON + publication-quality plots."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_studio_style()

    ds = load_dataset(DATASET_NAME, DATASET_CONFIG)
    dfs = {k: ds[k].to_pandas() for k in ("train", "validation", "test")}
    for df in dfs.values():
        df["label_name"] = df["label"].map(LABEL_ID_TO_NAME)
        df["word_count"] = df["text"].str.split().str.len()
        df["char_count"] = df["text"].str.len()

    train_df = dfs["train"]

    # 1. Split sizes, class counts, entropy & imbalance ratio
    split_stats: dict[str, object] = {}
    for split_name, df in dfs.items():
        vc = df["label"].value_counts().sort_index()
        h_bits, h_norm = compute_entropy(vc.values)
        conflicting = int((df.groupby("text")["label"].nunique() > 1).sum())
        split_stats[split_name] = {
            "rows": int(len(df)),
            "null_texts": int(df["text"].isna().sum()),
            "empty_texts": int((df["text"].str.strip() == "").sum()),
            "duplicate_texts": int(df.duplicated(subset=["text"]).sum()),
            "conflicting_label_texts": conflicting,
            "entropy_bits": round(h_bits, 4),
            "normalized_entropy": round(h_norm, 4),
            "imbalance_ratio_max_min": round(float(vc.max() / vc.min()), 2),
            "class_counts": {
                LABEL_ID_TO_NAME[int(k)]: {
                    "count": int(v),
                    "pct": round(float(v / len(df) * 100.0), 2),
                }
                for k, v in vc.items()
            },
        }

    # Cross-split overlap audit
    tr_set = set(dfs["train"]["text"])
    va_set = set(dfs["validation"]["text"])
    te_set = set(dfs["test"]["text"])
    overlap_audit = {
        "train_intersect_val": int(len(tr_set & va_set)),
        "train_intersect_test": int(len(tr_set & te_set)),
        "val_intersect_test": int(len(va_set & te_set)),
    }

    # 2. Word frequency & stopword identification on train
    sw = set(stopwords.words("english"))
    all_tokens = [tok for s in train_df["text"] for tok in s.split()]
    token_counts = Counter(all_tokens)
    sw_counts = Counter({w: c for w, c in token_counts.items() if w in sw})
    non_sw_counts = Counter({w: c for w, c in token_counts.items() if w not in sw})

    total_tokens = len(all_tokens)
    total_sw_tokens = sum(sw_counts.values())

    # Surface hygiene audit on train
    surface_audit = {
        "rows_with_uppercase": int(train_df["text"].str.contains(r"[A-Z]").sum()),
        "rows_with_digits": int(train_df["text"].str.contains(r"\d").sum()),
        "rows_with_punctuation": int(train_df["text"].str.contains(r"[^a-z0-9\s]").sum()),
        "rows_with_html_url_artifacts": int(train_df["text"].str.contains(r"\b(?:http|www|href)\b", case=False).sum()),
    }

    # 3. Information-theoretic stopword & discriminative-word proof (train only)
    tok_mi_df = compute_token_mi_chi2(train_df["text"].tolist(), train_df["label"].values)
    top_mi_overall = tok_mi_df.sort_values("mi_bits", ascending=False).head(15)
    top_sw_chi2 = tok_mi_df[tok_mi_df["is_nltk_stopword"]].sort_values("chi2", ascending=False).head(10)

    # 4. Sample sentence analysis (first clean representative per class in train)
    sample_sentences = {}
    for cid, cname in LABEL_ID_TO_NAME.items():
        sub = train_df[train_df["label"] == cid]
        row = sub.iloc[0]
        sample_sentences[cname] = {
            "text": str(row["text"]),
            "word_count": int(row["word_count"]),
            "char_count": int(row["char_count"]),
        }

    # 5. Text length distribution stats (train)
    wl = train_df["word_count"]
    cl = train_df["char_count"]
    length_stats = {
        "word_count": {
            "min": int(wl.min()),
            "p25": float(wl.quantile(0.25)),
            "median": float(wl.median()),
            "mean": round(float(wl.mean()), 2),
            "p75": float(wl.quantile(0.75)),
            "p95": float(wl.quantile(0.95)),
            "max": int(wl.max()),
            "std": round(float(wl.std()), 2),
            "skewness": round(float(wl.skew()), 3),
        },
        "char_count": {
            "min": int(cl.min()),
            "median": float(cl.median()),
            "mean": round(float(cl.mean()), 2),
            "p95": float(cl.quantile(0.95)),
            "max": int(cl.max()),
            "std": round(float(cl.std()), 2),
        },
    }

    # --- Plot 1: Class Distribution Across Splits ---
    class_order = [LABEL_ID_TO_NAME[i] for i in range(len(LABEL_ID_TO_NAME))]
    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    vc_train = train_df["label_name"].value_counts().reindex(class_order)
    bar_colors = [EMOTION_COLORS[c] for c in class_order]
    bars = ax.bar(vc_train.index, vc_train.values, color=bar_colors, width=0.62, edgecolor="none")
    for bar, val in zip(bars, vc_train.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + 95,
            f"{val:,}\n({val / len(train_df) * 100:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=8.6,
            color="#334155",
        )
    clean_ax(ax, grid_axis="y")
    ax.set_title(
        f"Class distribution in train (n={len(train_df):,}, imbalance {split_stats['train']['imbalance_ratio_max_min']}x, H={split_stats['train']['entropy_bits']} bits)",
        loc="left",
    )
    ax.set_ylabel("Samples")
    ax.set_ylim(0, vc_train.max() * 1.18)
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "m1_class_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # --- Plot 2: Word Frequency & Stopword Identification ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    top_sw = sw_counts.most_common(15)
    axes[0].barh([w for w, _ in reversed(top_sw)], [c for _, c in reversed(top_sw)], color=CORAL, height=0.68)
    clean_ax(axes[0], grid_axis="x")
    axes[0].set_title(f"Top 15 NLTK stopwords ({total_sw_tokens / total_tokens * 100:.1f}% of train tokens)", loc="left")
    axes[0].set_xlabel("Frequency")

    top_non_sw = non_sw_counts.most_common(15)
    axes[1].barh([w for w, _ in reversed(top_non_sw)], [c for _, c in reversed(top_non_sw)], color=NAVY, height=0.68)
    clean_ax(axes[1], grid_axis="x")
    axes[1].set_title("Top 15 non-stopword content tokens (train)", loc="left")
    axes[1].set_xlabel("Frequency")

    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "m1_word_and_stopword_freq.png", bbox_inches="tight")
    plt.close(fig)

    # --- Plot 3: Text Length Distribution & Per-Class Spread ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    sns.histplot(train_df["word_count"], bins=33, kde=True, ax=axes[0], color=NAVY, alpha=0.72, edgecolor="white", linewidth=0.4)
    axes[0].axvline(wl.median(), color=ACCENT, linestyle="--", linewidth=1.6, label=f"Median = {wl.median():.0f}")
    axes[0].axvline(wl.mean(), color=CORAL, linestyle=":", linewidth=1.8, label=f"Mean = {wl.mean():.1f}")
    clean_ax(axes[0], grid_axis="y")
    axes[0].set_title(f"Word length distribution (train, skew={wl.skew():.2f})", loc="left")
    axes[0].set_xlabel("Words per message")
    axes[0].set_ylabel("Count")
    axes[0].legend()

    sns.boxplot(
        data=train_df,
        x="label_name",
        y="word_count",
        order=class_order,
        palette=EMOTION_COLORS,
        hue="label_name",
        legend=False,
        width=0.56,
        linewidth=1.1,
        fliersize=2.2,
        ax=axes[1],
    )
    clean_ax(axes[1], grid_axis="y")
    axes[1].set_title("Word length by emotion class (train)", loc="left")
    axes[1].set_xlabel("Emotion class")
    axes[1].set_ylabel("Words per message")

    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "m1_text_length_distribution.png", bbox_inches="tight")
    plt.close(fig)

    # --- Plot 4: Top Discriminative Tokens by Mutual Information I(w; Y) ---
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    top_mi_plot = top_mi_overall.iloc[::-1]
    ax.barh(top_mi_plot["token"], top_mi_plot["mi_bits"], color=ACCENT, height=0.68)
    clean_ax(ax, grid_axis="x")
    ax.set_title("Top 15 emotion-discriminative tokens by mutual information I(w; Y)", loc="left")
    ax.set_xlabel("Mutual information (bits)")
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "m1_mutual_information_tokens.png", bbox_inches="tight")
    plt.close(fig)

    summary = {
        "dataset_name": DATASET_NAME,
        "dataset_config": DATASET_CONFIG,
        "source_url": "https://huggingface.co/datasets/dair-ai/emotion",
        "modality": "Textual Data",
        "problem_domain": "Social media emotion recognition / real-time mood & alert monitoring",
        "total_rows_all_splits": int(sum(len(df) for df in dfs.values())),
        "splits": split_stats,
        "cross_split_overlap_audit": overlap_audit,
        "train_surface_audit": surface_audit,
        "train_token_stats": {
            "total_tokens": int(total_tokens),
            "unique_tokens": int(len(token_counts)),
            "stopword_tokens": int(total_sw_tokens),
            "stopword_share_pct": round(float(total_sw_tokens / total_tokens * 100.0), 2),
            "top_15_stopwords": top_sw,
            "top_15_non_stopwords": top_non_sw,
        },
        "train_top_10_stopwords_by_chi2": top_sw_chi2[["token", "doc_freq", "chi2", "p_value", "mi_bits"]].round(6).to_dict(orient="records"),
        "train_top_15_tokens_by_mi": top_mi_overall[["token", "doc_freq", "chi2", "mi_bits"]].round(6).to_dict(orient="records"),
        "length_stats_train": length_stats,
        "sample_sentences_per_class": sample_sentences,
    }

    out_json = OUTPUTS_DIR / "m1_eda_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    eda_summary = run_eda()
    print(f"Saved Module 1 EDA summary -> {OUTPUTS_DIR / 'm1_eda_summary.json'}")
    print(f"Total rows: {eda_summary['total_rows_all_splits']} | Train stopword share: {eda_summary['train_token_stats']['stopword_share_pct']}%")
    print(f"Cross-split overlaps: {eda_summary['cross_split_overlap_audit']}")
    print(f"Train surface audit: {eda_summary['train_surface_audit']}")
