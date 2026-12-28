"""Run from the project root. Fill docs/m6_team_template.csv in data/raw/m6_team.csv."""
import json
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (DATA_RAW_DIR, EXPERIMENTS_LOG_PATH, LABEL_NAME_TO_ID,
                        METRICS_PATH, OUTPUTS_DIR, PIPELINE_PATH)
from src.m5_live import predict, top_terms

UNEXPECTED = {
    "Neutral": "The meeting starts at 4 PM.",
    "Sarcasm": "Oh wonderful, another power cut just before my deadline.",
    "Technical": "NullPointerException at line 42.",
    "Mixed": "I am excited to graduate but sad to leave my friends.",
}
BASES = [
    ("happy", "happpy"), ("terrified", "terrifed"), ("furious", "furiuos"),
    ("sad", "sadd"), ("surprised", "surprisd"), ("loved", "lovved"),
]


def main():
    pipe = joblib.load(PIPELINE_PATH)
    rows = []

    def record(experiment, condition, text, author="", intended=""):
        r = predict(pipe, text)
        row = dict(experiment=experiment, condition=condition, text=text,
                   clean_text=r["clean"], prediction=r["predicted_label"],
                   confidence=r["confidence"], author=author, intended=intended)
        rows.append(row)
        if experiment == 2:
            terms = top_terms(pipe, r)
            row["matched"] = row["prediction"] == intended
            row["top_term"] = terms[0][0] if terms and terms[0][1] > 0 else ""
        return row

    notes = ["# Model behavior", "", "## 1. Unexpected inputs", ""]
    for kind, text in UNEXPECTED.items():
        r = record(1, kind, text)
        notes.append(f"- {kind} — “{text}” → {r['prediction']} ({r['confidence']:.1%}).")
    notes.extend(["", "The classifier must select one of six emotions even for facts and error logs. "
                  "TF-IDF weights words and adjacent pairs, so a positive cue like “wonderful” can outweigh "
                  "sarcastic intent. A single winning label also hides competing feelings in the graduation example.",
                  "", "## 2. Teammate messages", ""])
    path = DATA_RAW_DIR / "m6_team.csv"
    team = None
    if path.exists():
        team = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif EXPERIMENTS_LOG_PATH.exists():
        # Raw inputs are gitignored. Recover only the original labels and text
        # on a fresh checkout, and recompute all predictions from scratch.
        previous = pd.read_csv(EXPERIMENTS_LOG_PATH, keep_default_na=False)
        saved = previous.loc[previous.experiment == 2, ["author", "text", "intended"]]
        if not saved.empty:
            team = saved.copy()
    if team is not None:
        for col in ("author", "text", "intended"):
            team[col] = team[col].str.strip()
        team.intended = team.intended.str.lower()
        if (set(team.author) != {"Utkarsh", "Prerna", "Abhinav", "Rohin"}
                or team.author.value_counts().min() < 2 or team.text.eq("").any()
                or team.text.str.lower().duplicated().any()
                or not team.intended.isin(LABEL_NAME_TO_ID).all()):
            raise ValueError("Provide two or more distinct labeled sentences per teammate.")
        results = [record(2, "Team", x.text, x.author, x.intended) for x in team.itertuples()]
        hits = sum(x["prediction"] == x["intended"] for x in results)
        baseline = json.loads(METRICS_PATH.read_text())["test"]["accuracy"]
        acc = hits / len(results)
        low = sum(x["confidence"] < .5 for x in results)
        notes.extend([
            f"The model matched {hits}/{len(results)} intended emotions ({acc:.1%}) versus "
            f"{baseline:.2%} on the held-out test set ({100*(acc-baseline):+.2f} percentage points). "
            f"{low} of {len(results)} predictions fell below the dashboard’s 50% confidence threshold.",
            "", "| Author | Intended | Predicted | Confidence | Strongest positive feature |",
            "|---|---|---|---:|---|",
        ])
        for r in results:
            notes.append(f"| {r['author']} | {r['intended']} | {r['prediction']} | "
                         f"{r['confidence']:.2%} | {r['top_term'] or '—'} |")
        notes.extend(["", "TF-IDF assigns weights to individual words and adjacent pairs. "
                      "The strongest feature shows one contribution to the predicted class score. "
                      "The model can miss emotions implied by the whole situation, especially when "
                      "the writer never names the feeling. Each message changes the observed accuracy "
                      f"by {100/len(results):g} percentage points, so the gap is descriptive only."])
        for r in results:
            if "knocking softly" in r["text"] and r["intended"] == "fear" and not r["matched"]:
                notes.extend(["", f"In {r['author']}’s example, persistent knocking while home alone "
                              f"implies fear. The model chose {r['prediction']} instead."])
    else:
        notes.append("Pending original sentences. Copy docs/m6_team_template.csv to data/raw/m6_team.csv, "
                     "fill in the text and intended emotion, then rerun python src/m6_experiments.py. "
                     "Use sadness, joy, love, anger, fear or surprise.")

    for word, typo in BASES:
        text = "I feel " + word
        base = record(3, "Base", text)
        for kind, changed in {
            "Emoji": text + " 😂", "Slang": text + " yaar",
            "Caps": text.upper(), "Punctuation": text + "!!!",
            "Negation": "I do not feel " + word, "Typo": "I feel " + typo,
        }.items():
            r = record(3, kind, changed)
            r.update(base_text=text, base_prediction=base["prediction"],
                     base_confidence=base["confidence"],
                     shift_pp=100*(r["confidence"]-base["confidence"]),
                     flipped=r["prediction"] != base["prediction"])
    df = pd.DataFrame(rows)
    df.to_csv(EXPERIMENTS_LOG_PATH, index=False)
    variants = df.dropna(subset=["shift_pp"])
    notes.extend(["", "## 3. One change at a time", "",
                  "Shifts compare the highest probability before and after each edit, even if the winning class changes.", ""])
    reasons = {
        "Emoji": "The cleaner removes emoji.",
        "Caps": "Lowercasing restores the same tokens.",
        "Punctuation": "The cleaner strips exclamation marks.",
        "Slang": "An extra word matters only if it activates learned features.",
        "Negation": "The cleaner keeps ‘not’, but phrase weights need not reverse polarity.",
        "Typo": "Misspellings can remove familiar words and their adjacent pairs.",
    }
    for kind, group in variants.groupby("condition"):
        notes.append(f"- {kind} — {int(group.flipped.sum())}/6 label changes, "
                     f"{group.shift_pp.mean():+.2f} percentage points on average. {reasons[kind]}")
    (OUTPUTS_DIR / "m6_observations.md").write_text("\n".join(notes)+"\n", encoding="utf8")
    from src.plot_style import apply_studio_style

    apply_studio_style()
    table = variants.pivot(index="base_text", columns="condition", values="shift_pp")
    fig, ax = plt.subplots(figsize=(10.2, 4.6), layout="constrained")
    limit = max(1, abs(table.values).max())
    ax.imshow(table.values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table)), table.index)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Change in winning confidence across single-condition edits (percentage points)", loc="left", pad=12)
    for i, row in enumerate(table.values):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:+.1f}" if abs(v) >= .05 else "0.0", ha="center", va="center",
                    fontsize=9.2, fontweight="semibold" if abs(v) > 5 else "normal",
                    color="white" if abs(v) > .55*limit else "#0f172a")
    fig.savefig(OUTPUTS_DIR / "m6_perturbation_shifts.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
