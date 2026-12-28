"""Shared prediction path for the dashboard, parity check and experiments."""
import csv
import json
from datetime import datetime, timezone
from threading import Lock
from time import perf_counter

import joblib
import numpy as np
import pandas as pd

from src.config import (DATA_PROCESSED_DIR, LABEL_ID_TO_NAME, LATENCY_LOG_PATH,
                        OUTPUTS_DIR, PIPELINE_PATH)
from src.preprocess_text import preprocess_text

lock = Lock()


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
               raw_len_chars=len(text), preprocess_ms=(mid-start)*1000,
               infer_ms=(end-mid)*1000, total_ms=(end-start)*1000,
               predicted_label=label, confidence=scores[label])
    if source:
        with lock, LATENCY_LOG_PATH.open("a", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            if f.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
    return dict(**row, clean=clean, scores=scores)


def _coef_row(clf, class_index):
    if hasattr(clf, "coef_"):
        return clf.coef_[class_index]
    if hasattr(clf, "calibrated_classifiers_"):
        return np.mean([cc.estimator.coef_[class_index] for cc in clf.calibrated_classifiers_], axis=0)
    raise TypeError(f"Unsupported classifier for top_terms: {type(clf)}")


def top_terms(pipe, result):
    vec = pipe.named_steps["tfidf"]
    x = vec.transform([result["clean"]])
    i = list(result["scores"]).index(result["predicted_label"])
    weights = x.multiply(_coef_row(pipe.named_steps["clf"], i)).tocoo()
    terms = vec.get_feature_names_out()
    return [(terms[weights.col[j]], float(weights.data[j]))
            for j in weights.data.argsort()[::-1][:5]]


def parity():
    pipe = joblib.load(PIPELINE_PATH)
    test = pd.read_csv(DATA_PROCESSED_DIR / "test.csv", nrows=5)
    refs = json.loads((OUTPUTS_DIR / "m4_parity_check.json").read_text())["rows"]
    assert len(refs) == len(test) == 5
    for text, ref in zip(test.text, refs):
        r = predict(pipe, text)
        assert text == ref["text"] and r["predicted_label"] == ref["pred_label"]
        assert len(r["scores"]) == 6
        for label, value in r["scores"].items():
            np.testing.assert_allclose(value, ref["probabilities"][label], atol=1e-6, rtol=0)
    print("Passed: five labels and 30 probabilities within 1e-6.")


if __name__ == "__main__":
    parity()
