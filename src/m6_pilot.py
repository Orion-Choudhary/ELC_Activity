"""Score AI-written examples separately from the four-author experiment."""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import METRICS_PATH, OUTPUTS_DIR, PIPELINE_PATH
from src.m5_live import predict

EXAMPLES = [
    ("Direct", "joy", "I finally finished the project, and now I can sleep without feeling guilty."),
    ("Sarcasm", "anger", "Wow, the Wi-Fi stopped working just five minutes before the submission deadline. Perfect timing!"),
    ("Mixed", "sadness", "I'm happy my best friend got placed, but honestly, I'm going to miss having him around every day."),
    ("Mixed", "fear", "I've prepared well for tomorrow's viva, but I'm still scared I'll forget everything in front of the teacher."),
    ("Direct", "love", "My dad stayed awake till 2 AM just to make sure I reached my hostel safely, and that really meant a lot to me."),
    ("Direct", "surprise", "I genuinely thought I was going to fail, but somehow I ended up scoring among the highest in class."),
    ("Sarcasm", "anger", "Amazing, I woke up at 7 AM for a lecture that got cancelled after I reached college."),
    ("Mixed", "joy", "I'm exhausted after spending the entire day working on this project, but seeing everything finally come together makes me so happy."),
]


def main():
    pipe = joblib.load(PIPELINE_PATH)
    rows = []
    for i, (kind, target, text) in enumerate(EXAMPLES, 1):
        result = predict(pipe, text)
        label = result["predicted_label"]
        rows.append(dict(number=i, source="AI-written example", condition=kind,
                         text=text, clean_text=result["clean"], intended=target,
                         prediction=label, confidence=result["confidence"],
                         matched=label == target, **result["scores"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUTPUTS_DIR / "m6_pilot.csv", index=False)
    baseline = json.loads(METRICS_PATH.read_text())["test"]["accuracy"]
    print(df[["number", "condition", "intended", "prediction", "confidence", "matched"]])
    print(f"Pilot {df.matched.mean():.2%}, test {baseline:.2%}")


if __name__ == "__main__":
    main()
