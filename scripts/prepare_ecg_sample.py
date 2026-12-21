"""Generate data/raw/sample_ecg.csv from MIT-BIH record 208 via SciPy."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import scipy.datasets

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_RAW_DIR  # noqa: E402

SAMPLE_RATE_HZ = 360.0
DURATION_SECONDS = 60


def main() -> None:
    ecg = scipy.datasets.electrocardiogram()
    n_samples = int(SAMPLE_RATE_HZ * DURATION_SECONDS)
    time_s = np.arange(n_samples) / SAMPLE_RATE_HZ
    out_path = DATA_RAW_DIR / "sample_ecg.csv"
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"time_s": time_s, "ecg_mv": ecg[:n_samples]}).to_csv(out_path, index=False)
    print(f"Saved {n_samples} samples ({DURATION_SECONDS}s at {SAMPLE_RATE_HZ} Hz) -> {out_path}")


if __name__ == "__main__":
    main()
