"""Module 2: filter, standardize and segment the first minute of record 208."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_RAW_DIR, OUTPUTS_DIR

FS = 360
WINDOW = FS * 2


def stats(x):
    return dict(mean=float(x.mean()), std=float(x.std()),
                rms=float(np.sqrt(np.mean(x**2))), peak_to_peak=float(np.ptp(x)))


def main():
    df = pd.read_csv(DATA_RAW_DIR / "sample_ecg.csv")
    t, raw = df.time_s.to_numpy(), df.ecg_mv.to_numpy()
    if (len(raw) != 60 * FS or not np.isfinite(raw).all()
            or not np.allclose(t, np.arange(len(raw)) / FS, atol=1e-7, rtol=0)
            or raw.std() == 0):
        raise ValueError("Expected one minute of varying ECG at 360 Hz. Run scripts/prepare_ecg_sample.py.")

    sos = signal.butter(4, [0.5, 40], btype="bandpass", fs=FS, output="sos")
    band = signal.sosfiltfilt(sos, raw)
    b, a = signal.iirnotch(60, Q=30, fs=FS)
    filtered = signal.filtfilt(b, a, band)
    z = (filtered - filtered.mean()) / filtered.std()
    windows = z.reshape(-1, WINDOW)

    # Compare spectra before standardization so both traces retain physical units.
    freq, before = signal.welch(raw, fs=FS, nperseg=4 * FS)
    _, after = signal.welch(filtered, fs=FS, nperseg=4 * FS)
    k = np.argmin(abs(freq - 60))
    reduction = float(10 * np.log10(before[k] / after[k]))
    summary = dict(record="MIT-BIH 208", sample_rate_hz=FS, samples=len(raw),
                   window_seconds=2, window_samples=WINDOW, window_count=len(windows),
                   raw_mv=stats(raw), filtered_mv=stats(filtered), normalized=stats(z),
                   welch_60hz_reduction_db=reduction)
    OUTPUTS_DIR.mkdir(exist_ok=True)
    (OUTPUTS_DIR / "m2_ecg_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")

    fig, axes = plt.subplots(3, figsize=(11, 8), layout="constrained")
    fig.suptitle("ECG preprocessing   /   MIT-BIH record 208     •     60 s at 360 Hz",
                 fontsize=16, weight="bold", color="#18334b")
    navy, teal = "#36557c", "#00796f"
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.18)
    for ax, x, color, title, unit in [
        (axes[0], raw, navy, "Raw signal", "Voltage (mV)"),
        (axes[1], z, teal, f"Filtered and standardized   /   {len(windows)} two-second windows", "Z-score")
    ]:
        ax.plot(t[:10*FS], x[:10*FS], lw=1, color=color)
        ax.set(xlim=(0, 10), xlabel="Time (s)", ylabel=unit)
        ax.set_title(title, loc="left", weight="bold", fontsize=11)
    for start in (0, 4, 8):
        axes[1].axvspan(start, start+2, color=teal, alpha=.09)
    ax = axes[2]
    ax.semilogy(freq, before, label="Raw", color=navy)
    ax.semilogy(freq, after, label="0.5–40 Hz bandpass + 60 Hz notch", color=teal)
    ax.axvline(60, ls="--", color="#c45b29")
    ax.set(xlim=(0, 80), xlabel="Frequency (Hz)", ylabel="Power (mV²/Hz)")
    ax.set_title(f"Welch spectrum   /   Power at 60 Hz fell by {reduction:.1f} dB",
                 loc="left", weight="bold", fontsize=11)
    ax.legend(frameon=False)
    fig.savefig(OUTPUTS_DIR / "m2_ecg_before_after.png", dpi=180)
    plt.close(fig)
    print(summary)


if __name__ == "__main__":
    main()
