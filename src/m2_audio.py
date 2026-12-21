"""Module 2 (Audio): Audio preprocessing pipeline (mono/resample/trim, bandpass, Mel/MFCC).

Applies 3 preprocessing & feature-extraction techniques to data/raw/sample_audio.wav:
  1. Convert stereo to mono, resample to 16,000 Hz, and trim leading/trailing silence.
  2. Apply a 4th-order zero-phase Butterworth bandpass filter (80-7500 Hz) for noise reduction.
  3. Extract a log-Mel spectrogram (64 bands) and MFCCs (13 coefficients).

Outputs:
  - outputs/m2_audio_before_after.png
  - outputs/m2_audio_summary.json

Run:
    python src/m2_audio.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import librosa
import librosa.display
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import butter, sosfiltfilt

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_RAW_DIR, OUTPUTS_DIR  # noqa: E402

SAMPLE_AUDIO_PATH = DATA_RAW_DIR / "sample_audio.wav"
PLOT_PATH = OUTPUTS_DIR / "m2_audio_before_after.png"
SUMMARY_PATH = OUTPUTS_DIR / "m2_audio_summary.json"

TARGET_SR = 16000
TRIM_TOP_DB = 25
BANDPASS_LOW_HZ = 80.0
BANDPASS_HIGH_HZ = 7500.0
FILTER_ORDER = 4
N_FFT = 512
HOP_LENGTH = 160
N_MELS = 64
N_MFCC = 13


def rms_energy(signal: np.ndarray) -> float:
    """Compute root-mean-square energy of a waveform."""
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(signal, dtype=np.float64))))


def apply_bandpass_filter(
    signal: np.ndarray,
    sr: int,
    low_hz: float = BANDPASS_LOW_HZ,
    high_hz: float = BANDPASS_HIGH_HZ,
    order: int = FILTER_ORDER,
) -> tuple[np.ndarray, float, float]:
    """Apply a zero-phase Butterworth bandpass filter safely below Nyquist."""
    nyquist = 0.5 * sr
    low = max(1.0, min(low_hz, nyquist * 0.2))
    high = min(high_hz, nyquist * 0.95)
    sos = butter(order, [low / nyquist, high / nyquist], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, signal).astype(np.float32)
    return filtered, float(low), float(high)


def process_audio(audio_path: Path = SAMPLE_AUDIO_PATH) -> dict[str, object]:
    """Run all Module 2 audio preprocessing steps and save plot + JSON summary."""
    if not audio_path.exists():
        raise FileNotFoundError(
            f"Missing audio sample at {audio_path}.\n"
            "Place a short .wav clip (e.g., 5-10 s voice clip or CC0 .wav) at "
            "data/raw/sample_audio.wav and record its source/license in data/raw/README.md."
        )

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load preserving original sample rate and channel layout
    y_raw, orig_sr = librosa.load(str(audio_path), sr=None, mono=False)
    orig_channels = 1 if y_raw.ndim == 1 else int(y_raw.shape[0])
    y_raw_mono = y_raw if y_raw.ndim == 1 else librosa.to_mono(y_raw)
    orig_num_samples = int(y_raw_mono.shape[0])
    orig_duration = float(orig_num_samples / orig_sr)
    orig_rms = rms_energy(y_raw_mono)
    orig_peak = float(np.max(np.abs(y_raw_mono))) if y_raw_mono.size else 0.0

    # Technique 1: Mono conversion + resampling to 16 kHz + silence trimming
    y_resampled = librosa.resample(y_raw_mono, orig_sr=orig_sr, target_sr=TARGET_SR)
    y_trimmed, trim_indices = librosa.effects.trim(y_resampled, top_db=TRIM_TOP_DB)
    if y_trimmed.size == 0:
        y_trimmed = y_resampled

    # Technique 2: Zero-phase Butterworth bandpass noise-reduction filter
    y_filtered, applied_low_hz, applied_high_hz = apply_bandpass_filter(y_trimmed, sr=TARGET_SR)
    new_num_samples = int(y_filtered.shape[0])
    new_duration = float(new_num_samples / TARGET_SR)
    trimmed_duration = float(max(0.0, orig_duration - new_duration))
    trimmed_pct = float((trimmed_duration / orig_duration * 100.0) if orig_duration > 0 else 0.0)
    new_rms = rms_energy(y_filtered)
    new_peak = float(np.max(np.abs(y_filtered))) if y_filtered.size else 0.0

    # Technique 3: Log-Mel spectrogram & MFCC extraction
    mel_spec = librosa.feature.melspectrogram(
        y=y_filtered,
        sr=TARGET_SR,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
    )
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    mfccs = librosa.feature.mfcc(
        y=y_filtered,
        sr=TARGET_SR,
        n_mfcc=N_MFCC,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
    )

    # Save 4-panel before/after visualization
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    librosa.display.waveshow(y_raw_mono, sr=orig_sr, ax=axes[0, 0], color="#4C72B0")
    axes[0, 0].set_title(
        f"Raw Audio ({orig_sr:,} Hz, {orig_channels} ch, {orig_duration:.2f} s, RMS={orig_rms:.4f})"
    )
    axes[0, 0].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Amplitude")
    axes[0, 0].grid(alpha=0.3)

    librosa.display.waveshow(y_filtered, sr=TARGET_SR, ax=axes[0, 1], color="#55A868")
    axes[0, 1].set_title(
        f"Preprocessed: Mono {TARGET_SR:,} Hz + Trimmed + Bandpass {applied_low_hz:.0f}-{applied_high_hz:.0f} Hz\n"
        f"({new_duration:.2f} s, -{trimmed_pct:.1f}% silence, RMS={new_rms:.4f})"
    )
    axes[0, 1].set_xlabel("Time (s)")
    axes[0, 1].set_ylabel("Amplitude")
    axes[0, 1].grid(alpha=0.3)

    img_mel = librosa.display.specshow(
        mel_db,
        sr=TARGET_SR,
        hop_length=HOP_LENGTH,
        x_axis="time",
        y_axis="mel",
        ax=axes[1, 0],
        cmap="magma",
    )
    axes[1, 0].set_title(f"Log-Mel Spectrogram ({N_MELS} Mel bands, dB)")
    fig.colorbar(img_mel, ax=axes[1, 0], format="%+2.0f dB")

    img_mfcc = librosa.display.specshow(
        mfccs,
        sr=TARGET_SR,
        hop_length=HOP_LENGTH,
        x_axis="time",
        ax=axes[1, 1],
        cmap="coolwarm",
    )
    axes[1, 1].set_title(f"MFCCs ({N_MFCC} Coefficients)")
    axes[1, 1].set_ylabel("MFCC Index")
    fig.colorbar(img_mfcc, ax=axes[1, 1])

    plt.tight_layout()
    fig.savefig(PLOT_PATH, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary: dict[str, object] = {
        "sample_file": str(audio_path.relative_to(ROOT_DIR)),
        "techniques_applied": [
            f"Stereo-to-mono conversion, resample to {TARGET_SR} Hz, and silence trimming (top_db={TRIM_TOP_DB})",
            f"{FILTER_ORDER}th-order zero-phase Butterworth bandpass filter ({applied_low_hz:.0f}-{applied_high_hz:.0f} Hz)",
            f"Log-Mel spectrogram ({N_MELS} bands) and MFCC extraction ({N_MFCC} coefficients)",
        ],
        "original": {
            "sample_rate_hz": int(orig_sr),
            "channels": orig_channels,
            "num_samples": orig_num_samples,
            "duration_sec": round(orig_duration, 4),
            "rms_energy": round(orig_rms, 6),
            "peak_amplitude": round(orig_peak, 6),
        },
        "preprocessed": {
            "sample_rate_hz": int(TARGET_SR),
            "channels": 1,
            "num_samples": new_num_samples,
            "duration_sec": round(new_duration, 4),
            "trimmed_duration_sec": round(trimmed_duration, 4),
            "trimmed_pct": round(trimmed_pct, 2),
            "trim_top_db": int(TRIM_TOP_DB),
            "trim_sample_indices_at_target_sr": [int(trim_indices[0]), int(trim_indices[1])],
            "bandpass_hz": [applied_low_hz, applied_high_hz],
            "rms_energy": round(new_rms, 6),
            "peak_amplitude": round(new_peak, 6),
        },
        "features": {
            "n_fft": int(N_FFT),
            "hop_length": int(HOP_LENGTH),
            "n_mels": int(N_MELS),
            "mel_spectrogram_shape": [int(x) for x in mel_db.shape],
            "n_mfcc": int(N_MFCC),
            "mfcc_shape": [int(x) for x in mfccs.shape],
            "mfcc_mean_per_coeff": [round(float(v), 4) for v in np.mean(mfccs, axis=1)],
            "mfcc_std_per_coeff": [round(float(v), 4) for v in np.std(mfccs, axis=1)],
        },
        "plot_path": str(PLOT_PATH.relative_to(ROOT_DIR)),
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    result = process_audio()
    print(json.dumps(result, indent=2))
