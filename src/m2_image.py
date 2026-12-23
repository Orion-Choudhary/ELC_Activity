"""Module 2 (Image): Preprocessing pipeline for Member 2 (Prerna Garg).

Applies all four listed Image preprocessing techniques from Assessment Module ELC.pdf (p. 5):
  1. Resizing (256x256) and min-max/scale normalization of pixel values to [0.0, 1.0].
  2. Grayscale conversion (luminance channel via ITU-R BT.601 weights in OpenCV).
  3. Denoising with Gaussian (3x3, sigma=1.0) and Median (3x3) filters, quantified
     by Laplacian sharpness variance on the real image AND a controlled salt-and-pepper
     noise PSNR benchmark (fixed seed=42) across both 3x3 and 5x5 kernels.
  4. Image augmentation (horizontal flip + +15 deg rotation + 1.20x brightness scaling).

Run:
    python scripts/prepare_image_sample.py   # once, if data/raw/sample_image.png is absent
    python src/m2_image.py
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_RAW_DIR, OUTPUTS_DIR  # noqa: E402

TARGET_SIZE = (256, 256)  # (width, height)
GAUSSIAN_KERNEL = (3, 3)
GAUSSIAN_SIGMA = 1.0
MEDIAN_KERNEL = 3
ROTATION_DEG = 15.0
BRIGHTNESS_FACTOR = 1.20
SP_NOISE_PROB = 0.04  # 2% salt + 2% pepper for controlled filter comparison
SEED = 42


def find_sample_image() -> Path:
    """Locate data/raw/sample_image.(png|jpg|jpeg)."""
    for name in ("sample_image.png", "sample_image.jpg", "sample_image.jpeg"):
        candidate = DATA_RAW_DIR / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No sample_image.(png|jpg|jpeg) found in {DATA_RAW_DIR}. "
        "Run `python scripts/prepare_image_sample.py` or drop your own photo there."
    )


def laplacian_variance(gray_u8: np.ndarray) -> float:
    """Compute variance of the Laplacian as a focus/sharpness (high-frequency) metric."""
    return float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())


def compute_psnr(reference_u8: np.ndarray, test_u8: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (dB) between two uint8 images."""
    mse = float(np.mean((reference_u8.astype(np.float64) - test_u8.astype(np.float64)) ** 2))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * np.log10((255.0 ** 2) / mse))


def add_salt_and_pepper(gray_u8: np.ndarray, prob: float, seed: int) -> np.ndarray:
    """Add reproducible salt-and-pepper impulse noise for controlled filter comparison."""
    rng = np.random.default_rng(seed)
    noisy = gray_u8.copy()
    mask = rng.random(gray_u8.shape)
    noisy[mask < (prob / 2.0)] = 0
    noisy[mask > 1.0 - (prob / 2.0)] = 255
    return noisy


def run_image_preprocessing() -> dict[str, object]:
    """Execute Module 2 Image preprocessing, save 2x3 visual and JSON summary."""
    sample_path = find_sample_image()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load via PIL to preserve native RGB channel order
    raw_rgb = np.array(Image.open(sample_path).convert("RGB"), dtype=np.uint8)

    # 1. Resize (AREA downsampling minimizes aliasing) & normalize to [0.0, 1.0]
    resized_rgb = cv2.resize(raw_rgb, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    normalized_rgb = resized_rgb.astype(np.float32) / 255.0

    # 2. Convert to grayscale (explicit luminance channel)
    gray_u8 = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2GRAY)

    # 3. Noise reduction / smoothing on grayscale image
    gaussian_u8 = cv2.GaussianBlur(gray_u8, GAUSSIAN_KERNEL, sigmaX=GAUSSIAN_SIGMA)
    median_u8 = cv2.medianBlur(gray_u8, MEDIAN_KERNEL)

    # Controlled impulse-noise restoration test (3x3 vs 5x5 kernel comparison)
    noisy_sp_u8 = add_salt_and_pepper(gray_u8, prob=SP_NOISE_PROB, seed=SEED)
    gaussian_sp_u8 = cv2.GaussianBlur(noisy_sp_u8, GAUSSIAN_KERNEL, sigmaX=GAUSSIAN_SIGMA)
    median_sp_u8 = cv2.medianBlur(noisy_sp_u8, MEDIAN_KERNEL)
    gaussian_sp_5 = cv2.GaussianBlur(noisy_sp_u8, (5, 5), sigmaX=GAUSSIAN_SIGMA)
    median_sp_5 = cv2.medianBlur(noisy_sp_u8, 5)

    psnr_noisy = compute_psnr(gray_u8, noisy_sp_u8)
    psnr_gaussian_sp = compute_psnr(gray_u8, gaussian_sp_u8)
    psnr_median_sp = compute_psnr(gray_u8, median_sp_u8)
    psnr_gaussian_sp_5 = compute_psnr(gray_u8, gaussian_sp_5)
    psnr_median_sp_5 = compute_psnr(gray_u8, median_sp_5)

    # 4. Data augmentation: horizontal flip + rotation + brightness adjustment
    flipped = cv2.flip(resized_rgb, 1)
    h, w = flipped.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), ROTATION_DEG, 1.0)
    rotated = cv2.warpAffine(flipped, rot_mat, (w, h), borderMode=cv2.BORDER_REFLECT_101)
    augmented_rgb = np.clip(rotated.astype(np.float32) * BRIGHTNESS_FACTOR, 0, 255).astype(np.uint8)

    # Quantitative sharpness stats
    lap_gray = laplacian_variance(gray_u8)
    lap_gauss = laplacian_variance(gaussian_u8)
    lap_median = laplacian_variance(median_u8)

    # --- Save crisp 2x3 before/after figure ---
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.8))
    fig.suptitle("Module 2 — Image Preprocessing Pipeline (Before vs. After)", fontsize=14, fontweight="bold")

    panels = [
        (axes[0, 0], raw_rgb, None, f"1. Original RGB\n{raw_rgb.shape[1]}x{raw_rgb.shape[0]}x{raw_rgb.shape[2]} (uint8, 0–255)"),
        (axes[0, 1], normalized_rgb, None, f"2. Resized & Normalized\n{TARGET_SIZE[0]}x{TARGET_SIZE[1]}x3 (float32, 0.0–1.0)"),
        (axes[0, 2], gray_u8, "gray", f"3. Grayscale (Luminance)\nLaplacian Var = {lap_gray:.1f}"),
        (axes[1, 0], gaussian_u8, "gray", f"4a. Gaussian Blur 3x3 (σ={GAUSSIAN_SIGMA})\nLaplacian Var = {lap_gauss:.1f}"),
        (axes[1, 1], median_u8, "gray", f"4b. Median Filter 3x3\nLaplacian Var = {lap_median:.1f}"),
        (axes[1, 2], augmented_rgb, None, f"5. Augmented\nFlip + {ROTATION_DEG:.0f}° Rot + {BRIGHTNESS_FACTOR:.2f}x Bright"),
    ]
    for ax, img, cmap, title in panels:
        ax.imshow(img, cmap=cmap)
        ax.set_title(title, fontsize=10.5)
        ax.axis("off")

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.text(
        0.5,
        0.008,
        f"Controlled 4% salt-and-pepper benchmark (seed={SEED}): "
        f"Noisy = {psnr_noisy:.2f} dB  |  Gaussian 3x3 = {psnr_gaussian_sp:.2f} dB  |  Median 3x3 = {psnr_median_sp:.2f} dB  "
        f"(5x5: Gauss {psnr_gaussian_sp_5:.2f} vs Med {psnr_median_sp_5:.2f} dB)",
        ha="center",
        fontsize=9.5,
        color="#333333",
    )
    plot_path = OUTPUTS_DIR / "m2_image_before_after.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)

    summary: dict[str, object] = {
        "sample_file": str(sample_path.relative_to(ROOT_DIR)),
        "techniques_applied": [
            f"Resize to {TARGET_SIZE[0]}x{TARGET_SIZE[1]} (INTER_AREA) and pixel normalization to [0.0, 1.0]",
            "RGB-to-grayscale luminance conversion (OpenCV COLOR_RGB2GRAY)",
            f"Noise reduction / smoothing via Gaussian ({GAUSSIAN_KERNEL}, sigma={GAUSSIAN_SIGMA}) and Median ({MEDIAN_KERNEL}x{MEDIAN_KERNEL}) filters",
            f"Augmentation: horizontal flip, +{ROTATION_DEG:.0f} deg rotation (reflect border), {BRIGHTNESS_FACTOR:.2f}x brightness scaling",
        ],
        "original": {
            "shape_hwc": [int(x) for x in raw_rgb.shape],
            "dtype": str(raw_rgb.dtype),
            "pixel_min": int(raw_rgb.min()),
            "pixel_max": int(raw_rgb.max()),
            "pixel_mean": round(float(raw_rgb.mean()), 3),
            "pixel_std": round(float(raw_rgb.std()), 3),
        },
        "resized_normalized": {
            "shape_hwc": [int(x) for x in normalized_rgb.shape],
            "dtype": str(normalized_rgb.dtype),
            "pixel_min": round(float(normalized_rgb.min()), 4),
            "pixel_max": round(float(normalized_rgb.max()), 4),
            "pixel_mean": round(float(normalized_rgb.mean()), 4),
            "pixel_std": round(float(normalized_rgb.std()), 4),
            "memory_reduction_pct": round(float((1.0 - resized_rgb.size / raw_rgb.size) * 100.0), 2),
        },
        "grayscale_and_filtering": {
            "grayscale_shape_hw": [int(x) for x in gray_u8.shape],
            "grayscale_laplacian_var": round(lap_gray, 2),
            "gaussian_laplacian_var": round(lap_gauss, 2),
            "median_laplacian_var": round(lap_median, 2),
            "gaussian_sharpness_change_pct": round((lap_gauss / lap_gray - 1.0) * 100.0, 2),
            "median_sharpness_change_pct": round((lap_median / lap_gray - 1.0) * 100.0, 2),
        },
        "controlled_salt_and_pepper_benchmark": {
            "noise_probability": SP_NOISE_PROB,
            "seed": SEED,
            "noisy_psnr_db": round(psnr_noisy, 2),
            "gaussian_3x3_psnr_db": round(psnr_gaussian_sp, 2),
            "median_3x3_psnr_db": round(psnr_median_sp, 2),
            "median_3x3_gain_over_gaussian_3x3_db": round(psnr_median_sp - psnr_gaussian_sp, 2),
            "gaussian_5x5_psnr_db": round(psnr_gaussian_sp_5, 2),
            "median_5x5_psnr_db": round(psnr_median_sp_5, 2),
        },
        "augmentation": {
            "horizontal_flip": True,
            "rotation_deg": ROTATION_DEG,
            "brightness_factor": BRIGHTNESS_FACTOR,
            "augmented_mean_pixel": round(float(augmented_rgb.mean()), 3),
            "augmented_std_pixel": round(float(augmented_rgb.std()), 3),
        },
        "plot_path": str(plot_path.relative_to(ROOT_DIR)),
    }

    summary_path = OUTPUTS_DIR / "m2_image_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    out = run_image_preprocessing()
    print(json.dumps(out, indent=2))
