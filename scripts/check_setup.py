"""One-command Phase 0 setup checker for all four teammates."""

from importlib import import_module
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import (  # noqa: E402
    DATA_PROCESSED_DIR,
    DATA_RAW_DIR,
    DATASET_NAME,
    MODELS_DIR,
    OUTPUTS_DIR,
    REPORT_DIR,
    SUBGROUP,
    TEAM_MEMBERS,
)

REQUIRED_MODULES = [
    ("datasets", "datasets"),
    ("pandas", "pandas"),
    ("numpy", "numpy"),
    ("sklearn", "scikit-learn"),
    ("joblib", "joblib"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("nltk", "nltk"),
    ("streamlit", "streamlit"),
    ("PIL", "pillow"),
    ("cv2", "opencv-python-headless"),
    ("scipy", "scipy"),
    ("librosa", "librosa"),
    ("soundfile", "soundfile"),
]


def main() -> int:
    print(f"Python: {sys.version.split()[0]} ({sys.executable})")
    print(f"Project root: {ROOT_DIR}")
    print(f"SubGroup: {SUBGROUP} | Dataset: {DATASET_NAME}")
    print("Team:")
    for member in TEAM_MEMBERS:
        print(f"  - {member['role']}: {member['name']} ({member['roll_no']})")

    print("\nDirectories:")
    missing_dirs = []
    for folder in (DATA_RAW_DIR, DATA_PROCESSED_DIR, MODELS_DIR, OUTPUTS_DIR, REPORT_DIR):
        exists = folder.exists()
        status = "OK" if exists else "MISSING"
        print(f"  [{status}] {folder.relative_to(ROOT_DIR)}")
        if not exists:
            missing_dirs.append(folder)

    print("\nPackages:")
    missing_pkgs = []
    for import_name, pkg_name in REQUIRED_MODULES:
        try:
            mod = import_module(import_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"  [OK] {pkg_name} ({ver})")
        except Exception as exc:
            print(f"  [MISSING] {pkg_name} -> {exc.__class__.__name__}: {exc}")
            missing_pkgs.append(pkg_name)

    print("\nModule 2 Secondary Sample Files (in data/raw/):")
    image_ok = any((DATA_RAW_DIR / name).exists() for name in ("sample_image.jpg", "sample_image.jpeg", "sample_image.png"))
    audio_ok = (DATA_RAW_DIR / "sample_audio.wav").exists()
    ecg_ok = (DATA_RAW_DIR / "sample_ecg.csv").exists()
    print(f"  [{'OK' if image_ok else 'PENDING'}] sample_image.(jpg/jpeg/png) — Prerna (shared workstation with Utkarsh)")
    print(f"  [{'OK' if audio_ok else 'PENDING'}] sample_audio.wav — Abhinav")
    print(f"  [{'OK' if ecg_ok else 'PENDING'}] sample_ecg.csv — Rohin")

    if missing_dirs or missing_pkgs:
        print("\nSetup incomplete. Fix missing items above (e.g., pip install -r requirements.txt).")
        return 1
    print("\nAll required directories and Python packages are ready!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
