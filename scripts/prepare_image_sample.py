"""Generate data/raw/sample_image.png from SciPy's standard raccoon face sample."""

from pathlib import Path
import sys

from PIL import Image
import scipy.datasets

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.config import DATA_RAW_DIR  # noqa: E402


def main() -> None:
    # Derived from https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor
    rgb = scipy.datasets.face(gray=False)
    out_path = DATA_RAW_DIR / "sample_image.png"
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb, mode="RGB").save(out_path)
    print(f"Saved {rgb.shape[1]}x{rgb.shape[0]} RGB ({rgb.dtype}) -> {out_path}")


if __name__ == "__main__":
    main()
