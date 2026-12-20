# Module 2 Secondary-Modality Sample Files

Primary modality (**Text**) uses `dair-ai/emotion` via Hugging Face `datasets` — no manual file needed here.

Module 2 requires preprocessing **all four modalities** (at least 2 techniques each). Place the three small sample files below in `data/raw/` and record their exact source/license in the table.

| Modality | Expected Filename | Owner | Source / License | Notes |
|---|---|---|---|---|
| **Image** | `sample_image.jpg` (or `.png`) | Utkarsh Choudhary (`1024160079`) | _TODO: own photo or open-licensed URL_ | Keep small for fast CPU processing |
| **Audio** | `sample_audio.wav` | Abhinav (`1024160080`) | _TODO: own short voice clip or open-licensed URL_ | Mono or stereo `.wav` both work |
| **EEG/ECG** | `sample_ecg.csv` | Prerna Garg (`1024160066`) | _TODO: PhysioNet URL or `scipy.datasets.electrocardiogram()`_ | Single 1D numeric signal column (plus optional time column) |
