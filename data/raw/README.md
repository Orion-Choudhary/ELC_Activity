# Module 2 Secondary-Modality Sample Files

Primary modality (**Text**) uses `dair-ai/emotion` via Hugging Face `datasets` — no manual file needed here.

Module 2 requires preprocessing **all four modalities** (at least 2 techniques each). Place the three small sample files below in `data/raw/` and record their exact source/license in the table.

| Modality | Expected Filename | Owner | Source / License | Notes |
|---|---|---|---|---|
| **Image** | `sample_image.jpg` (or `.png`) | Prerna Garg (`1024160066`) *(shared workstation with Utkarsh)* | _TODO: own photo or open-licensed URL_ | Keep small for fast CPU processing |
| **Audio** | `sample_audio.wav` | Abhinav (`1024160080`) | _TODO: own short voice clip or open-licensed URL_ | Mono or stereo `.wav` both work |
| **EEG/ECG** | `sample_ecg.csv` *(ready locally)* | Rohin (`TBD`) | MIT-BIH Arrhythmia Database record 208 (lead MLII, excerpt starting 19:35, 360 Hz, mV) via `scipy.datasets.electrocardiogram()` (Moody & Mark, 2001, doi:10.13026/C2F305; PhysioNet) | First 60 s saved (21,600 samples; includes normal sinus rhythm + extrasystoles after 16 s + 60 Hz mains noise). Gitignored; regenerate via `python scripts/prepare_ecg_sample.py`. |
