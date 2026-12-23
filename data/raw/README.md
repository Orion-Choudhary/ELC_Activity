# Module 2 Secondary-Modality Sample Files

Primary modality (**Text**) uses `dair-ai/emotion` via Hugging Face `datasets` — no manual file needed here.

Module 2 requires preprocessing **all four modalities** (at least 2 techniques each). Place the three small sample files below in `data/raw/` and record their exact source/license in the table.

| Modality | Expected Filename | Owner | Source / License | Notes |
|---|---|---|---|---|
| **Image** | `sample_image.png` *(ready locally)* | Prerna Garg (`1024160066`) *(shared workstation with Utkarsh)* | SciPy standard raccoon face sample via `scipy.datasets.face(gray=False)` (derived from https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor) | 1024×768 RGB PNG (`uint8`). Gitignored; regenerate via `python scripts/prepare_image_sample.py`. |
| **Audio** | `sample_audio.wav` *(ready locally)* | Abhinav (`1024160080`) | LibriSpeech excerpt (`libri1` / `5703-47212-0000.ogg`, *The Ashiel Mystery* read by Garth Comira) via `librosa.example('libri1')` (`https://librosa.org/data/audio/5703-47212-0000.ogg`), CC-BY-4.0 | First 10.00 s saved at 22,050 Hz, mono WAV (gitignored). |
| **EEG/ECG** | `sample_ecg.csv` *(ready locally)* | Rohin (`TBD`) | MIT-BIH Arrhythmia Database record 208 (lead MLII, excerpt starting 19:35, 360 Hz, mV) via `scipy.datasets.electrocardiogram()` (Moody & Mark, 2001, doi:10.13026/C2F305; PhysioNet) | First 60 s saved (21,600 samples; includes normal sinus rhythm + extrasystoles after 16 s + 60 Hz mains noise). Gitignored; regenerate via `python scripts/prepare_ecg_sample.py`. |
