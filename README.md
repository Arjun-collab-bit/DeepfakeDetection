# AudioGuard

**Deepfake speech detection using speech emotion and text sentiment analysis**

AudioGuard detects synthetic (text-to-speech) voices. It combines an acoustic emotion
network (CNN + BiLSTM) with text sentiment (VADER) and compares the two.
IU project *CSEMCSPCSP01 – Computer Science Project*, Phase 3.

## Results

Test set: 496 clips (240 genuine, 256 fake).

| Model | Clean acc. | Clean EER | Telephone acc. | Telephone EER |
|---|---:|---:|---:|---:|
| LFCC-GMM baseline (trained on clean audio) | 100.00 % | 0.00 % | 87.90 % | 10.29 % |
| AudioGuard v1 | 98.79 % | 0.83 % | 83.06 % | 10.00 % |
| AudioGuard v2 | 87.50 % | 1.21 % | 94.35 % | 1.82 % |
| **Ensemble (v1 + v2), final model** | **98.99 %** | **0.21 %** | **92.94 %** | **1.63 %** |

![Accuracy and EER of all models](docs/figures/results_comparison.png)

The text branch added no consistent benefit, because all clips use the same two neutral sentences.

## Dataset

- **Genuine:** 1,440 RAVDESS speech clips from 24 actors
- **Fake:** 1,664 clips from 26 macOS TTS voices reading the same two sentences
- No actor or voice appears in more than one split (see `data/manifest.csv`).

## Quick start

Needs Python 3.10–3.12. Generating the fake clips needs macOS.

```bash
git clone https://github.com/Arjun-collab-bit/DeepfakeDetection.git
cd DeepfakeDetection
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

```bash
./run_all.sh                     # full pipeline, about 60-90 minutes
.venv/bin/python -m pytest -q    # unit tests
.venv/bin/python scripts/predict.py clip.wav --transcript "Kids are talking by the door"
```

- The first run downloads RAVDESS from Zenodo, so it needs internet.
- `./run_all.sh` **overwrites** the trained v2 models and results in `runs/`. This also
  applies to the 2-epoch smoke test, `QUICK=1 ./run_all.sh`.
- `predict.py` uses the v2 model, not the final ensemble.

## Project structure

| Path | Content |
|---|---|
| `audioguard/` | library code |
| `scripts/` | data, training, evaluation and prediction scripts |
| `runs/`, `runs_v1/` | trained models and results (v2 + ensemble, v1) |
| `config.yaml` | all settings |

## Limitations

- The emotion–sentiment hypothesis could not be tested, because the sentences are neutral.
- Two test voices, Rocko (US) and Shelley (UK), have a regional twin in the training set,
  so results may be too optimistic for new voices.
- v2 was developed after seeing the v1 telephone test results.
- The baseline was trained on clean audio only, AudioGuard also on degraded audio.
- The telephone test uses G.711, which is unseen in training, and AAC, which was used in
  training at a higher bitrate.
- The fakes are macOS system voices, not modern voice cloning.

## Author

**Arjun Singh**, IU International University of Applied Sciences, December 2026.

RAVDESS (Livingstone & Russo, 2018) is used under CC BY-NC-SA 4.0 for non-commercial research.
