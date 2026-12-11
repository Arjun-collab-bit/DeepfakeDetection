# AudioGuard

**Deepfake speech detection using speech emotion and text sentiment analysis**

![Python](https://img.shields.io/badge/python-3.10--3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![Tests](https://img.shields.io/badge/tests-8%20passing-brightgreen)
![Runs on CPU](https://img.shields.io/badge/runs%20on-laptop%20CPU-lightgrey)

AudioGuard is a multimodal detector for synthetic (deepfake) speech. It is built on
the *affective dissonance* hypothesis: a text-to-speech (TTS) voice can copy the
timbre of a speaker but does not reproduce the natural link between **how**
something is said (vocal emotion, prosody) and **what** is said (the sentiment of
the words). AudioGuard models both and compares them explicitly.

The project was developed as Phase 3 (finalization) of the IU course
*CSEMCSPCSP01 – Project: Computer Science Project*. The whole pipeline, from data
generation to evaluation, runs offline on an 8 GB laptop CPU and can be
reproduced with one command.

---

## Contents

- [Key results](#key-results)
- [How it works](#how-it-works)
- [Dataset](#dataset)
- [Quick start](#quick-start)
- [Explainable prediction](#explainable-prediction)
- [Detailed results](#detailed-results)
- [Repository layout](#repository-layout)
- [Limitations](#limitations)
- [Optional heavier back-ends](#optional-heavier-back-ends)
- [References](#references)

---

## Key results

Held-out test set: **496 clips** (240 genuine, 256 fake) from **unseen actors and
unseen TTS voices**, evaluated on clean audio and on a **telephone channel that was
not used in training** (its G.711 codec is unseen; AAC was used in training only at
a higher bitrate).

| Model | Clean accuracy | Clean EER | Telephone accuracy | Telephone EER |
|---|---:|---:|---:|---:|
| LFCC-GMM (classical baseline) | 100.00 % | 0.00 % | 87.90 % | 10.29 % |
| AudioGuard v1 (fusion) | 98.79 % | 0.83 % | 83.06 % | 10.00 % |
| AudioGuard v2 (fusion, narrowband training) | 87.50 % | 1.21 % | 94.35 % | 1.82 % |
| **AudioGuard ensemble (v1 + v2), final model** | **98.99 %** | **0.21 %** | **92.94 %** | **1.63 %** |

![Accuracy and EER of all models](docs/figures/results_comparison.png)

**In short**

- The final ensemble reaches **98.99 % accuracy (EER 0.21 %)** on clean audio and
  **92.94 % (EER 1.63 %)** on the unseen telephone channel.
- On the telephone channel its EER is **about six times lower** than that of the
  classical LFCC-GMM baseline (1.63 % vs 10.29 %). The baseline was trained on clean
  audio only, so part of this gap comes from the training data.
- Precision is at least 99 % in every AudioGuard configuration, so genuine speakers
  are almost never flagged; nearly all remaining errors are missed fakes.
- **Honest finding:** the result is carried by the acoustic/prosodic branch. Because
  every clip uses one of two emotionally neutral sentences, the text-sentiment
  branch stays at chance level, so the emotion–sentiment hypothesis itself could
  not be tested on this corpus (see [Limitations](#limitations)).

---

## How it works

```mermaid
flowchart LR
    A[Audio clip<br/>16 kHz mono] --> P[Preprocessing<br/>spectral gating, trim,<br/>pre-emphasis, 3 s]
    P --> M[log-Mel 64x301<br/>residual CNN, BiLSTM,<br/>attention pooling]
    P --> R[12 prosody statistics<br/>F0, RMS, ZCR, pauses]
    T[Transcript<br/>dataset or Whisper] --> S[VADER sentiment<br/>MLP]
    M --> AEN[AEN embedding 128-d<br/>+ 8 emotion logits]
    R --> AEN
    S --> SSN[SSN embedding 128-d]
    AEN --> I[Affective inconsistency<br/>voice vs text valence]
    SSN --> I
    AEN --> F[Attention gate + MLP<br/>P fake]
    SSN --> F
    I --> F
```

| Component | What it does |
|---|---|
| **Acoustic Emotion Network (AEN)** | 3 residual CNN blocks (16/32/64 channels) on the log-Mel spectrogram → BiLSTM (64 units per direction) → attention pooling, plus a prosody MLP → 128-d embedding and an 8-class emotion head |
| **Semantic Sentiment Network (SSN)** | VADER vector `[neg, neu, pos, compound]` → MLP → 128-d embedding |
| **Affective inconsistency module** | Projects the predicted emotions onto Russell's valence–arousal plane and compares the voice's valence with the text's: `score = \|v_voice − v_text\| · (1 − entropy)` |
| **Fusion classifier** | Modality attention gate over both embeddings, concatenated with emotion probabilities and the 5 inconsistency features → MLP → P(fake). 428,429 parameters |

**Training**

- **Two stages:**
  1. Emotion pre-training of the AEN on genuine speech.
  2. Multimodal training, with the backbone frozen for 3 epochs and then fine-tuned at a lower learning rate.
- **Loss:** class-weighted focal loss, plus an auxiliary emotion loss and a contrastive alignment term between the acoustic and text embeddings.
- **Regularisation:** SpecAugment, mixup in pre-training, and degraded training copies.
- **Optimisation:** AdamW with a cosine schedule and warm-up. Early stopping on validation EER.
- **Decision threshold:** set at the EER point of the validation set, then applied unchanged to all test conditions. No threshold or checkpoint is chosen on the test set (but see [Limitations](#limitations) on how v2 came about).

---

## Dataset

| Class | Source | Clips |
|---|---|---:|
| Genuine | [RAVDESS](https://doi.org/10.5281/zenodo.1188976) speech: 24 actors, 8 emotions × 2 intensities (neutral: only 1) × 2 sentences × 2 repetitions | 1,440 |
| Deepfake | 26 macOS TTS voices reading the **same two sentences**, imitating the same 8 emotions via rate, pitch, pitch modulation and punctuation | 1,664 |

| Split | Genuine | Fake | Speakers / voices |
|---|---:|---:|---|
| Training | 960 | 1,152 | actors 1–16; 18 TTS voices |
| Validation | 240 | 256 | actors 17–20; Rishi, Grandpa (US), Flo (UK), Kathy |
| Test | 240 | 256 | actors 21–24; Moira, Tessa, Rocko (US), Shelley (UK) |

- **Speaker- and voice-disjoint splits:** no actor or voice appears in more than one split. The other regional versions of two test voices, Rocko (UK) and Shelley (US), are in the training set (see [Limitations](#limitations)).
- **Identical transcripts in both classes:** a model cannot separate the classes by reading the words.

**Channel conditions**

| Chain | Processing | Used for |
|---|---|---|
| Codec augmentation | AAC 48 kbit/s, random band limit, noise 25–35 dB SNR | training (v1, v2) |
| Narrowband augmentation | random phone-band band-pass, 8 kHz, IMA-ADPCM, noise 10–25 dB SNR | training (v2 only) |
| **Telephone test channel** | 300–3,400 Hz, 8 kHz, **G.711 µ-law**, **AAC 24 kbit/s**, noise 15 dB SNR | **testing only** |

The audio files are not stored in this repository. `run_all.sh` downloads RAVDESS
from Zenodo and generates the TTS clips locally. The manifest with all splits is
included in `data/manifest.csv`.

---

## Quick start

**Requirements**

- Python 3.10–3.12. Tested on macOS 14 with an Apple M2, 8 GB RAM, CPU training.
- TTS generation needs macOS (`say`).
- Codecs use `afconvert` on macOS or `ffmpeg` on other systems.

```bash
git clone https://github.com/Arjun-collab-bit/DeepfakeDetection.git
cd DeepfakeDetection
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

**Run the complete pipeline.** It downloads the data, generates the fakes, extracts features, trains, evaluates and builds the ensemble. This takes about 60–90 minutes on a laptop CPU.

```bash
./run_all.sh
```

**Run a 2-epoch smoke test** of the whole pipeline:

```bash
QUICK=1 ./run_all.sh
```

**Run the unit tests:**

```bash
.venv/bin/python -m pytest -q
```

<details>
<summary><b>Step-by-step commands</b></summary>

```bash
bash scripts/download_ravdess.sh                       # RAVDESS speech from Zenodo (~200 MB)
.venv/bin/python scripts/generate_tts_fakes.py         # 1,664 TTS deepfakes (macOS)
.venv/bin/python scripts/prepare_data.py               # manifest + degraded copies
.venv/bin/python scripts/extract_features.py           # cached features
.venv/bin/python scripts/train.py --variant fusion     # full model
.venv/bin/python scripts/train.py --variant acoustic   # ablation
.venv/bin/python scripts/train.py --variant semantic   # ablation
.venv/bin/python scripts/run_baselines.py              # LFCC-GMM baseline
.venv/bin/python scripts/evaluate.py                   # metrics, ROC, confusion matrices
.venv/bin/python scripts/ensemble.py                   # final model: v1 + v2 ensemble
.venv/bin/python scripts/summarize.py                  # runs/results.md and results.csv
.venv/bin/python scripts/report_figures.py --out docs/figures   # figures in this README
```

</details>

The trained checkpoints are included in the repository, so you can run evaluation and
prediction on new audio without retraining. All settings are in `config.yaml`.

---

## Explainable prediction

`scripts/predict.py` classifies a single recording and explains the decision.

**A genuine RAVDESS test actor speaking angrily:**

```text
$ .venv/bin/python scripts/predict.py data/raw/ravdess/Actor_21/03-01-05-02-01-01-21.wav \
      --transcript "Kids are talking by the door"

Verdict     : GENUINE  (P(fake)=0.014, threshold=0.664)
Transcript  : 'Kids are talking by the door'
Text        : sentiment compound=+0.000 (neg=0.00, neu=1.00, pos=0.00)
Voice       : angry 0.93, happy 0.05, disgust 0.02
Affect      : acoustic valence=-0.53 arousal=+0.77 | text valence=+0.00
Mismatch    : valence gap=0.53, emotion entropy=0.16, inconsistency score=0.445
Attention   : acoustic=1.00 semantic=0.00
```

**An unseen TTS voice (Shelley, UK) told to sound angry:**

```text
Verdict     : DEEPFAKE  (P(fake)=0.926, threshold=0.664)
Voice       : fearful 0.38, neutral 0.33, surprised 0.15
Affect      : acoustic valence=-0.22 arousal=+0.34 | text valence=+0.00
Mismatch    : valence gap=0.22, emotion entropy=0.70, inconsistency score=0.065
Attention   : acoustic=0.99 semantic=0.01
```

The genuine actor's emotion is recognised clearly (angry 0.93). The TTS voice was
asked to sound angry, but the model hears no dominant emotion (high entropy). In this
corpus, TTS clips generally get lower inconsistency scores than genuine actors, as
shown under [Detailed results](#emotion-recognition-and-the-inconsistency-score).

---

## Detailed results

### v1 vs v2 vs ensemble

Two training configurations were run, and both are kept in the repository.

- **v1** (`runs_v1/`):
  - Codec augmentation only (AAC 48 kbit/s).
  - 8 epochs of emotion pre-training.
  - Threshold set on clean validation clips.
- **v2** (`runs/`, the current `config.yaml`):
  - Adds narrowband augmentation.
  - 30 epochs of emotion pre-training with mixup.
  - Threshold set on clean and narrowband validation clips together.
- **Ensemble** (`runs/ensemble/`): the average of the v1 and v2 fusion probabilities, with the threshold set on the pooled validation set.

| Model | Condition | Accuracy | Precision | Recall | F1 | ROC-AUC | EER |
|---|---|---:|---:|---:|---:|---:|---:|
| LFCC-GMM baseline | clean | 100.00 % | 100.00 % | 100.00 % | 1.000 | 1.0000 | 0.00 % |
| | telephone | 87.90 % | 97.12 % | 78.91 % | 0.871 | 0.9710 | 10.29 % |
| AudioGuard v1 fusion | clean | 98.79 % | 99.21 % | 98.44 % | 0.988 | 0.9998 | 0.83 % |
| | telephone | 83.06 % | 100.00 % | 67.19 % | 0.804 | 0.9769 | 10.00 % |
| AudioGuard v2 fusion | clean | 87.50 % | 100.00 % | 75.78 % | 0.862 | 0.9992 | 1.21 % |
| | telephone | 94.35 % | 99.14 % | 89.84 % | 0.943 | 0.9971 | 1.82 % |
| **AudioGuard ensemble** | clean | **98.99 %** | 100.00 % | 98.05 % | 0.990 | 1.0000 | **0.21 %** |
| | telephone | **92.94 %** | 99.55 % | 86.72 % | 0.927 | 0.9980 | **1.63 %** |

v1 and v2 represent a real **clean-vs-telephone trade-off**:

- v2's narrowband training cut the telephone EER from 10.00 % to 1.82 %.
- At the same time, v2 lost clean accuracy on two unseen voices.

The ensemble keeps the strengths of both models.

### Ablation: what does each branch contribute?

| Variant | Clean acc. | Clean EER | Tel. acc. | Tel. EER |
|---|---:|---:|---:|---:|
| v1 acoustic-only | 98.59 % | 0.83 % | 78.83 % | 10.00 % |
| v1 semantic-only | 48.39 % | 50.00 % | 48.39 % | 50.00 % |
| v1 fusion | 98.79 % | 0.83 % | 83.06 % | 10.00 % |
| v2 acoustic-only | 87.70 % | 1.56 % | 94.56 % | 2.02 % |
| v2 semantic-only | 48.39 % | 50.00 % | 48.39 % | 50.00 % |
| v2 fusion | 87.50 % | 1.21 % | 94.35 % | 1.82 % |

- The semantic-only model labels every clip as genuine, because both transcripts are neutral and identical across classes.
- The learned gate gives the acoustic branch about 99 % of the weight.

### Per-speaker accuracy (%)

| Speaker / voice | v1 clean | v2 clean | Ensemble clean | v1 tel. | v2 tel. | Ensemble tel. |
|---|---:|---:|---:|---:|---:|---:|
| Moira (TTS, Irish English) | 93.8 | 67.2 | 92.2 | 45.3 | 76.6 | 71.9 |
| Tessa (TTS, South-African English) | 100.0 | 35.9 | 100.0 | 23.4 | 82.8 | 75.0 |
| Rocko (TTS, US English) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Shelley (TTS, UK English) | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |
| Actors 21–24 (genuine) | 96.7–100 | 100.0 | 100.0 | 100.0 | 98.3–100 | 98.3–100 |

Almost all errors come from two unseen voices, Moira and Tessa. They are also the only
test voices without a regional twin in the training set.

### Emotion recognition and the inconsistency score

| Emotion confusion (v2, genuine test speech) | Inconsistency score, genuine vs fake |
|---|---|
| ![Emotion confusion matrix](docs/figures/emotion_confusion.png) | ![Inconsistency score](docs/figures/inconsistency_scores.png) |

**Emotion recognition**

- Accuracy on genuine test speech is 47.9 % (v1) and 49.6 % (v2) across 8 classes. Chance is 12.5 %.
- Surprised, angry and calm are recognised well. Sad, fearful and neutral are often confused with calm or happy.

**Inconsistency score**

- The score is *higher for genuine speech* than for fakes (v2 clean: 0.159 vs 0.072), which is the opposite of the original hypothesis.
- The reason is the data: RAVDESS actors speak neutral sentences with strong emotions, while the TTS voices stay close to neutral.

### Output files

| File | Content |
|---|---|
| `runs/results.md`, `runs/results.csv` | All v2 models × {clean, telephone}: accuracy, precision, recall, F1, ROC-AUC, EER, confusion counts, emotion accuracy |
| `runs_v1/results.md`, `runs_v1/results.csv` | The same for v1 |
| `runs/<variant>/metrics.json` | Full metrics incl. per-speaker accuracy, mean inconsistency score, modality weights, validation threshold |
| `runs/<variant>/model.pt` | Trained checkpoint |
| `runs/<variant>/training_curves.png`, `roc.png`, `confusion_*.png` | Training curves, ROC curves, confusion matrices |
| `runs/<variant>/train_log.txt`, `runs/full_run.log` | Training and pipeline logs |
| `docs/figures/` | Figures used in this README and the report |

---

## Repository layout

```text
audioguard/            library code
  audio.py             loading, spectral gating, trimming, pre-emphasis
  degrade.py           codec, narrowband and telephone degradation chains
  features.py          log-Mel, MFCC + Δ + ΔΔ, LFCC, prosody
  text.py              ASR and sentiment back-ends (VADER; optional Whisper, RoBERTa)
  models.py            AEN, SSN, affective inconsistency module, fusion model
  losses.py            focal loss, contrastive alignment
  engine.py            two-stage training and inference loops
  metrics.py           accuracy, precision, recall, F1, ROC-AUC, EER
scripts/               pipeline entry points (see "Quick start")
tests/test_core.py     unit tests
config.yaml            all hyper-parameters and paths
data/manifest.csv      clip list with labels, speakers and splits
runs/                  v2 results, ablations, LFCC-GMM baseline and ensemble
runs_v1/               v1 results (kept for comparison)
docs/figures/          README / report figures
run_all.sh             complete pipeline in one command
```

---

## Limitations

- **The emotion–sentiment hypothesis is not tested yet.** RAVDESS uses two
  emotionally neutral sentences, so the text sentiment is the same for every clip.
  Testing the full hypothesis needs genuine speech with emotional *content*, for
  example IEMOCAP, MELD or new recordings.
- **Generator realism.** The fakes come from macOS system TTS voices, which are
  older than current zero-shot voice cloning. The perfect clean score of the LFCC-GMM
  baseline shows that these voices are easy to detect from spectral traces.
- **Related voices across splits.** Rocko (US) and Shelley (UK) are test voices, while
  Rocko (UK) and Shelley (US) are in the training set. The results are therefore probably
  too optimistic for completely new voices.
- **Influence of the test channel.** v2, and hence the ensemble, was developed after the
  v1 results on the telephone test channel were known. The telephone results should be
  confirmed on a new channel.
- **Baseline training.** The LFCC-GMM was trained on clean clips only, whereas AudioGuard
  was also trained on degraded copies.
- **Acted speech.** RAVDESS contains acted emotions from 24 North-American actors.
- **Simulated channel.** The telephone chain is a software simulation. It shares the
  phone bandwidth with the v2 augmentation but uses the G.711 codec, which never occurs
  in training, and AAC at a lower bitrate than in training.
- **Threshold transfer.** A low EER with lower accuracy (v2 on clean audio) shows that
  a fixed threshold may not transfer to new voices. Calibration on the target channel
  would be needed in deployment.

---

## Optional heavier back-ends

The default setup is fully offline and lightweight. To get closer to the original
design, switch these on in `config.yaml`:

| Setting | Install | Effect |
|---|---|---|
| `text.asr: whisper` | `pip install openai-whisper` (needs `ffmpeg`) | transcribe the audio instead of using the dataset transcript |
| `text.backend: roberta` | `pip install transformers` | RoBERTa sentiment (`cardiffnlp/twitter-roberta-base-sentiment-latest`) |

These code paths exist in `audioguard/text.py` but were **not used for the reported results**.

---

## References

- Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLOS ONE, 13*(5), e0196391.
- Wang, X., et al. (2020). ASVspoof 2019: A large-scale public database of synthesized, converted and replayed speech. *Computer Speech & Language, 64*, 101114.
- Conti, E., et al. (2022). Deepfake speech detection through emotion recognition: A semantic approach. *ICASSP 2022*, 8962–8966.
- Hutto, C. J., & Gilbert, E. (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *ICWSM, 8*(1), 216–225.
- Lin, T.-Y., et al. (2020). Focal loss for dense object detection. *IEEE TPAMI, 42*(2), 318–327.
- Park, D. S., et al. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. *Interspeech 2019*, 2613–2617.
- Zhang, H., et al. (2018). mixup: Beyond empirical risk minimization. *ICLR 2018*.

---

## Author

**Arjun Singh** – IU International University of Applied Sciences,
*CSEMCSPCSP01 Project: Computer Science Project*, Phase 3 (Finalization), December 2026.

RAVDESS is used under its CC BY-NC-SA 4.0 licence for non-commercial research.
