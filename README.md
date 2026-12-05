# AudioGuard: deepfake speech detection using speech emotion and text sentiment

Phase 3 implementation for **CSEMCSPCSP01 – Project: Computer Science Project** (IU).

AudioGuard tests the *affective dissonance* hypothesis: synthetic speech copies a
voice's timbre but does not reproduce the natural link between **how** something
is said (acoustic emotion / prosody) and **what** is said (text sentiment). The
system has two branches that meet in an attention-based fusion layer:

```
            ┌── preprocessing: 16 kHz mono · spectral gating · VAD trim · pre-emphasis
 audio ─────┤
            ├── Acoustic Emotion Network (AEN)
            │     log-Mel (64×301) → residual CNN → BiLSTM → attention pool
            │     + prosody stats (F0/YIN, RMS, ZCR, onset rate, pauses)
            │     → 128-d embedding + 8-class emotion head (RAVDESS emotions)
            │
            ├── Semantic Sentiment Network (SSN)
            │     transcript (dataset or Whisper) → VADER / RoBERTa → [neg, neu, pos, compound]
            │     → 128-d embedding
            │
            └── Fusion
                  modality attention gate (acoustic vs semantic weight)
                  + emotion probabilities
                  + affective-inconsistency features (valence/arousal of voice vs text valence)
                  → MLP → P(fake)
```

Training uses **focal loss** (class imbalance), an auxiliary **emotion loss**, a
**contrastive alignment** term between the acoustic and semantic embeddings,
**SpecAugment**, **codec augmentation** (AAC + band-limiting + noise), AdamW with
cosine warm-up, and **early stopping on validation EER**. Training has two stages:
(1) emotion pre-training of the AEN on genuine speech, then (2) multimodal training
with the backbone frozen for 3 epochs and then fine-tuned at a lower learning rate.

## Dataset

| Class | Source | Clips |
|---|---|---|
| Genuine | [RAVDESS](https://doi.org/10.5281/zenodo.1188976) speech, 24 actors, 8 emotions × 2 intensities × 2 sentences × 2 repetitions | 1,440 |
| Deepfake | 26 macOS TTS voices reading the **same two sentences**, imitating the same 8 emotions via rate / pitch / pitch-modulation / punctuation | 1,664 |

Splits are **speaker- and generator-independent**: test actors 21–24 and test
voices *Moira, Tessa, Rocko (US), Shelley (UK)* never appear in training. The
transcripts are identical across classes, so the model cannot separate the
classes by reading the words.

Robustness is tested on a **telephone channel** that the model never saw in
training: 300–3400 Hz band-pass → 8 kHz → G.711 µ-law → AAC 24 kbit/s → noise at 15 dB SNR.

## Installation

Python 3.10–3.12. Tested on macOS 14 (Apple M2, 8 GB RAM, CPU training).

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

The TTS generation step needs macOS (`say`) and the codec step uses
`afconvert` (macOS) or `ffmpeg` (other systems).

## Running

Everything in one go (≈ 60–90 min on an 8 GB M2 laptop CPU with the v2 config; v1 took ≈ 35 min):

```bash
./run_all.sh
```

Fast 2-epoch smoke test of the whole pipeline:

```bash
QUICK=1 ./run_all.sh
```

Or step by step:

```bash
bash scripts/download_ravdess.sh                 # ~200 MB from Zenodo
.venv/bin/python scripts/generate_tts_fakes.py   # 1,664 TTS deepfakes (~3 min)
.venv/bin/python scripts/prepare_data.py         # manifest + degraded copies
.venv/bin/python scripts/extract_features.py     # cached features
.venv/bin/python scripts/train.py --variant fusion      # full model
.venv/bin/python scripts/train.py --variant acoustic    # ablation
.venv/bin/python scripts/train.py --variant semantic    # ablation
.venv/bin/python scripts/run_baselines.py        # LFCC-GMM baseline
.venv/bin/python scripts/evaluate.py             # metrics, ROC, confusion matrices
.venv/bin/python scripts/ensemble.py             # final model: v1 + v2 fusion ensemble
.venv/bin/python scripts/summarize.py            # runs/results.md
```

Explainable prediction for a single file:

```bash
.venv/bin/python scripts/predict.py some_clip.wav --transcript "Kids are talking by the door"
```

Unit tests:

```bash
.venv/bin/python -m pytest -q
```

## Outputs

| File | Content |
|---|---|
| `runs/results.md`, `runs/results.csv` (v2), `runs_v1/…` (v1) | All models × {clean, telephone}: accuracy, precision, recall, F1, ROC-AUC, EER, confusion counts, emotion accuracy |
| `runs/<variant>/metrics.json` | Full metrics incl. per-speaker accuracy, mean inconsistency score, modality weights |
| `runs/<variant>/training_curves.png` | Loss and validation EER per epoch |
| `runs/<variant>/roc.png`, `confusion_*.png` | ROC curves and confusion matrices |
| `runs/<variant>/train_log.txt` | Training log |
| `runs/full_run.log` | Log of the complete run |

The decision threshold is chosen on the validation set (its EER point) and then
applied unchanged to the test conditions.

## Results (held-out test set: 240 genuine, 256 fake; unseen actors and unseen TTS voices)

Two training configurations were run. Both are kept in the repository:

* **v1** (`runs_v1/`): codec augmentation = AAC 48 kbit/s only; 8 epochs of emotion
  pre-training; threshold set on clean validation clips.
* **v2** (`runs/`, the current `config.yaml`): adds a narrowband augmentation copy
  (phone-line bandwidth, 8 kHz, IMA-ADPCM, 10–25 dB noise); 30 epochs of emotion
  pre-training with mixup; threshold set on clean + narrowband validation clips.
  The test telephone chain (G.711 µ-law + AAC 24 kbit/s) is still unseen in training.

### Accuracy / EER, v1 vs v2

| Model | Condition | v1 accuracy | v2 accuracy | v1 EER | v2 EER |
|---|---|---|---|---|---|
| LFCC-GMM (baseline) | clean | 94.56% | 100.00% | 0.00% | 0.00% |
| LFCC-GMM (baseline) | telephone | 48.39% | 87.90% | 10.29% | 10.29% |
| AudioGuard acoustic-only | clean | 98.59% | 87.70% | 0.83% | 1.56% |
| AudioGuard acoustic-only | telephone | 78.83% | 94.56% | 10.00% | 2.02% |
| AudioGuard semantic-only | clean | 48.39% | 48.39% | 50.00% | 50.00% |
| AudioGuard semantic-only | telephone | 48.39% | 48.39% | 50.00% | 50.00% |
| AudioGuard fusion | clean | 98.79% | 87.50% | 0.83% | 1.21% |
| AudioGuard fusion | telephone | 83.06% | 94.35% | 10.00% | 1.82% |

### Final model: ensemble of v1 + v2 fusion (`scripts/ensemble.py`, `runs/ensemble/`)

Average of the two fusion models' P(fake); threshold = EER point on the pooled
validation set (clean + narrowband), exactly as for the single models.

| Condition | Accuracy | Precision | Recall | F1 | ROC-AUC | EER | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|
| clean | **98.99%** | 100.00% | 98.05% | 0.990 | 1.000 | **0.21%** | 240 / 0 / 5 / 251 |
| telephone | **92.94%** | 99.55% | 86.72% | 0.927 | 0.998 | **1.63%** | 239 / 1 / 34 / 222 |

The ensemble keeps v1's clean-audio accuracy (98.99% vs 98.79%) and most of v2's
telephone gain (92.94% vs v1's 83.06%). It has the lowest EER of all models in both
conditions. The remaining telephone misses are almost all from two voices
(*Moira* 72%, *Tessa* 75% correct).

Emotion recognition (8 classes, genuine test speech, fusion model): 47.9% (v1) → 49.6% (v2); chance is 12.5%.

Full tables with precision, recall, F1, ROC-AUC and confusion counts: `runs_v1/results.md` and `runs/results.md`.

Observations (v1 vs v2):
* **Telephone robustness improved strongly in v2:** fusion EER fell from 10.00% to 1.82%
  and accuracy rose from 83.06% to 94.35%, on a channel whose codecs were never seen in training.
* **Clean accuracy dropped in v2 (98.79% → 87.50%).** Clean EER stays low (1.21%),
  so the model still ranks clips well, but the validation threshold does not transfer to
  two unseen test voices on clean audio: v2 catches only 36% of *Tessa* and 67% of *Moira*
  clips (v1: 100% and 94%). Training on narrowband audio made the model lean on
  channel cues. With v1's clean-only threshold rule, v2 still reaches only 90.9% on clean.
  v1 and v2 therefore represent a real clean-vs-telephone trade-off.
* The classical **LFCC-GMM** baseline is very strong on clean audio (100%). It benefits from
  the pooled threshold too (telephone 48% → 88%), but its telephone EER stays at 10.29%,
  against 1.82% for AudioGuard v2.
* Longer emotion pre-training with mixup gave only a small gain (+1.7 points); the
  limit is the amount of labelled genuine speech (960 training clips).
* The semantic branch alone is at chance, because every clip has the same
  neutral transcript (see Limitations). The fusion gate gives the acoustic branch
  almost all of the weight, and fusion and acoustic-only perform about the same.

## Optional heavier backends

The default setup is fully offline and lightweight. To match the original design
more closely you can switch on, in `config.yaml`:

* `text.asr: whisper` → `pip install openai-whisper` (needs `ffmpeg`)
* `text.backend: roberta` → `pip install transformers` (downloads
  `cardiffnlp/twitter-roberta-base-sentiment-latest`)

These code paths exist in `audioguard/text.py` but were **not used for the reported results**.

## Repository layout

```
audioguard/       library code
  audio.py        loading, spectral gating, trimming, pre-emphasis
  degrade.py      codec / telephone degradation chains
  features.py     log-Mel, MFCC+Δ+ΔΔ, LFCC, prosody
  text.py         ASR + sentiment backends
  models.py       AEN, SSN, affective inconsistency, fusion model
  losses.py       focal loss, contrastive alignment
  engine.py       training / inference loops
  metrics.py      accuracy, precision, recall, F1, ROC-AUC, EER
scripts/          pipeline entry points (see "Running")
tests/            unit tests
config.yaml       all hyper-parameters and paths
```

## Limitations (honest notes for the report)

* RAVDESS actors read two emotionally *neutral* sentences, so the text sentiment is
  the same for every clip. On this dataset the semantic branch cannot add
  information, and nearly all of the discrimination comes from the acoustic and
  prosodic branch. Testing the full emotion-vs-sentiment hypothesis needs genuine
  speech with emotional content (e.g. IEMOCAP or MELD, which need a licence or a
  large download).
* The deepfakes come from macOS system TTS voices, which are older than
  state-of-the-art neural voice cloning. Results on ElevenLabs/VALL-E-style audio
  will differ.
* RAVDESS is acted speech by 24 North-American actors.

## References

* Livingstone & Russo (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). *PLoS ONE* 13(5).
* Hutto & Gilbert (2014). VADER: A parsimonious rule-based model for sentiment analysis of social media text. *ICWSM*.
* Lin et al. (2017). Focal loss for dense object detection. *ICCV*.
* Park et al. (2019). SpecAugment. *Interspeech*.
* Todisco et al. (2019). ASVspoof 2019 (LFCC-GMM baseline).
* Conti et al. (2022). Deepfake speech detection through emotion recognition: a semantic approach. *ICASSP*.
