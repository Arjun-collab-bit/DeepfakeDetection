"""Semantic branch helpers: transcription (ASR) and lexical sentiment.

Default backends run fully offline:

* ASR: ``none`` -> the dataset transcript is used.
* Sentiment: ``vader`` -> VADER lexicon (Hutto & Gilbert, 2014).

Optional heavier backends (not installed by default, see README):

* ASR ``whisper``      -> ``pip install openai-whisper`` (needs ffmpeg)
* Sentiment ``roberta`` -> ``pip install transformers`` and the
  ``cardiffnlp/twitter-roberta-base-sentiment-latest`` checkpoint.

Every backend returns the same 4-dim vector ``[neg, neu, pos, compound]`` so
the downstream network does not change.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

TEXT_DIM = 4


@lru_cache(maxsize=1)
def _vader():
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

    return SentimentIntensityAnalyzer()


@lru_cache(maxsize=1)
def _roberta():
    from transformers import pipeline

    return pipeline("sentiment-analysis",
                    model="cardiffnlp/twitter-roberta-base-sentiment-latest", top_k=None)


def sentiment_vector(text: str, backend: str = "vader") -> np.ndarray:
    text = (text or "").strip()
    if not text:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    if backend == "vader":
        s = _vader().polarity_scores(text)
        return np.array([s["neg"], s["neu"], s["pos"], s["compound"]], dtype=np.float32)
    if backend == "roberta":
        scores = {d["label"].lower(): d["score"] for d in _roberta()(text)[0]}
        neg, neu, pos = scores.get("negative", 0), scores.get("neutral", 0), scores.get("positive", 0)
        return np.array([neg, neu, pos, pos - neg], dtype=np.float32)
    raise ValueError(f"unknown sentiment backend: {backend}")


@lru_cache(maxsize=1)
def _whisper(model_name: str = "base"):
    import whisper

    return whisper.load_model(model_name)


def transcribe(path, backend: str = "none", fallback: str = "") -> str:
    if backend == "none":
        return fallback
    if backend == "whisper":
        return _whisper().transcribe(str(path), language="en")["text"].strip()
    raise ValueError(f"unknown ASR backend: {backend}")
