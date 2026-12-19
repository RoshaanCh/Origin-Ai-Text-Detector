"""Shared model loading and inference for the Streamlit and HTTP interfaces."""
import os
import pickle
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from detector_utils import GPT2Scorer, prepare_text, stylometric_features

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
MAX_TEXT_CHARS = 20000


@lru_cache(maxsize=1)
def load_models():
    models = {}
    with open(os.path.join(MODEL_DIR, "ngram_lms.pkl"), "rb") as model_file:
        models["ngram"] = pickle.load(model_file)
    models["feature_lr"] = joblib.load(os.path.join(MODEL_DIR, "feature_lr.joblib"))
    models["tfidf_lr"] = joblib.load(os.path.join(MODEL_DIR, "tfidf_lr.joblib"))

    try:
        models["gpt2"] = GPT2Scorer("gpt2")
    except Exception as exc:
        models["gpt2"] = None
        models["gpt2_error"] = str(exc)

    bert_dir = os.path.join(MODEL_DIR, "distilbert")
    if os.path.isdir(bert_dir):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        models["bert_tok"] = AutoTokenizer.from_pretrained(bert_dir, local_files_only=True)
        models["bert"] = AutoModelForSequenceClassification.from_pretrained(
            bert_dir, local_files_only=True
        ).eval()
    return models


def validate_text(text):
    if not isinstance(text, str):
        raise TypeError("Text input must be a string.")

    text = text.strip()
    if not text:
        raise ValueError("Enter some text to analyze.")
    if len(text) > MAX_TEXT_CHARS:
        raise ValueError(f"Text must be {MAX_TEXT_CHARS:,} characters or fewer.")
    return text


def analyze(text, models):
    text = validate_text(text)
    text, was_truncated = prepare_text(text)
    if not text:
        raise ValueError("Text contains no analyzable content after cleaning.")

    features = stylometric_features(text)
    features["input_truncated"] = was_truncated
    ngram_models = models["ngram"]
    features["ngram_logppl_humanLM"] = float(
        np.log(ngram_models["human"].perplexity(text))
    )
    features["ngram_logppl_aiLM"] = float(
        np.log(ngram_models["ai"].perplexity(text))
    )
    features["ngram_log_ratio"] = (
        features["ngram_logppl_humanLM"] - features["ngram_logppl_aiLM"]
    )

    sentence_scores = []
    if models.get("gpt2") is not None:
        gpt2_features, sentence_scores = models["gpt2"].score(
            text, return_sentences=True
        )
        features.update(gpt2_features)

    feature_lr = models["feature_lr"]
    detector_scores = {
        "TF-IDF + Logistic Regression (Member C)": float(
            models["tfidf_lr"].predict_proba([text])[:, 1][0]
        ),
    }
    feature_row = pd.DataFrame(
        [{name: features.get(name, np.nan) for name in feature_lr["features"]}]
    )
    if np.isfinite(feature_row.to_numpy(dtype=float)).all():
        detector_scores["Style + perplexity (Member B)"] = float(
            feature_lr["model"].predict_proba(feature_row)[:, 1][0]
        )

    if "bert" in models:
        import torch

        encoded = models["bert_tok"](
            text, truncation=True, max_length=256, return_tensors="pt"
        )
        with torch.no_grad():
            logits = models["bert"](**encoded).logits
            detector_scores["DistilBERT (Member C)"] = float(
                torch.softmax(logits, dim=-1)[0, 1]
            )

    ensemble_score = float(np.mean(list(detector_scores.values())))
    return ensemble_score, detector_scores, features, sentence_scores
