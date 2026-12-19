"""HTTP API and static frontend for the AI-text detector."""
import math
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from detector_backend import (
    MAX_TEXT_CHARS,
    analyze,
    load_models,
    validate_text,
)

FRONTEND_FILE = Path(__file__).parent / "frontend" / "index.html"

app = FastAPI(title="Human or AI Text Detector")


class AnalysisRequest(BaseModel):
    text: str = Field(max_length=MAX_TEXT_CHARS)


class SentenceScore(BaseModel):
    text: str
    perplexity: float


class AnalysisResponse(BaseModel):
    verdict: str
    ai_score: float
    detectors: Dict[str, float]
    signals: Dict[str, Optional[float]]
    short_text: bool
    warnings: List[str]
    sentence_scores: List[SentenceScore]


def _finite_or_none(value):
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(FRONTEND_FILE, media_type="text/html")


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.post("/api/analyze", response_model=AnalysisResponse)
def analyze_text(request: AnalysisRequest):
    try:
        text = validate_text(request.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    try:
        models = load_models()
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"A required model file is missing: {exc}. Restore the models folder.",
        ) from exc

    ai_score, detector_scores, features, sentences = analyze(text, models)
    if not math.isfinite(ai_score):
        raise HTTPException(status_code=500, detail="The detector returned an invalid score.")

    signal_names = {
        "GPT-2 perplexity": "gpt2_ppl",
        "Sentence burstiness": "gpt2_sent_burstiness",
        "N-gram log ratio": "ngram_log_ratio",
        "Sentence-length burstiness": "sent_len_burstiness",
        "Vocabulary richness (TTR)": "type_token_ratio",
        "First-person word ratio": "first_person_ratio",
    }
    signals = {
        label: _finite_or_none(features.get(key))
        for label, key in signal_names.items()
    }
    warnings = []
    if features["n_words"] < 50:
        warnings.append("Short text has fewer clues, so this result is less reliable.")
    if features.get("input_truncated"):
        warnings.append("For consistency with training, analysis used only the first 200 words.")
    if "Style + perplexity (Member B)" not in detector_scores:
        warnings.append(
            "The style/perplexity detector was skipped because a required feature was unavailable."
        )
    if models.get("gpt2_error"):
        warnings.append("GPT-2 is unavailable; GPT-2-based signals were not used.")

    sentence_scores = [
        {"text": sentence, "perplexity": float(perplexity)}
        for sentence, perplexity in sentences
        if math.isfinite(float(perplexity))
    ]
    return AnalysisResponse(
        verdict="Likely AI-generated" if ai_score >= 0.5 else "Likely human-written",
        ai_score=ai_score,
        detectors={
            name: value
            for name, score in detector_scores.items()
            if (value := _finite_or_none(score)) is not None
        },
        signals=signals,
        short_text=features["n_words"] < 50,
        warnings=warnings,
        sentence_scores=sentence_scores,
    )
