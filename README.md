# Human or AI? — Detecting AI-Generated Text
**NLP Course Project · 3 members**

**Research question:** Can we tell whether a text was written by a human or by ChatGPT, and which signals give it away?

**Main idea:** LLMs choose high-probability words, so their text is **predictable (low perplexity)** and **uniform (low burstiness)**. We test this with statistical signals and compare against machine-learning classifiers.

| Member | Notebook | Part |
|---|---|---|
| A | `01_MemberA_Dataset.ipynb` | Dataset: HC3 corpus, regex cleaning, removing shortcuts, balanced split by question, EDA, optional Gemini test set |
| B | `02_MemberB_Statistical_Detector.ipynb` + `detector_utils.py` | Trigram LM from scratch + smoothing, perplexity, GPT-2 perplexity & burstiness, style features, Logistic Regression |
| C | `03_MemberC_ML_and_BERT.ipynb` | BoW / TF-IDF, Naive Bayes / LR / SVM, metrics, top AI words, fine-tuned DistilBERT |
| All | `04_Final_Results.ipynb`, `api.py`, `frontend/index.html` | Comparison table, ensemble, analysis API, responsive browser demo |

## How to run (Google Colab)
1. In Google Drive create the folder **`MyDrive/NLP_AI_Detector`**. All notebooks read and write there, so all 3 members can share it (share the folder with each other).
2. Open each notebook in Colab (File → Upload notebook). Set **Runtime → Change runtime type → T4 GPU** for notebooks 02 and 03.
3. Run them **in order**: 01 → 02 → 03 → 04. Approximate times on a T4: 01 ≈ 2 min, 02 ≈ 10 min (GPT-2), 03 ≈ 12 min (BERT), 04 < 1 min.
4. *(Optional)* For the Gemini generalization test in notebook 01: get a free API key at aistudio.google.com and add it in Colab's 🔑 Secrets as `GEMINI_API_KEY`. Without a key that step is skipped and everything else still works.

## How to run the browser app (your laptop)
The repository includes the trained `models` folder. Install dependencies and start the API server from the project directory:
```
python -m pip install -r requirements.txt
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```
Open **http://127.0.0.1:8000** in a browser. The frontend calls the same-origin `POST /api/analyze` endpoint (JSON request: `{"text":"..."}`); `GET /api/health` reports server status. The API returns an AI-likelihood score, per-model detector scores, writing signals, sentence-level perplexity scores when available, and warnings. The local API URL is derived from the browser's origin, so no separate frontend configuration or CORS setup is needed.

GPT-2 downloads automatically the first time (~500 MB), so the first launch needs internet access unless it is already cached. If GPT-2 is unavailable, the app continues with the other detectors and skips the style/perplexity model when its required features are missing. The app works on CPU; DistilBERT inference may be slower without a GPU. Inputs are limited to 20,000 characters and are cleaned/truncated to the training pipeline's 200-word limit before analysis; the UI indicates when truncation occurs. `scikit-learn` is pinned to 1.6.1 to match the version used to serialize the included classifiers.

The original Streamlit interface is also available with `python -m streamlit run app.py`.

## Tests
Run the included unit tests with Python's standard library:
```
python -m unittest discover -s tests -v
```

## Dataset
**HC3 — Human ChatGPT Comparison Corpus** (Guo et al., 2023, *How Close is ChatGPT to Human Experts?*, arXiv:2301.07597). 5 domains: reddit_eli5, finance, medicine, open_qa, wiki_csai. Licence CC-BY-SA-4.0.
We use ≤600 questions per domain, one human + one ChatGPT answer each → about 6,000 texts.

## Files produced in Drive
`train.csv`, `test.csv`, `fresh_test.csv` (optional), `gpt2_cache.csv`, `preds_B*.csv`, `preds_C*.csv`, `models/` (`ngram_lms.pkl`, `feature_lr.joblib`, `tfidf_lr.joblib`, `best_classical.joblib`, `distilbert/`).

Detector scores are probabilistic, are not calibrated probabilities, and may be wrong. The reported test-set results reflect this project's HC3-based evaluation and should not be treated as proof of authorship or assumed to generalize to other models, domains, or edited text.
