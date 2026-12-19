"""
detector_utils.py  -  shared helper code (owned by Member B)
Used by notebook 02 (training) and app.py (demo).

Contains:
  1. Regex tokenizer + sentence splitter         (Week 3: tokenization, regex)
  2. NGramLM: trigram LM with interpolation       (Week 7: n-grams, smoothing, perplexity)
  3. Stylometric features (burstiness, TTR, ...)  (Week 3/5: tokens, vocabulary)
  4. GPT2Scorer: perplexity from a neural LM      (Week 13/14: GPT, language models)
"""
import re
import math
from bisect import bisect_right
from collections import Counter

import numpy as np

# ---------------------------------------------------------------------------
# 1. Tokenization
# ---------------------------------------------------------------------------
# words (with apostrophes like don't), numbers, and the punctuation we care about
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|\d+(?:\.\d+)?|[.,!?;:]")
# a sentence ends at . ! ? followed by whitespace and a capital letter / digit / quote
SENT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")

# Standard English stop words (same idea as NLTK's list)
STOPWORDS = set("""
a about above after again against all am an and any are as at be because been before being below
between both but by can could did do does doing down during each few for from further had has have
having he her here hers herself him himself his how i if in into is it its itself just me more most
my myself no nor not now of off on once only or other our ours ourselves out over own same she should
so some such than that the their theirs them themselves then there these they this those through to
too under until up very was we were what when where which while who whom why will with would you your
yours yourself yourselves
""".split())


def tokenize(text, lower=True):
    """Split text into word / number / punctuation tokens."""
    toks = WORD_RE.findall(str(text))
    return [t.lower() for t in toks] if lower else toks


def words_only(tokens):
    """Drop punctuation tokens, keep real words/numbers."""
    return [t for t in tokens if t[0].isalnum()]


def sentence_spans(text):
    """Return (start, end) character positions of each sentence."""
    spans, start = [], 0
    for m in SENT_BOUNDARY_RE.finditer(text):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(text)))
    return [(a, b) for a, b in spans if text[a:b].strip()]


def split_sentences(text):
    text = str(text).strip()
    return [text[a:b].strip() for a, b in sentence_spans(text)]


def clean_text(text):
    text = str(text)
    text = re.sub(r"_URL_\d+_", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("``", '"').replace("''", '"')
    text = re.sub(r"\s+([.,!?;:%)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    text = re.sub(r"\s+(n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def truncate_words(text, max_words=200):
    words = text.split()
    if len(words) <= max_words:
        return text

    cut = " ".join(words[:max_words])
    last_sentence_end = max(cut.rfind("."), cut.rfind("!"), cut.rfind("?"))
    return cut[:last_sentence_end + 1] if last_sentence_end > len(cut) * 0.5 else cut


def prepare_text(text, max_words=200):
    cleaned = clean_text(text)
    was_truncated = len(cleaned.split()) > max_words
    return truncate_words(cleaned, max_words), was_truncated


# ---------------------------------------------------------------------------
# 2. N-gram language model (written from scratch)
# ---------------------------------------------------------------------------
class NGramLM:
    """
    Trigram language model with LINEAR INTERPOLATION smoothing:

        P(w | u, v) = l3 * P_ML(w | u, v) + l2 * P_ML(w | v) + l1 * P_addk(w)

    - P_ML   = maximum-likelihood estimate  (count ratio)
    - P_addk = add-k (Laplace when k = 1) smoothed unigram, never zero
    - If a context (u, v) or (v) was never seen, its lambda is dropped and the
      remaining lambdas are re-normalised, so probabilities still sum to 1.
    - Rare words (count < min_count) are replaced by <UNK>.

    Perplexity = exp( - (1/N) * sum log P(w_i | w_{i-2}, w_{i-1}) )
    """

    def __init__(self, lambdas=(0.6, 0.3, 0.1), k=1.0, min_count=2):
        self.lambdas = lambdas
        self.k = k
        self.min_count = min_count

    def _map(self, toks):
        return [t if t in self.vocab else "<UNK>" for t in toks]

    def _padded(self, text):
        return ["<s>", "<s>"] + self._map(tokenize(text)) + ["</s>"]

    def fit(self, texts):
        word_counts = Counter(t for text in texts for t in tokenize(text))
        self.vocab = {w for w, c in word_counts.items() if c >= self.min_count}
        self.vocab |= {"<UNK>", "</s>"}

        self.uni, self.bi, self.tri = Counter(), Counter(), Counter()
        self.bi_ctx, self.tri_ctx = Counter(), Counter()
        for text in texts:
            toks = self._padded(text)
            for i in range(2, len(toks)):
                u, v, w = toks[i - 2], toks[i - 1], toks[i]
                self.uni[w] += 1
                self.bi[(v, w)] += 1
                self.tri[(u, v, w)] += 1
                self.bi_ctx[v] += 1
                self.tri_ctx[(u, v)] += 1
        self.N = sum(self.uni.values())
        self.V = len(self.vocab)
        return self

    def prob(self, u, v, w):
        l3, l2, l1 = self.lambdas
        parts, weights = [], []
        if self.tri_ctx[(u, v)]:
            parts.append(self.tri[(u, v, w)] / self.tri_ctx[(u, v)]); weights.append(l3)
        if self.bi_ctx[v]:
            parts.append(self.bi[(v, w)] / self.bi_ctx[v]); weights.append(l2)
        if l1 > 0:
            parts.append((self.uni[w] + self.k) / (self.N + self.k * self.V)); weights.append(l1)
        total = sum(weights)
        if total == 0:
            return 0.0
        return sum(wt * p for wt, p in zip(weights, parts)) / total

    def perplexity(self, text):
        toks = self._padded(text)
        log_sum, n = 0.0, 0
        for i in range(2, len(toks)):
            p = self.prob(toks[i - 2], toks[i - 1], toks[i])
            if p <= 0:
                return float("inf")          # unsmoothed model -> zero probability
            log_sum += math.log(p)
            n += 1
        return math.exp(-log_sum / max(n, 1))


# ---------------------------------------------------------------------------
# 3. Stylometric (writing-style) features
# ---------------------------------------------------------------------------
FIRST_PERSON = {"i", "me", "my", "mine", "myself"}


def stylometric_features(text):
    text = str(text)
    toks = tokenize(text)
    words = words_only(toks)
    sents = split_sentences(text)
    sent_lens = [len(words_only(tokenize(s))) for s in sents] or [len(words)]
    n = max(len(words), 1)
    first100 = words[:100]                       # TTR depends on length -> use a fixed window
    return {
        "n_words": len(words),
        "avg_sent_len": float(np.mean(sent_lens)),
        # burstiness of sentence length: humans mix short and long sentences
        "sent_len_burstiness": float(np.std(sent_lens) / (np.mean(sent_lens) + 1e-9)),
        "type_token_ratio": len(set(first100)) / max(len(first100), 1),
        "avg_word_len": float(np.mean([len(w) for w in words])) if words else 0.0,
        "stopword_ratio": sum(w in STOPWORDS for w in words) / n,
        "punct_ratio": (len(toks) - len(words)) / n,
        "comma_per_sent": text.count(",") / max(len(sents), 1),
        "first_person_ratio": sum(w in FIRST_PERSON for w in words) / n,
    }


# ---------------------------------------------------------------------------
# 4. GPT-2 perplexity + burstiness  (needs torch + transformers)
# ---------------------------------------------------------------------------
class GPT2Scorer:
    """
    Scores a text with GPT-2 in ONE forward pass:
      - gpt2_ppl            : perplexity of the whole text (low = predictable = AI-like)
      - gpt2_sent_burstiness: std of per-sentence log-perplexity
                              (humans: some surprising sentences, AI: uniformly smooth)
    Per-sentence values come from the same pass by mapping tokens to sentences
    with character offsets, so we do not run the model once per sentence.
    """

    def __init__(self, model_name="gpt2", device=None, max_length=256):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name).to(self.device).eval()
        self.max_length = max_length

    def score(self, text, return_sentences=False):
        torch = self.torch
        text = str(text)
        enc = self.tok(text, return_tensors="pt", truncation=True,
                       max_length=self.max_length, return_offsets_mapping=True)
        offsets = enc.pop("offset_mapping")[0].tolist()
        ids = enc["input_ids"].to(self.device)
        empty = {"gpt2_ppl": np.nan, "gpt2_sent_burstiness": np.nan}
        if ids.shape[1] < 3:
            return (empty, []) if return_sentences else empty

        with torch.no_grad():
            logits = self.model(ids).logits[0, :-1].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        # negative log-likelihood of every token (token 0 has no left context)
        nll = -log_probs.gather(1, ids[0, 1:].unsqueeze(1)).squeeze(1).cpu().numpy()

        spans = sentence_spans(text)
        starts = [a for a, _ in spans]
        per_sent = [[] for _ in spans]
        for j, value in enumerate(nll, start=1):
            idx = bisect_right(starts, offsets[j][0]) - 1
            if idx >= 0:
                per_sent[idx].append(value)

        sent_scores = [(text[a:b].strip(), float(np.exp(np.mean(v))))
                       for (a, b), v in zip(spans, per_sent) if len(v) >= 3]
        sent_log_ppl = [math.log(p) for _, p in sent_scores]
        result = {
            "gpt2_ppl": float(np.exp(nll.mean())),
            "gpt2_sent_burstiness": float(np.std(sent_log_ppl)) if len(sent_log_ppl) > 1 else 0.0,
        }
        return (result, sent_scores) if return_sentences else result
