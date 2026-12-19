"""
Human or AI? - live demo
Run:  pip install -r requirements.txt
      streamlit run app.py
Uses the bundled 'models' folder and detector_utils.py next to this file.
"""
import html

import numpy as np
import pandas as pd
import streamlit as st

from detector_backend import MAX_TEXT_CHARS, analyze, load_models, validate_text


def highlight(sentences):
    """Colour each sentence: red = very predictable (AI-like), green = surprising (human-like)."""
    if not sentences:
        return ""
    logs = np.log([p for _, p in sentences])
    lo, hi = np.percentile(logs, 5), np.percentile(logs, 95)
    parts = []
    for (s, p), lp in zip(sentences, logs):
        t = 0.5 if hi == lo else float(np.clip((lp - lo) / (hi - lo), 0, 1))
        r, g = int(255 * (1 - t)), int(200 * t + 55)
        parts.append(f'<span title="perplexity {p:.1f}" style="background-color: rgba({r},{g},80,0.30);'
                     f'padding:2px 3px;border-radius:4px;">{html.escape(s)}</span>')
    return " ".join(parts)


# ----------------------------------------------------------------------------- UI
EXAMPLES = {
    "Human (Reddit style)": "Honestly it depends. My old laptop had the same issue and I just reinstalled windows, "
                            "took like an hour. If that doesn't work it's probably the SSD dying tbh. Back up your stuff first!",
    "AI (ChatGPT style)": "There are several possible reasons why your laptop may be running slowly. It is important to "
                          "check for malware, ensure that your operating system is up to date, and consider upgrading "
                          "your storage to an SSD. Additionally, closing unnecessary background applications can "
                          "significantly improve overall performance.",
}

def main():
    st.set_page_config(page_title="Human or AI?", page_icon="🔍", layout="wide")
    st.title("🔍 Human or AI? — AI-generated text detector")
    st.caption("NLP course project · statistical signals (perplexity, burstiness, style) + machine learning (TF-IDF, DistilBERT)")

    try:
        models = load_models()
    except FileNotFoundError as exc:
        st.error(f"A required model file is missing ({exc}). Restore the repository's models folder and restart the app.")
        st.stop()
    if models.get("gpt2_error"):
        st.warning(
            f"GPT-2 not available ({models['gpt2_error']}); detectors requiring GPT-2 features will be skipped."
        )

    col_in, col_ex = st.columns([3, 1])
    with col_ex:
        st.write("**Try an example**")
        for name, ex in EXAMPLES.items():
            if st.button(name, use_container_width=True):
                st.session_state["text"] = ex
    with col_in:
        text = st.text_area(
            "Paste a paragraph (best with 50+ words):",
            key="text",
            height=180,
            max_chars=MAX_TEXT_CHARS,
        )

    if st.button("Analyze", type="primary"):
        try:
            text = validate_text(text)
        except (TypeError, ValueError) as exc:
            st.warning(str(exc))
        else:
            final, probs, feats, sentences = analyze(text, models)
            verdict = "🤖 Likely AI-generated" if final >= 0.5 else "🧑 Likely human-written"
            st.subheader(f"{verdict}  —  AI likelihood score {final:.0%}")
            st.progress(final)
            if feats["n_words"] < 50:
                st.info("Short text: fewer clues, so the result is less reliable.")
            if feats.get("input_truncated"):
                st.info("For consistency with training, analysis used only the first 200 words.")
            if "Style + perplexity (Member B)" not in probs:
                st.info("The style/perplexity detector was skipped because one or more required features were unavailable.")

            c1, c2 = st.columns(2)
            with c1:
                st.write("**Detector AI scores**")
                st.bar_chart(pd.Series(probs, name="AI score"), horizontal=True)
            with c2:
                st.write("**Signals**")
                show = {
                    "GPT-2 perplexity (low = predictable = AI-like)": feats.get("gpt2_ppl"),
                    "Sentence burstiness (low = uniform = AI-like)": feats.get("gpt2_sent_burstiness"),
                    "N-gram log ratio (> 0 = closer to AI language model)": feats["ngram_log_ratio"],
                    "Sentence-length burstiness": feats["sent_len_burstiness"],
                    "Type-token ratio (vocabulary richness)": feats["type_token_ratio"],
                    "First-person words ratio": feats["first_person_ratio"],
                }
                values = {
                    key: round(value, 3) if value is not None and np.isfinite(value) else "n/a"
                    for key, value in show.items()
                }
                st.table(pd.DataFrame({"value": values}))

            if sentences:
                st.write("**Sentence view** (hover for perplexity): 🟥 predictable / AI-like → 🟩 surprising / human-like")
                st.markdown(highlight(sentences), unsafe_allow_html=True)

    st.divider()
    st.caption("⚠️ AI detection is probabilistic; these model scores are not calibrated probabilities and can produce false positives and false negatives. Use them as a hint, never as proof of authorship.")


if __name__ == "__main__":
    main()
