"""Streamlit UI for NLP Movie Review Sentiment Analysis."""
from pathlib import Path
import joblib
import streamlit as st

st.set_page_config(page_title="Sentiment Analysis NLP", page_icon="💬", layout="wide")

st.markdown("""
<style>
.hero {
    background: linear-gradient(135deg, #0F172A 0%, #312E81 55%, #7C3AED 100%);
    padding: 1.5rem 2rem;
    border-radius: 16px;
    color: white;
    margin-bottom: 1.2rem;
}
.hero h1 { margin: 0; font-size: 1.9rem; }
.hero p { margin: 0.35rem 0 0 0; opacity: 0.9; }
</style>
<div class="hero">
  <h1>💬 Sentiment Analysis NLP — Real-Time Review Classifier</h1>
  <p>TF-IDF (1–2 N-Grams) + Logistic Regression · Trained on 2,000 Movie Reviews</p>
</div>
""", unsafe_allow_html=True)

bundle = joblib.load("models/sentiment_model.joblib")
model = bundle["model"]

samples = {
    "Custom Review": "",
    "Positive Example": "An absolute masterpiece! The cinematography, pacing, and emotional depth kept me hooked from start to finish.",
    "Negative Example": "Predictable plot, wooden acting, and way too long. I struggled to stay awake through the second half.",
    "Mixed / Nuanced Example": "The visual effects were stunning, though the storyline felt rushed and underdeveloped.",
}

choice = st.selectbox("Try a sample review or write your own:", list(samples.keys()))
text = st.text_area("Enter movie or product review:", value=samples[choice], height=130, placeholder="Type a review here...")

if st.button("🔍 Analyze Sentiment", type="primary") and text.strip():
    probs = model.predict_proba([text])[0]
    neg_p, pos_p = float(probs[0]), float(probs[1])
    is_pos = pos_p >= 0.5

    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted Sentiment", "😊 POSITIVE" if is_pos else "😞 NEGATIVE")
    c2.metric("Confidence", f"{max(pos_p, neg_p)*100:.1f}%")
    c3.metric("Test Benchmark Accuracy", f"{bundle['accuracy']}%")
    st.progress(pos_p, text=f"Positivity Score: {pos_p*100:.1f}%")

st.divider()
st.subheader("📊 Model Evaluation & Comparison Charts")
col1, col2 = st.columns(2)
if Path("models/confusion_matrix.png").exists():
    col1.image("models/confusion_matrix.png", caption="Confusion Matrix", use_container_width=True)
if Path("models/model_comparison.png").exists():
    col2.image("models/model_comparison.png", caption="Model Comparison Benchmark", use_container_width=True)
