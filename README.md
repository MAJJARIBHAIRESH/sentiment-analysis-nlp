# 💬 Sentiment Analysis NLP — Real-Time Review Classifier

![Python](https://shields.io)
![Scikit-Learn](https://shields.io)
![Test Accuracy](https://shields.io)
![Streamlit](https://shields.io)

## 📌 Overview
**Sentiment Analysis NLP** is an end-to-end natural language processing pipeline trained on the **NLTK Movie Reviews Corpus** (`2,000` labeled reviews) using **TF-IDF vectorization** (`1–2` n-grams, `15,000` features) and **L2-regularized Logistic Regression**, served through an interactive **Streamlit** web interface.

## 📊 Quantitative Evaluation (`80/20` Stratified Holdout)

| Metric | Score | Details |
| :--- | :---: | :--- |
| 🎯 **Test Accuracy** | **82.75%** | Evaluated on **400** unseen test reviews (`200` Pos / `200` Neg) |
| ⚖️ **Macro F1-Score** | **0.83** | Balanced precision (`0.85` Neg / `0.81` Pos) and recall (`0.80` Neg / `0.86` Pos) |
| ⚡ **Inference Latency** | **< 5 ms** | Lightweight serialized `scikit-learn` pipeline (`models/sentiment_model.joblib`) |

## 🖼️ Confusion Matrix & Model Comparison

![Confusion Matrix](models/confusion_matrix.png)
![Model Comparison](models/model_comparison.png)

## 🚀 Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train & serialize sentiment model
python train.py

# 3. Launch interactive Streamlit UI
streamlit run app.py
```
