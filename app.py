from flask import Flask, request, jsonify
import joblib
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

app = Flask(__name__)

model = joblib.load('models/sentiment_model.pkl')
tfidf = joblib.load('models/tfidf_vectorizer.pkl')

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = str(text).lower()
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t.isalpha()]
    tokens = [t for t in tokens if t not in stop_words]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return ' '.join(tokens)

@app.route('/', methods=['GET'])
def home():
    return jsonify({"message": "Sentiment Analysis API is running!"})

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()
    if not data or 'text' not in data:
        return jsonify({"error": "Provide JSON with 'text' key"}), 400
    text    = data['text']
    cleaned = preprocess(text)
    vec     = tfidf.transform([cleaned])
    pred    = model.predict(vec)[0]
    proba   = model.predict_proba(vec)[0]
    conf    = dict(zip(model.classes_, proba.round(3).tolist()))
    return jsonify({"text": text, "sentiment": pred, "confidence": conf})

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    data = request.get_json()
    if not data or 'texts' not in data:
        return jsonify({"error": "Provide JSON with 'texts' key"}), 400
    results = []
    for text in data['texts']:
        cleaned = preprocess(text)
        vec     = tfidf.transform([cleaned])
        pred    = model.predict(vec)[0]
        proba   = model.predict_proba(vec)[0]
        conf    = dict(zip(model.classes_, proba.round(3).tolist()))
        results.append({"text": text, "sentiment": pred, "confidence": conf})
    return jsonify({"results": results, "count": len(results)})

if __name__ == '__main__':
    app.run(debug=True, port=5000)