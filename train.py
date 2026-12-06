import joblib
import nltk
from nltk.corpus import movie_reviews
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

nltk.download("movie_reviews", quiet=True)
docs = [(movie_reviews.raw(fid), 1 if cat == "pos" else 0) for cat in movie_reviews.categories() for fid in movie_reviews.fileids(cat)]
texts, labels = zip(*docs)

X_train, X_test, y_train, y_test = train_test_split(texts, labels, test_size=0.2, stratify=labels, random_state=42)

pipe = Pipeline([
    ("tfidf", TfidfVectorizer(max_features=15000, ngram_range=(1, 2), stop_words="english")),
    ("clf", LogisticRegression(C=2.0, max_iter=1000)),
])
pipe.fit(X_train, y_train)

preds = pipe.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"Test Accuracy (400 unseen reviews): {acc*100:.2f}%")
print(classification_report(y_test, preds, target_names=["Negative", "Positive"]))

joblib.dump({"model": pipe, "accuracy": round(acc * 100, 2)}, "models/sentiment_model.joblib")
print("Saved models/sentiment_model.joblib!")
