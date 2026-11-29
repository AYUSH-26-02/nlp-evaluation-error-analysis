"""Train and compare two baseline sentiment classifiers."""
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "movie_reviews_demo.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

def main():
    df = pd.read_csv(DATA).dropna(subset=["review", "sentiment"]).copy()
    df["review"] = df["review"].astype(str).str.strip()
    df = df[df["review"] != ""].drop_duplicates(subset=["review", "sentiment"])
    X_train, X_test, y_train, y_test = train_test_split(
        df["review"], df["sentiment"], test_size=0.25,
        random_state=42, stratify=df["sentiment"]
    )
    experiments = {
        "Logistic Regression": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
            ("model", LogisticRegression(max_iter=1000, random_state=42))
        ]),
        "Multinomial Naive Bayes": Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("model", MultinomialNB(alpha=1.0))
        ])
    }
    results = {}
    for name, pipeline in experiments.items():
        pipeline.fit(X_train, y_train)
        pred = pipeline.predict(X_test)
        results[name] = {
            "accuracy": accuracy_score(y_test, pred),
            "precision_positive": precision_score(y_test, pred, pos_label="positive", zero_division=0),
            "recall_positive": recall_score(y_test, pred, pos_label="positive", zero_division=0),
            "f1_positive": f1_score(y_test, pred, pos_label="positive", zero_division=0),
            "confusion_matrix_negative_positive": confusion_matrix(
                y_test, pred, labels=["negative", "positive"]
            ).tolist(),
            "classification_report": classification_report(y_test, pred, zero_division=0)
        }
    with open(OUT / "experiment_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))

if __name__ == "__main__":
    main()
