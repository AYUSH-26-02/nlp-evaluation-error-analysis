"""Evaluate Week 3 baseline models and export metrics and error cases."""
from pathlib import Path
import json
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "movie_reviews_demo.csv")
df = df.dropna(subset=["review", "sentiment"]).copy()
df["review"] = df["review"].astype(str).str.strip()
df = df[df["review"] != ""].drop_duplicates(subset=["review", "sentiment"])

X_train, X_test, y_train, y_test = train_test_split(
    df["review"], df["sentiment"], test_size=0.25,
    random_state=42, stratify=df["sentiment"]
)
models = {
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("model", LogisticRegression(max_iter=1000, random_state=42))
    ]),
    "Multinomial Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
        ("model", MultinomialNB(alpha=1.0))
    ])
}
metrics, errors = {}, []
for name, model in models.items():
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    metrics[name] = {
        "accuracy": accuracy_score(y_test, predictions),
        "precision_positive": precision_score(y_test, predictions, pos_label="positive", zero_division=0),
        "recall_positive": recall_score(y_test, predictions, pos_label="positive", zero_division=0),
        "f1_positive": f1_score(y_test, predictions, pos_label="positive", zero_division=0),
        "confusion_matrix_labels_negative_positive": confusion_matrix(
            y_test, predictions, labels=["negative", "positive"]
        ).tolist(),
        "classification_report": classification_report(y_test, predictions, zero_division=0, output_dict=True)
    }
    for row_id, review, actual, predicted in zip(X_test.index, X_test, y_test, predictions):
        if actual != predicted:
            errors.append({
                "model": name, "row_id": int(row_id), "review": review,
                "actual_label": actual, "predicted_label": predicted,
                "error_type": f"{actual} classified as {predicted}"
            })

out = ROOT / "outputs"
out.mkdir(exist_ok=True)
(out / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
pd.DataFrame(errors).to_csv(out / "misclassified_reviews.csv", index=False)
print(json.dumps(metrics, indent=2))
print(f"Saved {len(errors)} model-error records to outputs/misclassified_reviews.csv")
