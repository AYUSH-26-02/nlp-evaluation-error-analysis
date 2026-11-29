"""Basic inspection and conservative cleaning for the included review dataset."""
from pathlib import Path
import re
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "movie_reviews_demo.csv")
print("Shape:", df.shape)
print("Missing values:\n", df.isna().sum())
print("Label counts:\n", df["sentiment"].value_counts())
def clean_text(text):
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"\s+", " ", text).strip().lower()
    return text
df["clean_review"] = df["review"].apply(clean_text)
df["word_count"] = df["clean_review"].str.split().str.len()
df.to_csv(ROOT / "outputs" / "cleaned_reviews.csv", index=False)
print(df["word_count"].describe())
