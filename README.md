# Week 4 NLP — Evaluation, Reporting, and Error Analysis

**Student:** Ayush Verma  
**Task:** Week 4 final evaluation of the movie-review sentiment classifier.

## Project continuity
This project continues the Week 2 preprocessing/EDA workflow and Week 3 model-building task. It uses the same 40-review hand-authored demonstration dataset and the same two TF-IDF baselines: Logistic Regression and Multinomial Naive Bayes.

**Dataset limitation:** The 40 examples are a small teaching/demo corpus, not the official IMDb benchmark. Scores are only evidence of this fixed demonstration split and must not be generalized to real-world performance.

## Evaluation setup
- Stratified 75:25 train/test split
- `random_state=42`
- TF-IDF word unigrams and bigrams
- Accuracy, positive-class precision, recall, F1-score, and confusion matrix
- Misclassified test examples exported for qualitative review

## Run
```bash
pip install -r requirements.txt
python src/preprocess.py
python src/train_models.py
python src/evaluate_models.py
```

## Outputs
- `outputs/evaluation_metrics.json` — numerical evaluation metrics
- `outputs/misclassified_reviews.csv` — actual/predicted labels for error cases
- `outputs/evaluation_summary.txt` — readable summary
- Week 3 outputs and source scripts are retained for reproducibility.

## Key result
Both baseline models obtain 0.50 accuracy, 0.50 positive-class precision, 0.20 positive-class recall, and 0.286 positive-class F1 on the 10-example test set. Their predictions are identical on this split. The small test set makes these metrics unstable.

## Suggested next steps
Evaluate on a much larger labelled public dataset such as IMDb, use stratified cross-validation, tune model hyperparameters on training folds only, inspect errors, and compare a transformer model after establishing a reliable baseline.
