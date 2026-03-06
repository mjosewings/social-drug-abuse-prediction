"""Training pipeline: TF-IDF + optional sentiment features, then RF/SVM/NN."""
import sys
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

# Project root
ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.preprocessing.pipeline import TextPreprocessor, get_tfidf_features
from src.sentiment.vader_analysis import analyze_sentiment_batch

RANDOM_STATE = 42


def load_dataset_from_dataframe(
    df: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "label",
    include_sentiment: bool = True,
) -> tuple:
    """
    Prepare X (TF-IDF + optional sentiment) and y from DataFrame.
    label_column: 1 or 'at_risk' = at-risk, 0 or 'non_risk' = non-risk.
    """
    df = df.dropna(subset=[text_column, label_column]).copy()
    y = df[label_column].replace({"at_risk": 1, "non_risk": 0}).astype(int)

    preprocessor = TextPreprocessor()
    X_tfidf, vectorizer = get_tfidf_features(df[text_column], preprocessor=preprocessor)

    if include_sentiment:
        df = analyze_sentiment_batch(df, text_column=text_column)
        sent = df[["sentiment_compound", "sentiment_neg", "sentiment_pos", "sentiment_neu"]].values
        from scipy.sparse import hstack
        X = hstack([X_tfidf, sent]).tocsr()
    else:
        X = X_tfidf

    return X, y, vectorizer, preprocessor


def train_and_evaluate(
    df: pd.DataFrame,
    text_column: str = "text",
    label_column: str = "label",
    model_type: str = "random_forest",
    test_size: float = 0.2,
    save_dir: Optional[Path] = None,
    include_sentiment: bool = True,
):
    """
    Train a classifier and print metrics. Optionally save model and vectorizer.
    model_type: 'random_forest' | 'svm' | 'mlp'
    """
    X, y, vectorizer, preprocessor = load_dataset_from_dataframe(
        df, text_column=text_column, label_column=label_column, include_sentiment=include_sentiment
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )

    # Scale for SVM/MLP (dense); RF handles raw TF-IDF
    if model_type in ("svm", "mlp"):
        scaler = StandardScaler(with_mean=False)  # safe for sparse
        X_train = scaler.fit_transform(X_train)
        X_test = scaler.transform(X_test)
    else:
        scaler = None

    if model_type == "random_forest":
        clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
    elif model_type == "svm":
        clf = SVC(kernel="linear", random_state=RANDOM_STATE, probability=True)
    elif model_type == "mlp":
        clf = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("F1 (weighted):", f1_score(y_test, y_pred, average="weighted"))
    print("\nClassification report:\n", classification_report(y_test, y_pred, target_names=["non_risk", "at_risk"]))
    print("Confusion matrix:\n", confusion_matrix(y_test, y_pred))

    save_dir = save_dir or (ROOT / "models")
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(clf, save_dir / "classifier.joblib")
    joblib.dump(vectorizer, save_dir / "vectorizer.joblib")
    joblib.dump(preprocessor, save_dir / "preprocessor.joblib")
    if scaler is not None:
        joblib.dump(scaler, save_dir / "scaler.joblib")
    print(f"\nModel and artifacts saved to {save_dir}")

    return clf, vectorizer, preprocessor, scaler
