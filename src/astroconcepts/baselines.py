"""Stable, serializable TF-IDF baseline construction helpers."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer


def canonicalize_sparse(matrix):
    matrix.sum_duplicates()
    matrix.sort_indices()
    return matrix


def make_pipeline(model_name, *, max_features=50000, alpha=0.01, jobs=1):
    if model_name == "naive_bayes":
        classifier = MultinomialNB(alpha=alpha)
    elif model_name == "logistic_regression":
        classifier = LogisticRegression(solver="liblinear", dual=True, C=1.0,
                                        class_weight="balanced", max_iter=1000,
                                        random_state=42)
    else:
        raise ValueError(f"Unknown baseline: {model_name}")
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=max_features,
                                  stop_words="english")),
        ("canonicalize", FunctionTransformer(canonicalize_sparse)),
        ("clf", OneVsRestClassifier(classifier, n_jobs=jobs)),
    ])
