"""Compare feature sets with the same models and the same repeated CV folds."""

from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_selector, make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
SEED = 42


def make_models() -> dict:
    def build(model):
        # Medians and scales are learned inside each training fold.
        preprocess = make_column_transformer(
            (
                make_pipeline(SimpleImputer(strategy="median"), StandardScaler()),
                make_column_selector(dtype_include="number"),
            ),
            (OneHotEncoder(handle_unknown="ignore"), make_column_selector(dtype_exclude="number")),
        )
        return make_pipeline(preprocess, model)

    return {
        "logistic regression": build(LogisticRegression(max_iter=3000)),
        "random forest": build(
            RandomForestClassifier(200, min_samples_leaf=5, random_state=SEED, n_jobs=4)
        ),
    }


def compare(feature_sets: dict[str, pd.DataFrame], y: pd.Series, repeats: int = 3) -> pd.DataFrame:
    """Mean ROC AUC per feature set, with the paired gain over the first set."""
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
    rows = []
    for model_name, model in make_models().items():
        baseline = None
        for set_name, X in feature_sets.items():
            scores = cross_val_score(model, X, y, cv=folds, scoring="roc_auc")
            baseline = scores if baseline is None else baseline
            gain = scores - baseline
            rows.append(
                {
                    "model": model_name,
                    "features": set_name,
                    "roc_auc": scores.mean(),
                    "gain": gain.mean(),
                    "folds_improved": (gain > 0).mean(),
                }
            )
    return pd.DataFrame(rows).set_index(["model", "features"])
