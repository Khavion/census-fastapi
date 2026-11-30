"""Model training, persistence, inference and evaluation helpers."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import fbeta_score, precision_score, recall_score

from starter.ml.data import process_data


def train_model(X_train, y_train):
    """
    Trains a machine learning model and returns it.

    Inputs
    ------
    X_train : np.ndarray
        Training data.
    y_train : np.ndarray
        Labels.
    Returns
    -------
    model : RandomForestClassifier
        Trained machine learning model.
    """
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=16,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    model.fit(X_train, y_train)
    return model


def compute_model_metrics(y, preds):
    """
    Validates the trained machine learning model using precision, recall, and
    F1.

    Inputs
    ------
    y : np.ndarray
        Known labels, binarized.
    preds : np.ndarray
        Predicted labels, binarized.
    Returns
    -------
    precision : float
    recall : float
    fbeta : float
    """
    fbeta = fbeta_score(y, preds, beta=1, zero_division=1)
    precision = precision_score(y, preds, zero_division=1)
    recall = recall_score(y, preds, zero_division=1)
    return precision, recall, fbeta


def inference(model, X):
    """ Run model inferences and return the predictions.

    Inputs
    ------
    model : RandomForestClassifier
        Trained machine learning model.
    X : np.ndarray
        Data used for prediction.
    Returns
    -------
    preds : np.ndarray
        Predictions from the model.
    """
    return model.predict(X)


def save_artifacts(model, encoder, lb, model_dir):
    """Save the model, the fitted OneHotEncoder and the LabelBinarizer."""
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / "model.joblib", compress=3)
    joblib.dump(encoder, model_dir / "encoder.joblib")
    joblib.dump(lb, model_dir / "lb.joblib")


def load_artifacts(model_dir):
    """Load the model, encoder and label binarizer saved by save_artifacts."""
    model_dir = Path(model_dir)
    model = joblib.load(model_dir / "model.joblib")
    encoder = joblib.load(model_dir / "encoder.joblib")
    lb = joblib.load(model_dir / "lb.joblib")
    return model, encoder, lb


def performance_on_slices(
    model, data, feature, categorical_features, encoder, lb, label="salary"
):
    """Compute precision, recall and F1 for every value of one feature.

    The value of `feature` is held fixed for each slice, and the model is
    scored on the rows that share that value.

    Returns
    -------
    pd.DataFrame
        One row per unique value with columns feature, value, n,
        precision, recall and fbeta.
    """
    rows = []
    for value in sorted(data[feature].unique()):
        subset = data[data[feature] == value]
        X, y, _, _ = process_data(
            subset,
            categorical_features=categorical_features,
            label=label,
            training=False,
            encoder=encoder,
            lb=lb,
        )
        preds = inference(model, X)
        precision, recall, fbeta = compute_model_metrics(y, preds)
        rows.append(
            {
                "feature": feature,
                "value": value,
                "n": int(len(subset)),
                "precision": float(precision),
                "recall": float(recall),
                "fbeta": float(fbeta),
            }
        )
    return pd.DataFrame(rows)


def decode_predictions(lb, preds):
    """Turn binarized predictions back into the original salary labels."""
    return lb.inverse_transform(np.asarray(preds)).tolist()
