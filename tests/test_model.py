import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelBinarizer, OneHotEncoder

from starter.config import CAT_FEATURES, LABEL, MODEL_DIR
from starter.ml.data import process_data
from starter.ml.model import (
    compute_model_metrics,
    inference,
    load_artifacts,
    performance_on_slices,
    save_artifacts,
    train_model,
)


def test_process_data_shapes_and_types(small_data):
    X, y, encoder, lb = process_data(
        small_data, categorical_features=CAT_FEATURES, label=LABEL,
        training=True,
    )
    assert isinstance(X, np.ndarray)
    assert isinstance(encoder, OneHotEncoder)
    assert isinstance(lb, LabelBinarizer)
    assert X.shape[0] == len(small_data) == y.shape[0]
    assert set(np.unique(y)) == {0, 1}


def test_train_model_returns_fitted_random_forest(small_data):
    X, y, _, _ = process_data(
        small_data, categorical_features=CAT_FEATURES, label=LABEL,
        training=True,
    )
    model = train_model(X, y)
    assert isinstance(model, RandomForestClassifier)
    assert hasattr(model, "estimators_")


def test_inference_returns_binary_array(small_data):
    X, y, _, _ = process_data(
        small_data, categorical_features=CAT_FEATURES, label=LABEL,
        training=True,
    )
    model = train_model(X, y)
    preds = inference(model, X)
    assert isinstance(preds, np.ndarray)
    assert preds.shape == y.shape
    assert set(np.unique(preds)).issubset({0, 1})


def test_compute_model_metrics_known_values():
    y = np.array([1, 1, 0, 0])
    preds = np.array([1, 0, 0, 1])
    precision, recall, fbeta = compute_model_metrics(y, preds)
    assert precision == 0.5
    assert recall == 0.5
    assert fbeta == 0.5


def test_save_and_load_artifacts_roundtrip(small_data, tmp_path):
    X, y, encoder, lb = process_data(
        small_data, categorical_features=CAT_FEATURES, label=LABEL,
        training=True,
    )
    model = train_model(X, y)
    save_artifacts(model, encoder, lb, tmp_path)
    model2, encoder2, lb2 = load_artifacts(tmp_path)
    np.testing.assert_array_equal(inference(model, X), inference(model2, X))
    assert list(lb2.classes_) == list(lb.classes_)


def test_committed_artifacts_load_and_slices(small_data):
    model, encoder, lb = load_artifacts(MODEL_DIR)
    slices = performance_on_slices(
        model, small_data, "sex", CAT_FEATURES, encoder, lb, label=LABEL
    )
    assert isinstance(slices, pd.DataFrame)
    assert set(slices["value"]) == set(small_data["sex"].unique())
    assert slices[["precision", "recall", "fbeta"]].apply(
        lambda c: c.between(0, 1).all()
    ).all()
