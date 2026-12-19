from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


def load_artifacts(artifact_dir="artifacts"):
    """Return the preprocessor, binary model, multiclass model, label map, and F0 feature list."""
    directory = Path(artifact_dir)
    preprocessor = joblib.load(directory / "preprocessor.joblib")
    binary_model = joblib.load(directory / "binary_hgb_model.joblib")
    multiclass_model = joblib.load(directory / "multiclass_rf_model.joblib")
    label_map = joblib.load(directory / "label_map.joblib")
    f0_metadata = joblib.load(directory / "f0_features.joblib")
    f0_features = f0_metadata["raw_f0_cols"] if isinstance(f0_metadata, dict) else list(f0_metadata)
    return preprocessor, binary_model, multiclass_model, label_map, f0_features


@lru_cache(maxsize=2)
def _cached_artifacts(artifact_dir="artifacts"):
    return load_artifacts(str(Path(artifact_dir).resolve()))


def _transform_features(df, preprocessor, f0_features):
    missing = [col for col in f0_features if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required F0 columns: {missing}")
    return preprocessor.transform(df[f0_features]).astype(np.float32, copy=False)


def predict_binary(
    df,
    *,
    artifact_dir="artifacts",
    artifacts=None,
    threshold=0.5,
):
    """Return a DataFrame with binary Attack/Normal labels and attack probabilities."""
    preprocessor, binary_model, _, label_map, f0_features = (
        artifacts if artifacts is not None else _cached_artifacts(artifact_dir)
    )
    features = _transform_features(df, preprocessor, f0_features)
    probabilities = binary_model.predict_proba(features)[:, 1]
    binary_names = label_map.get("binary", {0: "Normal", 1: "Attack"})
    pred_ids = (probabilities >= threshold).astype(int)
    labels = [binary_names[i] for i in pred_ids.tolist()]
    return pd.DataFrame(
        {"label": labels, "probability": probabilities},
        index=df.index,
    )


def predict_attack_cat(
    df,
    *,
    artifact_dir="artifacts",
    artifacts=None,
):
    """Return a Series with one of the 10 UNSW-NB15 attack_cat labels per row."""
    preprocessor, _, multiclass_model, label_map, f0_features = (
        artifacts if artifacts is not None else _cached_artifacts(artifact_dir)
    )
    features = _transform_features(df, preprocessor, f0_features)
    predictions = multiclass_model.predict(features)
    id_to_label = label_map.get("id_to_label")
    if id_to_label and np.issubdtype(np.asarray(predictions).dtype, np.integer):
        labels = [id_to_label[int(i)] for i in predictions]
    else:
        labels = [str(label) for label in predictions]
    return pd.Series(labels, index=df.index, name="attack_cat")
