import argparse
import os
from collections import Counter

import joblib
import numpy as np

from features.extraction import (
    FAST_FEATURE_ORDER,
    FEATURE_ORDER,
    build_fast_feature_vector,
    extract_fast_features,
    extract_features,
)
from preprocessing.edf_loader import load_edf
from preprocessing.pipeline import normalize_window, preprocess_raw
from utils.segmentation import create_labeled_segments
from utils.windowing import window_data

DEAP_FAST_MODEL_PATH = os.path.join("models", "deap_fast_svm.pkl")
PRIMARY_MODEL_PATH = os.path.join("models", "model.pkl")
LEGACY_MODEL_PATH = os.path.join("models", "svm_model.pkl")
LABEL_MAP = {0: "Relax", 1: "Stress"}


def resolve_model_path(model_path=None):
    if model_path:
        return model_path
    if os.path.exists(DEAP_FAST_MODEL_PATH):
        return DEAP_FAST_MODEL_PATH
    return PRIMARY_MODEL_PATH if os.path.exists(PRIMARY_MODEL_PATH) else LEGACY_MODEL_PATH


def normalize_channel_name(name):
    return "".join(ch for ch in str(name).lower().replace("eeg", "") if ch.isalnum())


def pick_model_channels(raw, model_channel_names):
    if not model_channel_names:
        return raw

    normalized_lookup = {
        normalize_channel_name(channel): channel
        for channel in raw.ch_names
    }
    selected = []
    for channel in model_channel_names:
        match = normalized_lookup.get(normalize_channel_name(channel))
        if match and match not in selected:
            selected.append(match)

    if not selected:
        return raw

    picked = raw.copy()
    picked.pick_channels(selected)
    return picked


def is_deap_fast_model(model_data):
    return str(model_data.get("model_version", "")).startswith("deap_fast")


def label_name_for_value(value, label_names):
    if isinstance(value, (int, np.integer)):
        index = int(value)
        if 0 <= index < len(label_names):
            return label_names[index]

    text = str(value)
    if text.isdigit():
        index = int(text)
        if 0 <= index < len(label_names):
            return label_names[index]
    return text


def model_class_names(model, label_names):
    classes = list(getattr(model, "classes_", range(len(label_names))))
    return [label_name_for_value(value, label_names) for value in classes]


def build_model_feature_vector(window, sfreq, feature_order, model_data):
    if is_deap_fast_model(model_data):
        normalized = normalize_window(window)
        if feature_order == FAST_FEATURE_ORDER:
            return build_fast_feature_vector(normalized, sfreq)
        features = extract_fast_features(normalized, sfreq)
        return [features[name] for name in feature_order]

    features = extract_features(window, sfreq)
    return [features[name] for name in feature_order]


def predict_file(file_path, model_path=None):
    """Load an EDF file and return a label prediction and confidence."""
    model_path = resolve_model_path(model_path)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at '{model_path}'. Run train.py first.")

    model_data = joblib.load(model_path)
    if not isinstance(model_data, dict):
        model_data = {"model": model_data}
    model = model_data["model"]
    expected_features = model_data.get("feature_count", None)
    feature_order = model_data.get("features", FEATURE_ORDER)
    label_names = model_data.get("labels", [LABEL_MAP[index] for index in sorted(LABEL_MAP)])

    raw = load_edf(file_path)
    raw = preprocess_raw(raw)
    raw = pick_model_channels(raw, model_data.get("channel_names"))
    segments, labels, sfreq = create_labeled_segments(raw)
    window_seconds = float(model_data.get("window_seconds") or 4.0)
    overlap = float(model_data.get("overlap") or 0.5)

    feature_vectors = []
    for segment in segments:
        windows = window_data(segment, sfreq, window_sec=window_seconds, overlap=overlap)
        for window in windows:
            feature_vectors.append(build_model_feature_vector(window, sfreq, feature_order, model_data))

    if len(feature_vectors) == 0:
        raise ValueError("No valid windows were generated for this recording.")

    X = np.array(feature_vectors)
    if expected_features is not None and X.shape[1] != expected_features:
        raise ValueError(
            f"Extracted {X.shape[1]} features, but the loaded model expects {expected_features}. "
            "Retrain the model using the current feature extraction pipeline."
        )
    probabilities = model.predict_proba(X)
    predictions = model.predict(X)

    class_names = model_class_names(model, label_names)
    prediction_names = [label_name_for_value(prediction, label_names) for prediction in predictions]
    final_name, _count = Counter(prediction_names).most_common(1)[0]
    final_label = label_names.index(final_name) if final_name in label_names else -1
    class_index = class_names.index(final_name) if final_name in class_names else 0
    confidence = float(np.mean(probabilities[:, class_index]))

    return final_label, confidence, final_name


def main():
    parser = argparse.ArgumentParser(description="Offline EEG stress prediction")
    parser.add_argument("file", help="Path to the EDF file to classify")
    parser.add_argument("--model", default=None, help="Path to the trained model file")
    args = parser.parse_args()

    label, confidence, label_name = predict_file(args.file, args.model)
    print(f"Prediction: {label_name} ({label})")
    print(f"Confidence: {confidence:.3f}")


if __name__ == "__main__":
    main()
