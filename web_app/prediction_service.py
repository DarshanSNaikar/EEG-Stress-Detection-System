import os
import uuid
from collections import Counter

import joblib
import matplotlib.pyplot as plt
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

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DEAP_FAST_MODEL_PATH = os.path.join(ROOT_DIR, "models", "deap_fast_svm.pkl")
PRIMARY_MODEL_PATH = os.path.join(ROOT_DIR, "models", "model.pkl")
LEGACY_MODEL_PATH = os.path.join(ROOT_DIR, "models", "svm_model.pkl")
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
PLOT_FOLDER = os.path.join(os.path.dirname(__file__), "static", "plots")
ALLOWED_EXTENSIONS = {"edf"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PLOT_FOLDER, exist_ok=True)


def allowed_file(filename):
    """Check whether the uploaded file has an allowed EDF extension."""
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def save_upload_file(upload_file):
    """Save the uploaded EDF file into the uploads directory."""
    filename = os.path.basename(upload_file.filename)
    safe_name = f"{uuid.uuid4().hex}_{filename}"
    destination = os.path.join(UPLOAD_FOLDER, safe_name)
    upload_file.save(destination)
    return destination


def load_model():
    """Load the trained SVM model pipeline from disk."""
    if os.path.exists(DEAP_FAST_MODEL_PATH):
        model_path = DEAP_FAST_MODEL_PATH
    elif os.path.exists(PRIMARY_MODEL_PATH):
        model_path = PRIMARY_MODEL_PATH
    else:
        model_path = LEGACY_MODEL_PATH
    if not os.path.exists(model_path):
        raise FileNotFoundError("Trained model not found. Run training first.")
    model_data = joblib.load(model_path)
    if not isinstance(model_data, dict):
        model_data = {"model": model_data}
    if "feature_count" not in model_data:
        raise ValueError(
            "Loaded model does not contain feature metadata. Retrain using the current pipeline."
        )
    return model_data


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
    expected_count = model_data.get("feature_count", len(FEATURE_ORDER))
    
    # Use fast features only if the model actually expects the fast feature count
    if expected_count == len(FAST_FEATURE_ORDER):
        normalized = normalize_window(window)
        return build_fast_feature_vector(normalized, sfreq)
    
    # Otherwise extract full features
    features = extract_features(window, sfreq)
    return [features[name] for name in feature_order]


def generate_waveform_plot(raw, plot_name):
    """Generate a simple EEG waveform plot from the first available EEG channel."""
    try:
        eeg_data = raw.get_data(picks="eeg")
        if eeg_data.size == 0:
            raise ValueError("No EEG channel data found.")

        channel_data = eeg_data[0]
        sfreq = raw.info["sfreq"]
        time = np.arange(channel_data.shape[0]) / sfreq
        max_samples = min(len(time), int(sfreq * 10))

        plt.figure(figsize=(8, 3))
        plt.plot(time[:max_samples], channel_data[:max_samples], color="#1f77b4")
        plt.title("EEG Waveform (First EEG Channel)")
        plt.xlabel("Time (s)")
        plt.ylabel("Amplitude")
        plt.tight_layout()
        plot_path = os.path.join(PLOT_FOLDER, plot_name)
        plt.savefig(plot_path)
        plt.close()
        return plot_name
    except Exception:
        return None


def generate_power_plot(feature_vectors, feature_order, plot_name):
    """Generate a bar plot of average alpha and beta power across all windows."""
    if feature_vectors.size == 0:
        return None

    alpha_index = feature_order.index("alpha_power")
    beta_index = feature_order.index("beta_power")
    alpha_values = feature_vectors[:, alpha_index]
    beta_values = feature_vectors[:, beta_index]

    plt.figure(figsize=(6, 4))
    plt.bar(["Alpha", "Beta"], [np.mean(alpha_values), np.mean(beta_values)], color=["#2ca02c", "#d62728"])
    plt.title("Average Alpha and Beta Power")
    plt.ylabel("Power")
    plt.tight_layout()
    plot_path = os.path.join(PLOT_FOLDER, plot_name)
    plt.savefig(plot_path)
    plt.close()
    return plot_name


def process_uploaded_file(filepath):
    """Process an uploaded EDF file and return prediction results and visualization info."""
    model_data = load_model()
    model = model_data["model"]
    expected_features = model_data.get("feature_count", None)
    feature_order = model_data.get("features", FEATURE_ORDER)
    label_names = model_data.get("labels", ["Relax", "Stress"])

    raw = load_edf(filepath)
    raw = preprocess_raw(raw)
    raw = pick_model_channels(raw, model_data.get("channel_names"))
    segments, labels, sfreq = create_labeled_segments(raw)
    window_seconds = float(model_data.get("window_seconds") or 4.0)
    overlap = float(model_data.get("overlap") or 0.5)

    feature_vectors = []
    prediction_labels = []

    for segment in segments:
        windows = window_data(segment, sfreq, window_sec=window_seconds, overlap=overlap)
        for window in windows:
            feature_vector = build_model_feature_vector(window, sfreq, feature_order, model_data)
            feature_vectors.append(feature_vector)

    if not feature_vectors:
        raise ValueError("No windows could be generated from the uploaded EDF file.")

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
    counts_by_name = Counter(prediction_names)
    total_windows = int(X.shape[0])
    relax_windows = int(counts_by_name.get("Relax", 0))
    stress_windows = int(counts_by_name.get("Stress", 0))
    relax_percent = round(100.0 * relax_windows / total_windows, 1)
    stress_percent = round(100.0 * stress_windows / total_windows, 1)

    label_name, label_count = counts_by_name.most_common(1)[0]
    final_label = label_names.index(label_name) if label_name in label_names else -1
    class_index = class_names.index(label_name) if label_name in class_names else 0
    confidence = float(np.mean(probabilities[:, class_index]))
    emotion_counts = {
        emotion: {
            "windows": int(counts_by_name.get(emotion, 0)),
            "percent": round(100.0 * counts_by_name.get(emotion, 0) / total_windows, 1),
        }
        for emotion in label_names
    }

    probability_map = {
        label_names[i]: float(np.mean(probabilities[:, i]))
        for i in range(len(label_names))
    }

    feature_map = {
        feature_order[i]: float(np.mean(X[:, i]))
        for i in range(len(feature_order))
    }

    waveform_plot = generate_waveform_plot(raw, f"waveform_{uuid.uuid4().hex}.png")
    power_plot = generate_power_plot(X, feature_order, f"power_{uuid.uuid4().hex}.png")

    return {
        "label": label_name,
        "label_id": final_label,
        "confidence": round(confidence * 100, 1),
        "total_windows": total_windows,
        "emotion_counts": emotion_counts,
        "relax_windows": relax_windows,
        "stress_windows": stress_windows,
        "relax_percent": relax_percent,
        "stress_percent": stress_percent,
        "probabilities": probability_map,
        "features": feature_map,
        "waveform_plot": waveform_plot,
        "power_plot": power_plot,
    }
