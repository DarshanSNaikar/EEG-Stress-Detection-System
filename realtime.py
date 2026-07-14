import csv
import json
import os
import re
import time
from collections import deque
from datetime import datetime

import joblib
import numpy as np
from pylsl import StreamInlet, resolve_streams
from sklearn.pipeline import Pipeline
from scipy.signal import butter, filtfilt, iirnotch

from features.extraction import (
    FAST_FEATURE_ORDER,
    XGB_FEATURE_ORDER,
    FEATURE_ORDER,
    build_feature_vector,
    build_xgb_feature_vector,
    extract_fast_features,
    extract_features,
)



ROOT_DIR = os.path.abspath(os.path.dirname(__file__))
DEAP_FAST_MODEL_PATH = os.path.join(ROOT_DIR, "models", "deap_fast_svm.pkl")
XGB_MODEL_PATH = os.path.join(ROOT_DIR, "models", "xgboost_emotion_model.pkl")
PRIMARY_MODEL_PATH = os.path.join(ROOT_DIR, "models", "model.pkl")
LEGACY_MODEL_PATH = os.path.join(ROOT_DIR, "models", "svm_model.pkl")
PREDICTION_FILE = os.path.join(ROOT_DIR, "current_prediction.txt")
DEBUG_FILE = os.path.join(ROOT_DIR, "realtime_debug.csv")
DEBUG_COLUMNS = [
    "timestamp",
    "raw_emotion",
    "smoothed_emotion",
    "confidence",
    "relax_probability",
    "stress_probability",
    "theta_power",
    "alpha_power",
    "beta_power",
    "relative_alpha",
    "relative_beta",
    "theta_beta_ratio",
    "alpha_beta_ratio",
    "raw_mean",
    "raw_std",
    "raw_min",
    "raw_max",
    "feature_mean",
    "feature_std",
    "channels",
]

DEFAULT_WINDOW_SECONDS = 4.0
PREDICT_EVERY_SECONDS = 0.5
SMOOTHING_WINDOW = 9
SWITCH_MIN_VOTES = 5
SWITCH_PROBABILITY_MARGIN = 0.12
MIN_DISPLAY_CONFIDENCE = 45.0
LABEL_MAP = {0: "Relax", 1: "Stress"}
TARGET_EMOTIONS = ["Relax", "Stress", "Happy", "Sad"]
PREFERRED_CHANNELS = ["Fp1", "Fp2", "F3", "F4", "Fz"]

IGNORED_CHANNELS = {"ECG Ref", "ECG", "A1", "A2", "X1", "X2"}

# The EDF training path uses MNE data in volts. Mitsar/EEG Studio LSL commonly
# streams EEG in microvolts, so convert live samples to volts before features.
LSL_SCALE_TO_VOLTS = 1e-6


def is_deap_fast_model(model_data):
    return str(model_data.get("model_version", "")).startswith("deap_fast")


def normalize_window(window):
    mean = np.mean(window, axis=1, keepdims=True)
    std = np.std(window, axis=1, keepdims=True)
    return (window - mean) / np.maximum(std, 1e-8)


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


def resolve_model_path():
    env_path = os.environ.get("EEG_MODEL_PATH")
    if env_path:
        return env_path
    if os.path.exists(DEAP_FAST_MODEL_PATH):
        return DEAP_FAST_MODEL_PATH
    if os.path.exists(PRIMARY_MODEL_PATH):
        return PRIMARY_MODEL_PATH
    return LEGACY_MODEL_PATH


def write_prediction(
    status,
    emotion="Waiting",
    confidence=None,
    relax_confidence=None,
    stress_confidence=None,
    raw_emotion=None,
    probabilities=None,
    channel_names=None,
    message="",
    svm=None,
    xgboost=None,
    fused=None,
    features=None,
):
    """Write the latest live state to a simple text file for Flask to read."""
    payload = {
        "status": status,
        "emotion": emotion,
        "confidence": confidence,
        "relax_confidence": relax_confidence,
        "stress_confidence": stress_confidence,
        "raw_emotion": raw_emotion,
        "probabilities": probabilities or {},
        "channels": channel_names or [],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "message": message,
    }

    if svm is not None:
        payload["svm"] = svm
    if xgboost is not None:
        payload["xgboost"] = xgboost
    if fused is not None:
        payload["fused"] = fused
    if features is not None:
        payload["features"] = features


    temp_path = f"{PREDICTION_FILE}.tmp"
    text = json.dumps(payload)

    for attempt in range(5):
        try:
            with open(temp_path, "w", encoding="utf-8") as file:
                file.write(text)
            os.replace(temp_path, PREDICTION_FILE)
            return
        except PermissionError:
            time.sleep(0.1 * (attempt + 1))

    with open(PREDICTION_FILE, "w", encoding="utf-8") as file:
        file.write(text)


def load_specific_model(model_path):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")

    model_data = joblib.load(model_path)
    if not isinstance(model_data, dict):
        model_data = {"model": model_data}
    model = model_data["model"]

    if "labels" in model_data:
        label_names = [str(label) for label in model_data["labels"]]
    elif "label_encoder" in model_data:
        label_names = [str(label) for label in model_data["label_encoder"].classes_]
    else:
        label_names = [LABEL_MAP[index] for index in sorted(LABEL_MAP)]

    return {
        "model": model,
        "model_data": model_data,
        "features": model_data.get("features"),
        "feature_count": model_data.get("feature_count"),
        "label_names": label_names,
        "model_version": model_data.get("model_version", "")
    }


def find_lsl_stream():
    """Find the first working EEG stream, preferring active ones."""
    write_prediction("Searching", message="Searching for EEG LSL stream")
    print("Searching for EEG LSL stream...")

    streams = resolve_streams()
    if not streams:
        raise RuntimeError("No LSL streams found. Start EEG Studio and enable LSL streaming.")

    # Filter to EEG streams
    eeg_streams = [s for s in streams if s.type().lower() == "eeg"]
    if not eeg_streams:
        eeg_streams = streams

    # Try to find a stream that is actively sending samples
    print(f"Found {len(eeg_streams)} candidate stream(s). Testing for active data...")
    for stream in eeg_streams:
        print(f"Testing stream: {stream.name()} (type: {stream.type()})")
        try:
            inlet = StreamInlet(stream)
            sample, timestamp = inlet.pull_sample(timeout=1.0)
            if sample is not None:
                print(f"Stream {stream.name()} is active. Selecting it.")
                return stream
            else:
                print(f"Stream {stream.name()} did not send samples within 1.0s.")
        except Exception as e:
            print(f"Error testing stream {stream.name()}: {e}")

    # Fallback to the first EEG stream if none are active
    print("No active streams detected. Falling back to the first available stream.")
    return eeg_streams[0]



def normalize_channel_name(name):
    cleaned = re.sub(r"^eeg\s+", "", name.strip(), flags=re.IGNORECASE)
    return re.sub(r"[^a-z0-9]", "", cleaned.lower())


def get_lsl_channel_names(stream):
    names = []
    channels = stream.desc().child("channels").child("channel")
    while not channels.empty():
        label = channels.child_value("label") or channels.child_value("name")
        names.append(label.strip() if label else f"Ch{len(names) + 1}")
        channels = channels.next_sibling()

    if len(names) != stream.channel_count():
        names = [f"Ch{i + 1}" for i in range(stream.channel_count())]
    return names


def select_realtime_channels(stream):
    channel_names = get_lsl_channel_names(stream)
    normalized = {normalize_channel_name(name): i for i, name in enumerate(channel_names)}

    selected_indices = []
    selected_names = []
    for preferred in PREFERRED_CHANNELS:
        key = normalize_channel_name(preferred)
        if key in normalized:
            index = normalized[key]
            selected_indices.append(index)
            selected_names.append(channel_names[index])

    if selected_indices:
        return selected_indices, selected_names

    ignored = {normalize_channel_name(name) for name in IGNORED_CHANNELS}
    selected_indices = [
        i for i, name in enumerate(channel_names)
        if normalize_channel_name(name) not in ignored
    ]
    selected_names = [channel_names[i] for i in selected_indices]
    if not selected_indices:
        raise RuntimeError("No usable EEG channels were found in the LSL stream.")
    return selected_indices, selected_names


def bandpass_filter(window, sfreq, low=1.0, high=40.0):
    nyquist = 0.5 * sfreq
    high = min(high, nyquist - 1.0)
    if high <= low:
        return window

    b, a = butter(4, [low / nyquist, high / nyquist], btype="band")
    return filtfilt(b, a, window, axis=1)


def notch_filter(window, sfreq, freqs=(50.0, 60.0)):
    filtered = window
    nyquist = 0.5 * sfreq
    for freq in freqs:
        if freq < nyquist:
            b, a = iirnotch(w0=freq, Q=30, fs=sfreq)
            filtered = filtfilt(b, a, filtered, axis=1)
    return filtered


def preprocess_live_window(window, sfreq):
    """Apply lightweight live preprocessing before feature extraction."""
    window = np.asarray(window, dtype=float)
    window = notch_filter(window, sfreq)
    return bandpass_filter(window, sfreq)


def append_debug_row(
    raw_emotion,
    smoothed_emotion,
    confidence,
    probabilities_by_label,
    raw_window,
    feature_vector,
    feature_details,
    channel_names,
):
    file_exists = os.path.exists(DEBUG_FILE)
    write_header = True
    if file_exists:
        try:
            with open(DEBUG_FILE, "r", encoding="utf-8") as existing_file:
                first_line = existing_file.readline().strip()
            write_header = first_line != ",".join(DEBUG_COLUMNS)
        except OSError:
            write_header = True

    with open(DEBUG_FILE, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if write_header:
            if file_exists:
                writer.writerow([])
            writer.writerow(DEBUG_COLUMNS)

        relax_probability = probabilities_by_label.get("Relax", "")
        stress_probability = probabilities_by_label.get("Stress", "")
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            raw_emotion,
            smoothed_emotion,
            confidence,
            relax_probability,
            stress_probability,
            feature_details.get("theta_power", 0.0),
            feature_details.get("alpha_power", 0.0),
            feature_details.get("beta_power", 0.0),
            feature_details.get("relative_alpha", 0.0),
            feature_details.get("relative_beta", 0.0),
            feature_details.get("theta_beta_ratio", 0.0),
            feature_details.get("alpha_beta_ratio", 0.0),
            float(np.mean(raw_window)),
            float(np.std(raw_window)),
            float(np.min(raw_window)),
            float(np.max(raw_window)),
            float(np.mean(feature_vector)),
            float(np.std(feature_vector)),
            " | ".join(channel_names),
        ])


def smooth_prediction(prediction_history, current_label, class_count):
    labels = [item["label"] for item in prediction_history]
    counts = np.bincount(labels, minlength=class_count)
    average_probabilities = np.mean([item["probabilities"] for item in prediction_history], axis=0)
    candidate_label = int(np.argmax(average_probabilities))

    if current_label is None:
        return candidate_label, average_probabilities

    if candidate_label == current_label:
        return current_label, average_probabilities

    candidate_votes = int(counts[candidate_label])
    current_probability = float(average_probabilities[current_label])
    candidate_probability = float(average_probabilities[candidate_label])
    has_enough_votes = candidate_votes >= min(SWITCH_MIN_VOTES, len(prediction_history))
    has_clear_margin = (
        candidate_probability - current_probability
    ) >= SWITCH_PROBABILITY_MARGIN

    if has_enough_votes and has_clear_margin:
        return candidate_label, average_probabilities

    return current_label, average_probabilities


def build_live_feature_vector(window, sfreq, expected_feature_names, model_data):
    if is_deap_fast_model(model_data):
        normalized_window = normalize_window(window)
        feature_details = extract_fast_features(normalized_window, sfreq)
        feature_names = expected_feature_names or FAST_FEATURE_ORDER
        return [feature_details[name] for name in feature_names], feature_details

    feature_details = extract_features(window, sfreq)
    if expected_feature_names:
        return [feature_details[name] for name in expected_feature_names], feature_details
    return build_feature_vector(window, sfreq), feature_details


def predict_window_dual(
    svm_payload,
    xgb_payload,
    samples,
    sfreq,
    fused_history,
    channel_names,
):
    """Predict emotional/stress states for both models using identical preprocessed windows and unified fusion."""
    raw_window = np.asarray(samples, dtype=float).T
    scaled_window = raw_window * LSL_SCALE_TO_VOLTS
    window = preprocess_live_window(scaled_window, sfreq)

    # 1. Extract unified 15 features once for both models
    features = build_feature_vector(window, sfreq)
    full_feature_details = extract_features(window, sfreq)
    x = np.asarray([features])

    # 2. Get probabilities from both models
    svm_probs = svm_payload["model"].predict_proba(x)[0]
    xgb_probs = xgb_payload["model"].predict_proba(x)[0]

    # Map probabilities to standardized class order
    svm_class_names = model_class_names(svm_payload["model"], svm_payload["label_names"])
    svm_prob_dict = {label: float(svm_probs[idx]) for idx, label in enumerate(svm_class_names)}
    svm_probs_aligned = np.asarray([svm_prob_dict.get(label, 0.0) for label in TARGET_EMOTIONS])

    xgb_class_names = model_class_names(xgb_payload["model"], xgb_payload["label_names"])
    xgb_prob_dict = {label: float(xgb_probs[idx]) for idx, label in enumerate(xgb_class_names)}
    xgb_probs_aligned = np.asarray([xgb_prob_dict.get(label, 0.0) for label in TARGET_EMOTIONS])

    # 3. Decision Fusion (Averaging & Smoothing)
    fused_probs = (svm_probs_aligned + xgb_probs_aligned) / 2.0
    fused_history.append(fused_probs)

    # Rolling average probability
    rolling_fused_probs = np.mean(fused_history, axis=0)
    agreed_idx = int(np.argmax(rolling_fused_probs))
    agreed_emotion = TARGET_EMOTIONS[agreed_idx]

    # 4. Compute local confidences (based on agreed emotion) and stress levels
    svm_confidence = round(float(svm_prob_dict.get(agreed_emotion, 0.0)) * 100.0, 1)
    xgb_confidence = round(float(xgb_prob_dict.get(agreed_emotion, 0.0)) * 100.0, 1)
    fused_confidence = round(float(rolling_fused_probs[agreed_idx]) * 100.0, 1)

    svm_stress_level = round(float(svm_prob_dict.get("Stress", 0.0)) * 100.0, 1)
    xgb_stress_level = round(float(xgb_prob_dict.get("Stress", 0.0)) * 100.0, 1)
    fused_stress_level = round(float(rolling_fused_probs[TARGET_EMOTIONS.index("Stress")]) * 100.0, 1)

    svm_prob_map = {label: round(svm_prob_dict.get(label, 0.0) * 100.0, 1) for label in TARGET_EMOTIONS}
    xgb_prob_map = {label: round(xgb_prob_dict.get(label, 0.0) * 100.0, 1) for label in TARGET_EMOTIONS}
    fused_prob_map = {label: round(rolling_fused_probs[idx] * 100.0, 1) for idx, label in enumerate(TARGET_EMOTIONS)}

    # Legacy debug row logging
    append_debug_row(
        agreed_emotion,
        agreed_emotion,
        fused_confidence,
        {label: val / 100.0 for label, val in fused_prob_map.items()},
        scaled_window,
        features,
        full_feature_details,
        channel_names,
    )

    print(
        f"[Consensus] {agreed_emotion} | "
        f"SVM: {svm_confidence}% (Stress {svm_stress_level}%) | "
        f"XGBoost: {xgb_confidence}% (Stress {xgb_stress_level}%) | "
        f"Fused: {fused_confidence}%"
    )

    return {
        "svm": {
            "emotion": agreed_emotion,
            "display_emotion": agreed_emotion,
            "raw_emotion": agreed_emotion,
            "confidence": svm_confidence,
            "probabilities": svm_prob_map,
            "stress_level": svm_stress_level,
        },
        "xgboost": {
            "emotion": agreed_emotion,
            "display_emotion": agreed_emotion,
            "raw_emotion": agreed_emotion,
            "confidence": xgb_confidence,
            "probabilities": xgb_prob_map,
            "stress_level": xgb_stress_level,
        },
        "fused": {
            "emotion": agreed_emotion,
            "display_emotion": agreed_emotion,
            "raw_emotion": agreed_emotion,
            "confidence": fused_confidence,
            "probabilities": fused_prob_map,
            "stress_level": fused_stress_level,
        },
        "features": full_feature_details,
    }



def run_realtime_prediction():
    # Load BOTH models
    print("Loading dual models...")
    svm_payload = load_specific_model(DEAP_FAST_MODEL_PATH)
    xgb_payload = load_specific_model(XGB_MODEL_PATH)

    stream = find_lsl_stream()
    selected_indices, selected_names = select_realtime_channels(stream)
    inlet = StreamInlet(stream)

    sfreq = float(stream.nominal_srate())
    if sfreq <= 0:
        sfreq = 256.0

    # Ensure consistent window buffering
    window_seconds = float(xgb_payload["model_data"].get("window_seconds") or DEFAULT_WINDOW_SECONDS)
    buffer_size = int(sfreq * window_seconds)
    samples = deque(maxlen=buffer_size)

    # Maintain 5-prediction rolling queue for fused decision smoothing
    fused_history = deque(maxlen=5)

    last_prediction_time = 0.0
    last_status_time = 0.0

    write_prediction(
        "Connected",
        channel_names=selected_names,
        message=f"Connected to {stream.name()} at {sfreq:g} Hz",
    )
    print(f"Connected to {stream.name()} ({stream.channel_count()} channels, {sfreq:g} Hz)")
    print(f"Realtime window: {window_seconds:g}s, prediction step: {PREDICT_EVERY_SECONDS}s")
    print(f"Decision Fusion Smoothing: last 5 predictions rolling average")
    print(f"Channels used ({len(selected_names)}): {', '.join(selected_names)}")
    print(f"SVM labels: {svm_payload['label_names']}")
    print(f"XGB labels: {xgb_payload['label_names']}")
    print("Receiving EEG data. Press Ctrl+C to stop.")

    while True:
        sample, _timestamp = inlet.pull_sample(timeout=1.0)
        if sample is None:
            write_prediction("Disconnected", message="No samples received from LSL")
            continue

        selected_sample = [sample[index] for index in selected_indices]
        samples.append(selected_sample)
        if len(samples) < buffer_size:
            now = time.time()
            if now - last_status_time >= 1.0:
                write_prediction(
                    "Buffering",
                    channel_names=selected_names,
                    message=f"Collecting {window_seconds:g} seconds of EEG data",
                )
                last_status_time = now
            continue

        now = time.time()
        if now - last_prediction_time < PREDICT_EVERY_SECONDS:
            continue

        result = predict_window_dual(
            svm_payload,
            xgb_payload,
            list(samples),
            sfreq,
            fused_history,
            selected_names,
        )

        write_prediction(
            "Connected",
            emotion=result["fused"]["display_emotion"],       # Synchronized emotion label
            confidence=result["fused"]["confidence"],           # Fused combined confidence
            relax_confidence=result["fused"]["probabilities"].get("Relax"),
            stress_confidence=result["fused"]["probabilities"].get("Stress"),
            raw_emotion=result["fused"]["raw_emotion"],
            probabilities=result["fused"]["probabilities"],
            channel_names=selected_names,
            message="Consensus predictions updated",
            svm=result["svm"],
            xgboost=result["xgboost"],
            fused=result["fused"],
            features=result["features"],
        )

        last_prediction_time = now



if __name__ == "__main__":
    try:
        run_realtime_prediction()
    except KeyboardInterrupt:
        write_prediction("Stopped", message="Realtime prediction stopped by user")
        print("\nRealtime prediction stopped.")
    except Exception as exc:
        write_prediction("Error", message=str(exc))
        raise
