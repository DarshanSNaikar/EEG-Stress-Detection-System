import argparse
import glob
import os
import pickle
from collections import Counter, defaultdict

import joblib
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from features.extraction import extract_features
from utils.windowing import window_data


DEFAULT_DEAP_DIR = os.path.join("dataset", "deap")
FALLBACK_DEAP_DIR = os.path.join("dataset", "stress", "kaggle_dataset")
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "deap_svm_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "deap_scaler.pkl")

DEAP_SFREQ = 128.0
VALENCE_INDEX = 0
AROUSAL_INDEX = 1
EMOTION_THRESHOLD = 5.0

# DEAP .dat files contain 32 EEG channels followed by 8 peripheral channels.
# This standard channel order is used by the preprocessed DEAP Python files.
DEAP_EEG_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "F4", "F8", "FC6", "FC2", "C4", "T8",
    "CP6", "CP2", "P4", "P8", "PO4", "O2", "Fz", "Cz",
]
PREFERRED_FRONTAL_CHANNELS = ["Fp1", "Fp2", "F3", "F4", "Fz"]

DEAP_FEATURE_ORDER = [
    "mean",
    "std",
    "variance",
    "rms",
    "delta_power",
    "theta_power",
    "alpha_power",
    "beta_power",
    "relative_alpha",
    "relative_beta",
    "theta_beta_ratio",
    "alpha_beta_ratio",
    "hjorth_activity",
    "hjorth_mobility",
    "hjorth_complexity",
]


def resolve_data_dir(data_dir):
    """Use dataset/deap by default, with a helpful fallback for the current project."""
    if os.path.isdir(data_dir):
        return data_dir
    if data_dir == DEFAULT_DEAP_DIR and os.path.isdir(FALLBACK_DEAP_DIR):
        print(f"'{DEFAULT_DEAP_DIR}' not found. Using '{FALLBACK_DEAP_DIR}' instead.")
        return FALLBACK_DEAP_DIR
    raise FileNotFoundError(f"DEAP dataset folder not found: {data_dir}")


def load_deap_file(file_path):
    """Load one DEAP Python pickle .dat file."""
    with open(file_path, "rb") as file:
        return pickle.load(file, encoding="latin1")


def map_emotion(valence, arousal, threshold=EMOTION_THRESHOLD):
    """Convert DEAP valence/arousal ratings into four emotion classes."""
    if valence == threshold or arousal == threshold:
        return None
    if valence > threshold and arousal > threshold:
        return "Happy"
    if valence < threshold and arousal > threshold:
        return "Stress"
    if valence > threshold and arousal < threshold:
        return "Relax"
    if valence < threshold and arousal < threshold:
        return "Sad"
    return None


def select_frontal_channels():
    """Return indices for the preferred frontal emotion channels."""
    selected = []
    for channel in PREFERRED_FRONTAL_CHANNELS:
        if channel in DEAP_EEG_CHANNELS:
            selected.append(DEAP_EEG_CHANNELS.index(channel))

    if not selected:
        raise ValueError("No frontal channels were found in the DEAP channel list.")

    return selected, [DEAP_EEG_CHANNELS[index] for index in selected]


def bandpass_filter(data, sfreq, low=1.0, high=40.0):
    nyquist = 0.5 * sfreq
    high = min(high, nyquist - 1.0)
    sos = butter(4, [low / nyquist, high / nyquist], btype="band", output="sos")
    return sosfiltfilt(sos, data, axis=1)


def notch_filter(data, sfreq, freqs=(50.0, 60.0)):
    filtered = data
    nyquist = 0.5 * sfreq
    for freq in freqs:
        if freq < nyquist:
            b, a = iirnotch(w0=freq, Q=30, fs=sfreq)
            filtered = filtfilt(b, a, filtered, axis=1)
    return filtered


def preprocess_trial(trial_data, sfreq):
    """Apply the same simple 1-40 Hz EEG filtering used by realtime prediction."""
    trial_data = np.asarray(trial_data, dtype=float)
    trial_data = notch_filter(trial_data, sfreq)
    return bandpass_filter(trial_data, sfreq)


def build_deap_feature_vector(window, sfreq):
    """Extract the DEAP multi-emotion feature vector in a fixed order."""
    features = extract_features(window, sfreq)
    return [features[name] for name in DEAP_FEATURE_ORDER]


def build_dataset(data_dir, max_subjects=None, threshold=EMOTION_THRESHOLD):
    """Load all DEAP files and create window-level feature samples."""
    data_dir = resolve_data_dir(data_dir)
    file_paths = sorted(glob.glob(os.path.join(data_dir, "s*.dat")))
    if max_subjects is not None:
        file_paths = file_paths[:max_subjects]
    if not file_paths:
        raise FileNotFoundError(f"No DEAP .dat files found in: {data_dir}")

    channel_indices, channel_names = select_frontal_channels()
    X = []
    y = []
    trial_counts = Counter()

    print(f"Using DEAP folder: {data_dir}")
    print(f"Using channels: {channel_names}")
    print(f"Sampling rate: {DEAP_SFREQ:g} Hz")

    for file_path in file_paths:
        subject = os.path.splitext(os.path.basename(file_path))[0]
        deap = load_deap_file(file_path)
        data = deap["data"]
        labels = deap["labels"]
        print(f"Loading {subject}: data={data.shape}, labels={labels.shape}")

        for trial_index, trial in enumerate(data):
            valence = float(labels[trial_index, VALENCE_INDEX])
            arousal = float(labels[trial_index, AROUSAL_INDEX])
            emotion = map_emotion(valence, arousal, threshold=threshold)
            if emotion is None:
                continue

            eeg_trial = trial[channel_indices, :]
            eeg_trial = preprocess_trial(eeg_trial, DEAP_SFREQ)
            windows = window_data(eeg_trial, DEAP_SFREQ, window_sec=4, overlap=0.5)

            for window in windows:
                X.append(build_deap_feature_vector(window, DEAP_SFREQ))
                y.append(emotion)
                trial_counts[emotion] += 1

    if not X:
        raise RuntimeError("No DEAP training windows were generated.")

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    print(f"Generated feature matrix: {X.shape}")
    print(f"Window class counts: {dict(trial_counts)}")
    missing = sorted(set(["Happy", "Stress", "Relax", "Sad"]) - set(trial_counts.keys()))
    if missing:
        print(
            "WARNING: These emotion classes were not present after valence/arousal mapping "
            f"with threshold {threshold}: {missing}"
        )
    return X, y, channel_indices, channel_names


def balance_classes(X, y, random_state=42):
    """Downsample classes to equal counts to reduce single-emotion bias."""
    rng = np.random.RandomState(random_state)
    classes, counts = np.unique(y, return_counts=True)
    min_count = int(np.min(counts))
    selected_indices = []

    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        selected_indices.extend(cls_indices[:min_count])

    selected_indices = np.asarray(selected_indices)
    rng.shuffle(selected_indices)
    return X[selected_indices], y[selected_indices]


def train_model(X_train, y_train, cv_splits=5):
    """Tune and train an SVM Pipeline with StandardScaler + SVC."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(probability=True, class_weight="balanced", random_state=42)),
    ])

    param_grid = [
        {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
        {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10], "svc__gamma": ["scale", "auto"]},
    ]
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)

    grid = GridSearchCV(
        pipeline,
        param_grid,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    grid.fit(X_train, y_train)
    return grid, cv


def print_evaluation(model, X_test, y_test, labels):
    """Print overall and per-emotion model metrics."""
    y_pred = model.predict(X_test)
    overall_accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_test, y_pred, average="macro", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)

    print("\n=== Evaluation ===")
    print(f"Overall accuracy: {overall_accuracy:.4f}")
    print(f"Macro precision : {precision:.4f}")
    print(f"Macro recall    : {recall:.4f}")
    print(f"Macro F1-score  : {f1:.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, y_pred, labels=labels))
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, labels=labels, zero_division=0))

    print("Per-emotion accuracy:")
    per_emotion = defaultdict(lambda: {"correct": 0, "total": 0})
    for truth, pred in zip(y_test, y_pred):
        per_emotion[truth]["total"] += 1
        if truth == pred:
            per_emotion[truth]["correct"] += 1
    for label in labels:
        total = per_emotion[label]["total"]
        correct = per_emotion[label]["correct"]
        accuracy = correct / total if total else 0.0
        print(f"  {label}: {accuracy:.4f} ({correct}/{total})")


def save_outputs(grid, label_encoder, channel_indices, channel_names, cv_scores, threshold):
    os.makedirs(MODEL_DIR, exist_ok=True)
    best_model = grid.best_estimator_
    scaler = best_model.named_steps["scaler"]

    model_payload = {
        "model": best_model,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "labels": list(label_encoder.classes_),
        "features": DEAP_FEATURE_ORDER,
        "feature_count": len(DEAP_FEATURE_ORDER),
        "channel_indices": channel_indices,
        "channel_names": channel_names,
        "sfreq": DEAP_SFREQ,
        "window_seconds": 4,
        "overlap": 0.5,
        "valence_arousal_threshold": threshold,
        "emotion_mapping": {
            "high_valence_high_arousal": "Happy",
            "low_valence_high_arousal": "Stress",
            "high_valence_low_arousal": "Relax",
            "low_valence_low_arousal": "Sad",
        },
        "best_params": grid.best_params_,
        "best_cv_score": float(grid.best_score_),
        "full_cv_scores": [float(score) for score in cv_scores],
        "model_version": "deap_svm_v1",
    }

    joblib.dump(model_payload, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nSaved model: {MODEL_PATH}")
    print(f"Saved scaler: {SCALER_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Train a multi-emotion SVM using DEAP .dat files.")
    parser.add_argument("--data-dir", default=DEFAULT_DEAP_DIR, help="Folder containing DEAP s01.dat ... s32.dat files.")
    parser.add_argument("--cv", type=int, default=5, help="Stratified K-fold CV splits.")
    parser.add_argument("--max-subjects", type=int, default=None, help="Optional quick test limit.")
    parser.add_argument("--no-balance", action="store_true", help="Disable class balancing before training.")
    parser.add_argument("--threshold", type=float, default=4.5, help="Valence/arousal split threshold.")
    args = parser.parse_args()

    X, y_text, channel_indices, channel_names = build_dataset(
        args.data_dir,
        max_subjects=args.max_subjects,
        threshold=args.threshold,
    )
    if not args.no_balance:
        print("Balancing classes by downsampling majority classes...")
        X, y_text = balance_classes(X, y_text)
        print(f"Balanced class counts: {dict(Counter(y_text))}")

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_text)
    labels = list(label_encoder.classes_)
    print(f"Encoded labels: {dict(zip(labels, label_encoder.transform(labels)))}")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    grid, cv = train_model(X_train, y_train, cv_splits=args.cv)
    print(f"\nBest parameters: {grid.best_params_}")
    print(f"Best CV macro F1: {grid.best_score_:.4f}")

    cv_scores = cross_val_score(grid.best_estimator_, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"Full dataset CV accuracy: {cv_scores.mean():.4f} +/- {cv_scores.std():.4f}")

    y_test_text = label_encoder.inverse_transform(y_test)
    y_pred_text = label_encoder.inverse_transform(grid.best_estimator_.predict(X_test))
    print_evaluation(grid.best_estimator_, X_test, y_test, label_encoder.transform(labels))
    print("\nText-label classification report:")
    print(classification_report(y_test_text, y_pred_text, labels=labels, zero_division=0))

    save_outputs(grid, label_encoder, channel_indices, channel_names, cv_scores, args.threshold)


if __name__ == "__main__":
    main()
