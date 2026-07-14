import argparse
import csv
import glob
import os
from collections import Counter

import joblib
import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, iirnotch, sosfiltfilt
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features.extraction import extract_features
from utils.windowing import window_data


DEFAULT_DATA_DIRS = [
    os.path.join("dataset", "csv_dataset"),
    os.path.join("dataset", "stress", "csv_dataset"),
]
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
REALTIME_MODEL_PATH = os.path.join(MODEL_DIR, "svm_model.pkl")
REPORT_PATH = os.path.join(MODEL_DIR, "csv_dataset_training_report.txt")
CONFUSION_MATRIX_PATH = os.path.join(MODEL_DIR, "csv_dataset_confusion_matrix.csv")

TARGET_EMOTIONS = ["Relax", "Stress", "Happy", "Sad"]
LABEL_TO_ID = {label: index for index, label in enumerate(TARGET_EMOTIONS)}
FRONTAL_CHANNELS = ["Fp1", "Fp2", "F3", "F4", "Fz"]

# The added CSV files use numeric 0..31 headers. This is the common 32-channel
# frontal layout used by the existing DEAP-compatible trainer in this project.
DEFAULT_32_CHANNEL_ORDER = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "F4", "F8", "FC6", "FC2", "C4", "T8",
    "CP6", "CP2", "P4", "P8", "PO4", "O2", "Fz", "Cz",
]

FOLDER_ALIASES = {
    "relax": "Relax",
    "rest": "Relax",
    "baseline": "Relax",
    "calm": "Relax",
    "stress": "Stress",
    "arithmetic": "Stress",
    "mental_arithmetic": "Stress",
    "happy": "Happy",
    "happiness": "Happy",
    "joy": "Happy",
    "sad": "Sad",
    "sadness": "Sad",
}

FEATURE_ORDER = [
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


def normalize_name(value):
    return "".join(ch for ch in str(value).lower().strip() if ch.isalnum())


def resolve_data_dir(data_dir):
    if data_dir:
        if os.path.isdir(data_dir):
            return data_dir
        raise FileNotFoundError(f"CSV dataset folder not found: {data_dir}")

    for candidate in DEFAULT_DATA_DIRS:
        if os.path.isdir(candidate):
            return candidate

    searched = ", ".join(DEFAULT_DATA_DIRS)
    raise FileNotFoundError(f"CSV dataset folder not found. Searched: {searched}")


def infer_emotion_from_path(csv_path, data_dir):
    relative_parts = os.path.relpath(csv_path, data_dir).split(os.sep)[:-1]
    for part in reversed(relative_parts):
        alias = FOLDER_ALIASES.get(normalize_name(part))
        if alias:
            return alias
    return None


def discover_csv_files(data_dir):
    file_paths = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not file_paths:
        raise FileNotFoundError(f"No CSV files found under: {data_dir}")

    labelled = []
    skipped = []
    for file_path in file_paths:
        emotion = infer_emotion_from_path(file_path, data_dir)
        if emotion is None:
            skipped.append(file_path)
            continue
        labelled.append((file_path, emotion))

    if skipped:
        print(f"Skipped {len(skipped)} CSV file(s) without a recognized emotion folder.")
    if not labelled:
        raise RuntimeError(
            "No labeled CSV files were found. Put files under emotion folders such as "
            "Relax, Stress, Happy, Sad, or recognized aliases like Rest and Arithmetic."
        )
    return labelled


def drop_non_signal_columns(df):
    drop_columns = []
    for column in df.columns:
        key = normalize_name(column)
        if key.startswith("unnamed") or key in {"index", "time", "timestamp", "sample"}:
            drop_columns.append(column)
    return df.drop(columns=drop_columns, errors="ignore")


def resolve_frontal_columns(columns):
    normalized_to_column = {normalize_name(column): column for column in columns}
    selected = []
    for channel in FRONTAL_CHANNELS:
        key = normalize_name(channel)
        eeg_key = normalize_name(f"EEG {channel}")
        if key in normalized_to_column:
            selected.append(normalized_to_column[key])
        elif eeg_key in normalized_to_column:
            selected.append(normalized_to_column[eeg_key])

    if len(selected) == len(FRONTAL_CHANNELS):
        return selected

    numeric_columns = []
    for column in columns:
        try:
            numeric_columns.append((int(str(column)), column))
        except ValueError:
            continue
    numeric_columns.sort(key=lambda item: item[0])

    if len(numeric_columns) >= len(DEFAULT_32_CHANNEL_ORDER):
        numeric_lookup = {index: column for index, column in numeric_columns}
        mapped_columns = []
        for channel in FRONTAL_CHANNELS:
            channel_index = DEFAULT_32_CHANNEL_ORDER.index(channel)
            if channel_index not in numeric_lookup:
                break
            mapped_columns.append(numeric_lookup[channel_index])
        if len(mapped_columns) == len(FRONTAL_CHANNELS):
            return mapped_columns

    raise ValueError(
        "Could not find all frontal channels Fp1, Fp2, F3, F4, Fz. "
        "Use named columns or 32 numeric columns in the expected channel order."
    )


def load_csv_signal(csv_path, scale):
    df = pd.read_csv(csv_path)
    df = drop_non_signal_columns(df)
    numeric_df = df.apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all")
    selected_columns = resolve_frontal_columns(numeric_df.columns)
    signal = numeric_df[selected_columns].to_numpy(dtype=float).T
    signal = np.nan_to_num(signal, nan=0.0, posinf=0.0, neginf=0.0)
    return signal * scale, selected_columns


def notch_filter(data, sfreq, freqs=(50.0, 60.0)):
    filtered = data
    nyquist = 0.5 * sfreq
    for freq in freqs:
        if freq < nyquist:
            b, a = iirnotch(w0=freq, Q=30, fs=sfreq)
            filtered = filtfilt(b, a, filtered, axis=1)
    return filtered


def bandpass_filter(data, sfreq, low=1.0, high=40.0):
    nyquist = 0.5 * sfreq
    high = min(high, nyquist - 1.0)
    if high <= low:
        return data
    sos = butter(4, [low / nyquist, high / nyquist], btype="band", output="sos")
    return sosfiltfilt(sos, data, axis=1)


def preprocess_signal(data, sfreq):
    if data.shape[1] < int(sfreq):
        return data
    try:
        return bandpass_filter(notch_filter(data, sfreq), sfreq)
    except ValueError:
        return data


def build_feature_vector(window, sfreq):
    features = extract_features(window, sfreq)
    return [features[name] for name in FEATURE_ORDER]


def build_dataset(data_dir, sfreq, window_sec, overlap, scale):
    labelled_files = discover_csv_files(data_dir)
    print(f"Using CSV dataset: {data_dir}")
    print(f"Using frontal channels: {FRONTAL_CHANNELS}")
    print(f"Sampling rate: {sfreq:g} Hz")

    X = []
    y = []
    file_counts = Counter()
    window_counts = Counter()
    resolved_columns = None

    for csv_path, emotion in labelled_files:
        signal, selected_columns = load_csv_signal(csv_path, scale=scale)
        resolved_columns = selected_columns
        signal = preprocess_signal(signal, sfreq)
        windows = window_data(signal, sfreq, window_sec=window_sec, overlap=overlap)
        file_counts[emotion] += 1

        for window in windows:
            X.append(build_feature_vector(window, sfreq))
            y.append(emotion)
            window_counts[emotion] += 1

        print(f"{os.path.relpath(csv_path, data_dir)} -> {emotion}: {len(windows)} windows")

    if not X:
        raise RuntimeError("No feature windows were generated from the CSV dataset.")

    print(f"Resolved CSV columns for frontal channels: {dict(zip(FRONTAL_CHANNELS, resolved_columns or []))}")
    print(f"CSV file counts by emotion: {dict(file_counts)}")
    print(f"Window counts by emotion before balancing: {dict(window_counts)}")

    missing = [emotion for emotion in TARGET_EMOTIONS if window_counts.get(emotion, 0) == 0]
    if missing:
        raise RuntimeError(
            "Cannot train the requested four-emotion model because these classes are missing "
            f"from the CSV dataset: {missing}. Found classes: {sorted(window_counts)}."
        )

    return np.asarray(X, dtype=float), np.asarray(y)


def balance_classes(X, y, random_state=42):
    rng = np.random.RandomState(random_state)
    counts = Counter(y)
    min_count = min(counts.values())
    selected_indices = []

    for emotion in TARGET_EMOTIONS:
        indices = np.where(y == emotion)[0]
        rng.shuffle(indices)
        selected_indices.extend(indices[:min_count])

    selected_indices = np.asarray(selected_indices)
    rng.shuffle(selected_indices)
    return X[selected_indices], y[selected_indices]


def train_svm(X_train, y_train, cv_splits):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(class_weight="balanced", probability=True, random_state=42)),
    ])
    param_grid = [
        {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
        {"svc__kernel": ["rbf"], "svc__C": [0.1, 1, 10, 100], "svc__gamma": ["scale", "auto"]},
        {"svc__kernel": ["poly"], "svc__C": [0.1, 1, 10], "svc__gamma": ["scale"], "svc__degree": [2, 3]},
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
    return grid


def save_confusion_matrix(matrix):
    os.makedirs(MODEL_DIR, exist_ok=True)
    with open(CONFUSION_MATRIX_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual\\predicted", *TARGET_EMOTIONS])
        for label, row in zip(TARGET_EMOTIONS, matrix):
            writer.writerow([label, *row.tolist()])


def save_outputs(grid, accuracy, report, matrix, args, class_counts):
    os.makedirs(MODEL_DIR, exist_ok=True)
    best_model = grid.best_estimator_
    scaler = best_model.named_steps["scaler"]
    payload = {
        "model": best_model,
        "scaler": scaler,
        "labels": TARGET_EMOTIONS,
        "label_to_id": LABEL_TO_ID,
        "features": FEATURE_ORDER,
        "feature_count": len(FEATURE_ORDER),
        "channel_names": FRONTAL_CHANNELS,
        "sfreq": args.sfreq,
        "window_seconds": args.window_sec,
        "overlap": args.overlap,
        "source_dataset": args.data_dir,
        "scale": args.scale,
        "class_counts": dict(class_counts),
        "best_params": grid.best_params_,
        "best_cv_score": float(grid.best_score_),
        "test_accuracy": float(accuracy),
        "model_version": "csv_frontal_four_emotion_svm_v1",
    }

    joblib.dump(payload, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    joblib.dump(payload, REALTIME_MODEL_PATH)
    save_confusion_matrix(matrix)

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        file.write("CSV frontal four-emotion SVM training report\n")
        file.write(f"Dataset: {args.data_dir}\n")
        file.write(f"Channels: {', '.join(FRONTAL_CHANNELS)}\n")
        file.write(f"Features: {', '.join(FEATURE_ORDER)}\n")
        file.write(f"Balanced class counts: {dict(class_counts)}\n")
        file.write(f"Best parameters: {grid.best_params_}\n")
        file.write(f"Best CV macro F1: {grid.best_score_:.4f}\n")
        file.write(f"Accuracy: {accuracy:.4f}\n\n")
        file.write("Confusion matrix:\n")
        file.write(np.array2string(matrix))
        file.write("\n\nClassification report:\n")
        file.write(report)

    print(f"\nSaved model payload: {MODEL_PATH}")
    print(f"Saved scaler: {SCALER_PATH}")
    print(f"Saved realtime-compatible model: {REALTIME_MODEL_PATH}")
    print(f"Saved confusion matrix: {CONFUSION_MATRIX_PATH}")
    print(f"Saved training report: {REPORT_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Train a four-emotion SVM from frontal-channel CSV EEG files.")
    parser.add_argument("--data-dir", default=None, help="Folder containing emotion subfolders with CSV files.")
    parser.add_argument("--sfreq", type=float, default=160.0, help="CSV sampling rate in Hz.")
    parser.add_argument("--window-sec", type=float, default=4.0, help="Window size in seconds.")
    parser.add_argument("--overlap", type=float, default=0.5, help="Window overlap fraction.")
    parser.add_argument("--scale", type=float, default=1e-6, help="Scale raw CSV values before feature extraction.")
    parser.add_argument("--cv", type=int, default=5, help="Stratified CV folds for GridSearchCV.")
    args = parser.parse_args()

    args.data_dir = resolve_data_dir(args.data_dir)
    X, y_text = build_dataset(
        data_dir=args.data_dir,
        sfreq=args.sfreq,
        window_sec=args.window_sec,
        overlap=args.overlap,
        scale=args.scale,
    )

    print("Balancing all emotion classes equally...")
    X, y_text = balance_classes(X, y_text)
    balanced_counts = Counter(y_text)
    print(f"Balanced class counts: {dict(balanced_counts)}")

    y = np.asarray([LABEL_TO_ID[label] for label in y_text], dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    grid = train_svm(X_train, y_train, cv_splits=args.cv)
    print(f"\nBest parameters: {grid.best_params_}")
    print(f"Best CV macro F1: {grid.best_score_:.4f}")

    y_pred = grid.best_estimator_.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred, labels=list(range(len(TARGET_EMOTIONS))))
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(TARGET_EMOTIONS))),
        target_names=TARGET_EMOTIONS,
        zero_division=0,
    )

    print("\nConfusion matrix:")
    print(matrix)
    print(f"\nAccuracy: {accuracy:.4f}")
    print("\nClassification report:")
    print(report)

    save_outputs(grid, accuracy, report, matrix, args, balanced_counts)


if __name__ == "__main__":
    main()
