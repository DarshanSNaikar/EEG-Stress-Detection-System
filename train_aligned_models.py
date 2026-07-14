import argparse
import glob
import os
import pickle
from collections import Counter

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from features.extraction import FEATURE_ORDER, build_feature_vector
from utils.windowing import window_data

# Use dataset/stress/kaggle_dataset as it contains all preprocessed .dat files
DEFAULT_DATA_DIR = os.path.join("dataset", "stress", "kaggle_dataset")
MODEL_DIR = "models"
SVM_MODEL_PATH = os.path.join(MODEL_DIR, "deap_fast_svm.pkl")
XGB_MODEL_PATH = os.path.join(MODEL_DIR, "xgboost_emotion_model.pkl")

DEAP_SFREQ = 128.0
VALENCE_INDEX = 0
AROUSAL_INDEX = 1
DEFAULT_THRESHOLD = 5.0
DEFAULT_MAX_SUBJECTS = 10

TARGET_EMOTIONS = ["Relax", "Stress", "Happy", "Sad"]
LABEL_TO_ID = {label: index for index, label in enumerate(TARGET_EMOTIONS)}

DEAP_EEG_CHANNELS = [
    "Fp1", "AF3", "F3", "F7", "FC5", "FC1", "C3", "T7",
    "CP5", "CP1", "P3", "P7", "PO3", "O1", "Oz", "Pz",
    "Fp2", "AF4", "F4", "F8", "FC6", "FC2", "C4", "T8",
    "CP6", "CP2", "P4", "P8", "PO4", "O2", "Fz", "Cz",
]
FRONTAL_CHANNELS = ["Fp1", "Fp2", "F3", "F4", "Fz"]


def resolve_subject_files(data_dir, max_subjects):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"DEAP folder not found: {data_dir}")

    files = sorted(glob.glob(os.path.join(data_dir, "s*.dat")))
    if max_subjects:
        files = files[:max_subjects]
    if not files:
        raise FileNotFoundError(f"No DEAP .dat files found in: {data_dir}")
    return files


def load_deap_file(file_path):
    with open(file_path, "rb") as file:
        return pickle.load(file, encoding="latin1")


def select_frontal_indices():
    indices = [DEAP_EEG_CHANNELS.index(channel) for channel in FRONTAL_CHANNELS]
    return indices


def map_emotion(valence, arousal, threshold):
    """Map valence/arousal quadrants with threshold 5.0.

    High Valence + High Arousal -> Happy
    Low Valence + High Arousal  -> Stress
    High Valence + Low Arousal  -> Relax
    Low Valence + Low Arousal   -> Sad
    """
    high_valence = valence >= threshold
    high_arousal = arousal >= threshold

    if high_valence and high_arousal:
        return "Happy"
    if not high_valence and high_arousal:
        return "Stress"
    if high_valence and not high_arousal:
        return "Relax"
    return "Sad"


def build_dataset(data_dir, max_subjects, threshold, window_sec, overlap):
    files = resolve_subject_files(data_dir, max_subjects)
    frontal_indices = select_frontal_indices()

    X = []
    y = []
    trial_counts = Counter()
    window_counts = Counter()

    print(f"Using DEAP folder: {data_dir}")
    print(f"Using subjects: {[os.path.basename(path) for path in files]}")
    print(f"Using frontal channels: {FRONTAL_CHANNELS}")
    print(f"Sampling frequency: {DEAP_SFREQ:g} Hz")
    print(f"Valence/arousal threshold: {threshold:g}")

    for file_path in files:
        subject = os.path.splitext(os.path.basename(file_path))[0]
        deap = load_deap_file(file_path)
        data = deap["data"]
        labels = deap["labels"]
        print(f"Loading {subject}: data={data.shape}, labels={labels.shape}")

        for trial_index, trial in enumerate(data):
            valence = float(labels[trial_index, VALENCE_INDEX])
            arousal = float(labels[trial_index, AROUSAL_INDEX])
            emotion = map_emotion(valence, arousal, threshold)
            trial_counts[emotion] += 1

            frontal_trial = trial[frontal_indices, :]
            # Windowing (e.g. 4 seconds, 50% overlap)
            windows = window_data(frontal_trial, DEAP_SFREQ, window_sec=window_sec, overlap=overlap)
            for window in windows:
                # Extract unified 15 features matching FEATURE_ORDER
                features = build_feature_vector(window, DEAP_SFREQ)
                X.append(features)
                y.append(emotion)
                window_counts[emotion] += 1

    missing = [emotion for emotion in TARGET_EMOTIONS if window_counts.get(emotion, 0) == 0]
    if missing:
        raise RuntimeError(
            f"Missing emotion class(es) after labeling: {missing}. "
            "Try more subjects or adjust threshold policy."
        )

    print(f"Trial class distribution: {dict(trial_counts)}")
    print(f"Window class distribution before balancing: {dict(window_counts)}")
    return np.asarray(X, dtype=float), np.asarray(y), trial_counts, window_counts


def balance_classes(X, y, random_state):
    """Downsample each class to match the size of the smallest class."""
    rng = np.random.RandomState(random_state)
    counts = Counter(y)
    min_count = min(counts.values())
    selected = []

    for emotion in TARGET_EMOTIONS:
        indices = np.where(y == emotion)[0]
        rng.shuffle(indices)
        selected.extend(indices[:min_count])

    selected = np.asarray(selected)
    rng.shuffle(selected)
    return X[selected], y[selected]


def train_svm(X_train, y_train, cv_splits):
    print("\n--- Training SVM Model (with probability=True) ---")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42)),
    ])
    param_grid = {
        "svc__C": [0.5, 1, 5, 10],
        "svc__gamma": ["scale", 0.01, 0.05, 0.1],
    }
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
    print(f"SVM Best Parameters: {grid.best_params_}")
    print(f"SVM Best CV F1 Score: {grid.best_score_:.4f}")
    return grid


def train_xgboost(X_train, y_train, cv_splits):
    print("\n--- Training XGBoost Model ---")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("xgb", XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        )),
    ])
    param_grid = {
        "xgb__n_estimators": [50, 100, 150],
        "xgb__max_depth": [3, 5, 7],
        "xgb__learning_rate": [0.05, 0.1, 0.2],
    }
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
    print(f"XGBoost Best Parameters: {grid.best_params_}")
    print(f"XGBoost Best CV F1 Score: {grid.best_score_:.4f}")
    return grid


def save_model_payload(path, grid, args, balanced_counts, accuracy, model_version):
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
        "channel_indices": select_frontal_indices(),
        "sfreq": DEAP_SFREQ,
        "window_seconds": args.window_sec,
        "overlap": args.overlap,
        "valence_arousal_threshold": args.threshold,
        "threshold_policy": "valence >= threshold, arousal >= threshold",
        "class_counts": dict(balanced_counts),
        "best_params": grid.best_params_,
        "best_cv_score": float(grid.best_score_),
        "test_accuracy": float(accuracy),
        "source_dataset": args.data_dir,
        "subjects_used": int(args.max_subjects),
        "model_version": model_version,
    }

    joblib.dump(payload, path)
    print(f"Saved aligned model payload to: {path}")


def main():
    parser = argparse.ArgumentParser(description="Synchronous Dual-Model Aligned EEG Training.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Folder containing DEAP s*.dat files.")
    parser.add_argument("--max-subjects", type=int, default=DEFAULT_MAX_SUBJECTS, help="Use first N subjects.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Valence/arousal threshold.")
    parser.add_argument("--window-sec", type=float, default=4.0, help="Window size in seconds.")
    parser.add_argument("--overlap", type=float, default=0.5, help="Window overlap fraction.")
    parser.add_argument("--cv", type=int, default=3, help="Grid search cross-validation splits.")
    parser.add_argument("--random-state", type=int, default=42, help="Reproducibility seed.")
    args = parser.parse_args()

    # Absolute path check
    if not os.path.exists(args.data_dir):
        abs_data_dir = os.path.abspath(args.data_dir)
        if os.path.exists(abs_data_dir):
            args.data_dir = abs_data_dir

    X, y_text, _trial_counts, _window_counts = build_dataset(
        args.data_dir,
        args.max_subjects,
        args.threshold,
        args.window_sec,
        args.overlap,
    )

    print("\nBalancing classes equally...")
    X, y_text = balance_classes(X, y_text, args.random_state)
    balanced_counts = Counter(y_text)
    print(f"Balanced class distribution: {dict(balanced_counts)}")

    # Convert label strings to numeric IDs for GridSearch compatibility
    y = np.asarray([LABEL_TO_ID[label] for label in y_text], dtype=int)

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=args.random_state, stratify=y
    )
    print(f"Split sizes: Train={len(X_train)} windows, Test={len(X_test)} windows")

    # 1. Train Aligned SVM Model
    svm_grid = train_svm(X_train, y_train, args.cv)
    svm_preds = svm_grid.best_estimator_.predict(X_test)
    svm_acc = accuracy_score(y_test, svm_preds)
    print(f"SVM Test Split Accuracy: {svm_acc * 100:.2f}%")
    print(classification_report(y_test, svm_preds, target_names=TARGET_EMOTIONS))

    # 2. Train Aligned XGBoost Model
    xgb_grid = train_xgboost(X_train, y_train, args.cv)
    xgb_preds = xgb_grid.best_estimator_.predict(X_test)
    xgb_acc = accuracy_score(y_test, xgb_preds)
    print(f"XGBoost Test Split Accuracy: {xgb_acc * 100:.2f}%")
    print(classification_report(y_test, xgb_preds, target_names=TARGET_EMOTIONS))

    # Save Payloads
    os.makedirs(MODEL_DIR, exist_ok=True)
    save_model_payload(
        SVM_MODEL_PATH,
        svm_grid,
        args,
        balanced_counts,
        svm_acc,
        "deap_fast_svm_aligned_v1",
    )
    save_model_payload(
        XGB_MODEL_PATH,
        xgb_grid,
        args,
        balanced_counts,
        xgb_acc,
        "deap_xgboost_aligned_v1",
    )

    print("\n--- Auto-generating Performance Metrics Dashboard File ---")
    try:
        import generate_metrics
        generate_metrics.main()
    except Exception as e:
        print(f"Warning: Failed to run generate_metrics.py: {e}")


if __name__ == "__main__":
    main()
