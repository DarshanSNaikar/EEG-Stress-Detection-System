import glob
import os

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features.extraction import FEATURE_ORDER, build_feature_vector
from preprocessing.edf_loader import load_edf
from preprocessing.pipeline import preprocess_raw
from utils.evaluation import print_evaluation
from utils.segmentation import create_labeled_segments
from utils.windowing import window_data

DATASET_DIR = "dataset"
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "svm_model.pkl")
MODEL_PATH_ALL = os.path.join(MODEL_DIR, "svm_model_all.pkl")
MODEL_PATH_FRONTAL = os.path.join(MODEL_DIR, "svm_model_frontal.pkl")

FRONTAL_CHANNELS = ["EEG Fp1", "EEG Fp2", "EEG F3", "EEG F4"]


def select_channels(raw, frontal_only=False):
    """Select EEG channels from the Raw object for training or prediction."""
    raw_eeg = raw.copy().pick_types(eeg=True, meg=False, stim=False)
    if frontal_only:
        available = [ch for ch in FRONTAL_CHANNELS if ch in raw_eeg.ch_names]
        if len(available) == 0:
            raise ValueError("No frontal EEG channels found in this file.")
        raw_eeg.pick_channels(available)
    return raw_eeg


def balance_sample_indices(y, random_state=42):
    """Return balanced indices by downsampling the majority class."""
    classes, counts = np.unique(y, return_counts=True)
    min_count = int(np.min(counts))
    balanced_indices = []
    rng = np.random.RandomState(random_state)
    for cls in classes:
        cls_indices = np.where(y == cls)[0]
        rng.shuffle(cls_indices)
        balanced_indices.extend(cls_indices[:min_count])
    return np.array(sorted(balanced_indices))


def build_training_dataset(frontal_only=False, debug=False):
    """Create features and labels for all EDF files, with optional channel selection."""
    file_paths = sorted(glob.glob(os.path.join(DATASET_DIR, "stress", "*.edf")))
    if len(file_paths) == 0:
        raise FileNotFoundError(
            f"No EDF files found in '{DATASET_DIR}'. Place EDF files there before training."
        )

    X = []
    y = []
    counts = {0: 0, 1: 0}

    for file_path in file_paths:
        print(f"Loading EDF: {os.path.basename(file_path)}")
        raw = load_edf(file_path)
        raw = preprocess_raw(raw)
        raw = select_channels(raw, frontal_only=frontal_only)

        segments, labels, sfreq = create_labeled_segments(raw)
        if debug:
            print(f"  Channels used: {raw.ch_names}")
            print(f"  Segments: {len(segments)}")
            print(f"  Sampling frequency: {sfreq} Hz")

        for segment, label in zip(segments, labels):
            windows = window_data(segment, sfreq, window_sec=4, overlap=0.5)
            if debug:
                print(f"  Segment label {label} has {len(windows)} windows")
            for window in windows:
                feature_vector = build_feature_vector(window, sfreq)
                X.append(feature_vector)
                y.append(label)
                counts[label] += 1

    X = np.array(X)
    y = np.array(y)
    print(f"Extracted features: {X.shape[0]} windows total")
    print(f"Class balance before adjustment: Relax={counts[0]} Stress={counts[1]}")

    if counts[0] != counts[1]:
        balanced_idx = balance_sample_indices(y)
        X = X[balanced_idx]
        y = y[balanced_idx]
        unique, balanced_counts = np.unique(y, return_counts=True)
        print(f"Balanced classes to equal counts: {dict(zip(unique, balanced_counts))}")

    return X, y


def tune_svm(X, y, cv_splits=5):
    """Tune SVM hyperparameters using GridSearchCV and return the best pipeline."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svc", SVC(probability=True, random_state=42)),
    ])

    param_grid = [
        {"svc__kernel": ["linear"], "svc__C": [0.1, 1, 10]},
        {
            "svc__kernel": ["rbf"],
            "svc__C": [0.1, 1, 10],
            "svc__gamma": ["scale", "auto"],
        },
        {
            "svc__kernel": ["poly"],
            "svc__C": [0.1, 1],
            "svc__gamma": ["scale", "auto"],
            "svc__degree": [2, 3],
        },
    ]

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=42)
    grid = GridSearchCV(
        pipeline,
        param_grid,
        scoring="accuracy",
        cv=cv,
        n_jobs=-1,
        verbose=1,
        refit=True,
    )
    grid.fit(X, y)
    return grid


def evaluate_model(model, X_test, y_test):
    """Evaluate a trained model and print summary metrics."""
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)
    print_evaluation(y_test, y_pred, y_prob)
    return y_pred, y_prob


def run_experiment(frontal_only=False, save_path=None, debug=False):
    """Run a full experiment either with all EEG channels or frontal channels only."""
    mode_name = "frontal" if frontal_only else "all_channels"
    print(f"\n=== Running experiment: {mode_name} ===")

    X, y = build_training_dataset(frontal_only=frontal_only, debug=debug)
    if X.shape[0] == 0:
        raise RuntimeError("No feature windows were generated.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {X_train.shape[0]} samples, test set: {X_test.shape[0]} samples")

    print("Tuning SVM hyperparameters...")
    grid = tune_svm(X_train, y_train)
    print(f"Best hyperparameters: {grid.best_params_}")
    print(f"Best CV accuracy: {grid.best_score_:.3f}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    full_cv_scores = cross_val_score(grid.best_estimator_, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    print(f"Full dataset CV accuracy: {full_cv_scores.mean():.3f} +/- {full_cv_scores.std():.3f}")

    print("Evaluating on held-out test set...")
    evaluate_model(grid.best_estimator_, X_test, y_test)

    if save_path is not None:
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(
            {
                "model": grid.best_estimator_,
                "features": FEATURE_ORDER,
                "feature_count": len(FEATURE_ORDER),
                "model_version": "1.0",
            },
            save_path,
        )
        print(f"Saved model to {save_path}")

    return {
        "mode": mode_name,
        "best_params": grid.best_params_,
        "cv_accuracy_mean": float(full_cv_scores.mean()),
        "cv_accuracy_std": float(full_cv_scores.std()),
        "test_samples": int(X_test.shape[0]),
    }


def train_and_save_models():
    """Run both all-channel and frontal-channel experiments and save the best model."""
    all_result = run_experiment(frontal_only=False, save_path=MODEL_PATH_ALL)
    frontal_result = run_experiment(frontal_only=True, save_path=MODEL_PATH_FRONTAL)

    best_result = all_result if all_result["cv_accuracy_mean"] >= frontal_result["cv_accuracy_mean"] else frontal_result
    best_path = MODEL_PATH_ALL if best_result["mode"] == "all_channels" else MODEL_PATH_FRONTAL
    if os.path.exists(best_path):
        best_data = joblib.load(best_path)
        os.makedirs(MODEL_DIR, exist_ok=True)
        joblib.dump(
            {
                "model": best_data["model"],
                "features": best_data.get("features", FEATURE_ORDER),
                "feature_count": best_data.get("feature_count", len(FEATURE_ORDER)),
                "model_version": best_data.get("model_version", "1.0"),
            },
            MODEL_PATH,
        )
        print(f"Best model selected ({best_result['mode']}) and saved to {MODEL_PATH}")


if __name__ == "__main__":
    train_and_save_models()
