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
from xgboost import XGBClassifier

from features.extraction import XGB_FEATURE_ORDER, build_xgb_feature_vector
from utils.windowing import window_data

DEFAULT_DATA_DIR = os.path.join(
    "dataset",
    "stress",
    "final_dataset",
    "deap-dataset",
    "data_preprocessed_python",
)
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "xgboost_emotion_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "xgboost_scaler.pkl")

DEAP_SFREQ = 128.0
VALENCE_INDEX = 0
AROUSAL_INDEX = 1
DEFAULT_THRESHOLD = 5.0
DEFAULT_MAX_SUBJECTS = 10

TARGET_EMOTIONS = ["Relax", "Stress", "Happy", "Sad"]
LABEL_TO_ID = {label: index for index, label in enumerate(TARGET_EMOTIONS)}

# DEAP preprocessed .dat files use this standard 32 EEG channel order.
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
    """Map valence/arousal to emotions based on standard quadrant split.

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


from train_aligned_models import build_dataset, balance_classes



def train_model(X_train, y_train, cv_splits):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("xgb", XGBClassifier(
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1
        )),
    ])

    # Lightweight hyperparameter grid to keep training quick but optimized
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
    return grid


def print_probability_summary(model, X_test, y_test):
    probabilities = model.predict_proba(X_test)
    class_order = list(model.classes_)

    print("\nAverage prediction probabilities by true class:")
    for label_id, emotion in enumerate(TARGET_EMOTIONS):
        mask = y_test == label_id
        if not np.any(mask):
            continue
        averages = probabilities[mask].mean(axis=0)
        formatted = {
            TARGET_EMOTIONS[int(class_id)]: round(float(averages[index]), 3)
            for index, class_id in enumerate(class_order)
        }
        print(f"  {emotion}: {formatted}")

    print("\nFirst 8 test prediction probabilities:")
    for index in range(min(8, len(X_test))):
        formatted = {
            TARGET_EMOTIONS[int(class_id)]: round(float(probabilities[index, col]), 3)
            for col, class_id in enumerate(class_order)
        }
        print(f"  sample {index + 1}: true={TARGET_EMOTIONS[int(y_test[index])]} probs={formatted}")


def print_feature_importance(best_estimator):
    """Retrieve and rank the feature importances from XGBoost classifier."""
    xgb_model = best_estimator.named_steps["xgb"]
    importances = xgb_model.feature_importances_
    
    # Sort from highest to lowest importance
    indices = np.argsort(importances)[::-1]
    
    print("\n=== XGBoost Feature Importance Ranking ===")
    for rank, idx in enumerate(indices):
        feature_name = XGB_FEATURE_ORDER[idx]
        score = importances[idx]
        print(f"  {rank + 1:2d}. {feature_name:<20} : {score:.4f}")
    print("==========================================\n")


def save_model(grid, args, balanced_counts, accuracy):
    os.makedirs(MODEL_DIR, exist_ok=True)
    best_model = grid.best_estimator_
    scaler = best_model.named_steps["scaler"]

    payload = {
        "model": best_model,
        "scaler": scaler,
        "labels": TARGET_EMOTIONS,
        "label_to_id": LABEL_TO_ID,
        "features": XGB_FEATURE_ORDER,
        "feature_count": len(XGB_FEATURE_ORDER),
        "channel_names": FRONTAL_CHANNELS,
        "channel_indices": select_frontal_indices(),
        "sfreq": DEAP_SFREQ,
        "window_seconds": args.window_sec,
        "overlap": args.overlap,
        "valence_arousal_threshold": args.threshold,
        "threshold_policy": "high side includes equality: valence >= threshold, arousal >= threshold",
        "class_counts": dict(balanced_counts),
        "best_params": grid.best_params_,
        "best_cv_score": float(grid.best_score_),
        "test_accuracy": float(accuracy),
        "source_dataset": args.data_dir,
        "subjects_used": int(args.max_subjects),
        "model_version": "deap_xgboost_frontal_stress_v1",
    }

    joblib.dump(payload, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    print(f"\nSaved XGBoost model payload to: {MODEL_PATH}")
    print(f"Saved XGBoost scaler to: {SCALER_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Frontal-channel DEAP XGBoost emotion & stress training.")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Folder containing DEAP s01.dat files.")
    parser.add_argument("--max-subjects", type=int, default=DEFAULT_MAX_SUBJECTS, help="Use first N subjects.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Valence/arousal threshold.")
    parser.add_argument("--window-sec", type=float, default=4.0, help="Window size in seconds.")
    parser.add_argument("--overlap", type=float, default=0.5, help="Window overlap fraction.")
    parser.add_argument("--cv", type=int, default=3, help="Small StratifiedKFold split count.")
    parser.add_argument("--random-state", type=int, default=42, help="Reproducibility seed.")
    args = parser.parse_args()

    # Re-verify path exists
    if not os.path.exists(args.data_dir):
        # Fallback to absolute workspace path if running relative to working directory in windows environment
        abs_data_dir = os.path.abspath(args.data_dir)
        if os.path.exists(abs_data_dir):
            args.data_dir = abs_data_dir
        else:
            # Let's also check absolute path with d:\eeg 2
            local_fallback = r"D:\eeg 2\dataset\stress\final_dataset\deap-dataset\data_preprocessed_python"
            if os.path.exists(local_fallback):
                args.data_dir = local_fallback

    X, y_text, _trial_counts, _window_counts = build_dataset(
        args.data_dir,
        args.max_subjects,
        args.threshold,
        args.window_sec,
        args.overlap,
    )

    print("\nBalancing classes equally to eliminate Relax prediction bias...")
    X, y_text = balance_classes(X, y_text, args.random_state)
    balanced_counts = Counter(y_text)
    print(f"Balanced class distribution: {dict(balanced_counts)}")

    y = np.asarray([LABEL_TO_ID[label] for label in y_text], dtype=int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=args.random_state,
        stratify=y,
    )
    print(f"Training samples: {X_train.shape[0]}, test samples: {X_test.shape[0]}")
    print(f"Feature count: {X_train.shape[1]} ({XGB_FEATURE_ORDER})")

    print("\nStarting XGBoost pipeline hyperparameter tuning (GridSearchCV)...")
    grid = train_model(X_train, y_train, args.cv)
    print(f"\nBest parameters: {grid.best_params_}")
    print(f"Best CV macro F1-score: {grid.best_score_:.4f}")

    best_estimator = grid.best_estimator_
    y_pred = best_estimator.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred, labels=list(range(len(TARGET_EMOTIONS))))
    report = classification_report(
        y_test,
        y_pred,
        labels=list(range(len(TARGET_EMOTIONS))),
        target_names=TARGET_EMOTIONS,
        zero_division=0,
    )
    prediction_counts = Counter(TARGET_EMOTIONS[int(label)] for label in y_pred)

    print("\n=== Model Performance ===")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nConfusion Matrix:")
    print(matrix)
    print("\nClassification Report:")
    print(report)
    print(f"Per-emotion prediction counts on test set: {dict(prediction_counts)}")
    
    print_probability_summary(best_estimator, X_test, y_test)
    print_feature_importance(best_estimator)

    save_model(grid, args, balanced_counts, accuracy)


if __name__ == "__main__":
    main()
