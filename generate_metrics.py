"""Generate and save model evaluation metrics for SVM and XGBoost.

This script loads the SVM and XGBoost trained models, reconstructs their evaluation
test splits from their respective datasets, computes accuracy, precision, recall, F1,
and the confusion matrix, and writes the results to models/metrics.json.
"""

import json
import os
import sys
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
import joblib

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from features.extraction import FAST_FEATURE_ORDER, XGB_FEATURE_ORDER
from train_xgboost import build_dataset as build_xgb_dataset, balance_classes as balance_xgb_classes
from train_deap_fast_svm import build_dataset as build_svm_dataset, balance_classes as balance_svm_classes

SVM_MODEL_PATH = os.path.join(ROOT_DIR, "models", "deap_fast_svm.pkl")
XGB_MODEL_PATH = os.path.join(ROOT_DIR, "models", "xgboost_emotion_model.pkl")
OUTPUT_METRICS_PATH = os.path.join(ROOT_DIR, "models", "metrics.json")

TARGET_EMOTIONS = ["Relax", "Stress", "Happy", "Sad"]
LABEL_TO_ID = {label: index for index, label in enumerate(TARGET_EMOTIONS)}

def evaluate_svm():
    print("Evaluating SVM Model...")
    payload = joblib.load(SVM_MODEL_PATH)
    model = payload["model"]
    data_dir = payload.get("source_dataset", os.path.join("dataset", "stress", "kaggle_dataset"))
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(ROOT_DIR, data_dir)
        if not os.path.exists(data_dir):
            data_dir = os.path.join(ROOT_DIR, "dataset", "stress", "kaggle_dataset")
            
    max_subjects = payload.get("subjects_used", 10)
    threshold = payload.get("valence_arousal_threshold", 5.0)
    window_sec = payload.get("window_seconds", 4.0)
    overlap = payload.get("overlap", 0.5)

    X, y_text, _, _ = build_svm_dataset(data_dir, max_subjects, threshold, window_sec, overlap)
    X, y_text = balance_svm_classes(X, y_text, random_state=42)
    y = np.asarray([LABEL_TO_ID[label] for label in y_text], dtype=int)
    
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    
    class_prec, class_rec, class_f1, _ = precision_recall_fscore_support(y_test, y_pred, labels=range(4), zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=range(4))
    
    class_metrics = {}
    for i, emotion in enumerate(TARGET_EMOTIONS):
        class_metrics[emotion] = {
            "precision": float(class_prec[i]),
            "recall": float(class_rec[i]),
            "f1": float(class_f1[i])
        }
        
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "class_metrics": class_metrics
    }

def evaluate_xgb():
    print("Evaluating XGBoost Model...")
    payload = joblib.load(XGB_MODEL_PATH)
    model = payload["model"]
    data_dir = payload.get("source_dataset", os.path.join("dataset", "stress", "final_dataset", "deap-dataset", "data_preprocessed_python"))
    if not os.path.isabs(data_dir):
        data_dir = os.path.join(ROOT_DIR, data_dir)
        if not os.path.exists(data_dir):
            data_dir = os.path.join(ROOT_DIR, "dataset", "stress", "final_dataset", "deap-dataset", "data_preprocessed_python")
            
    max_subjects = payload.get("subjects_used", 10)
    threshold = payload.get("valence_arousal_threshold", 5.0)
    window_sec = payload.get("window_seconds", 4.0)
    overlap = payload.get("overlap", 0.5)

    X, y_text, _, _ = build_xgb_dataset(data_dir, max_subjects, threshold, window_sec, overlap)
    X, y_text = balance_xgb_classes(X, y_text, random_state=42)
    y = np.asarray([LABEL_TO_ID[label] for label in y_text], dtype=int)
    
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    
    class_prec, class_rec, class_f1, _ = precision_recall_fscore_support(y_test, y_pred, labels=range(4), zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=range(4))
    
    class_metrics = {}
    for i, emotion in enumerate(TARGET_EMOTIONS):
        class_metrics[emotion] = {
            "precision": float(class_prec[i]),
            "recall": float(class_rec[i]),
            "f1": float(class_f1[i])
        }
        
    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "confusion_matrix": cm.tolist(),
        "class_metrics": class_metrics
    }

def main():
    svm_metrics = evaluate_svm()
    xgb_metrics = evaluate_xgb()
    
    metrics = {
        "svm": svm_metrics,
        "xgboost": xgb_metrics
    }
    
    with open(OUTPUT_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
        
    print(f"Metrics saved successfully to: {OUTPUT_METRICS_PATH}")

if __name__ == "__main__":
    main()
