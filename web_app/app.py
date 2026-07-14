import csv
import json
import math
import os
import sys
import time
from collections import Counter
from datetime import datetime

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for
from werkzeug.utils import secure_filename

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WEBAPP_DIR = os.path.abspath(os.path.dirname(__file__))
for path in (WEBAPP_DIR, ROOT_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

from prediction_service import UPLOAD_FOLDER, allowed_file, process_uploaded_file, save_upload_file

app = Flask(__name__, template_folder="templates", static_folder="static")
app.secret_key = "supersecretkey"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

PREDICTION_FILE = os.path.join(ROOT_DIR, "current_prediction.txt")
UPLOADED_PREDICTION_FILE = os.path.join(ROOT_DIR, "uploaded_prediction.json")
DEBUG_FILE = os.path.join(ROOT_DIR, "realtime_debug.csv")
DEAP_FAST_MODEL_PATH = os.path.join(ROOT_DIR, "models", "deap_fast_svm.pkl")
PRIMARY_MODEL_PATH = os.path.join(ROOT_DIR, "models", "model.pkl")
LEGACY_MODEL_PATH = os.path.join(ROOT_DIR, "models", "svm_model.pkl")

EMOTIONS = ("Relax", "Stress", "Happy", "Sad")
DASHBOARD_START = datetime.now()
DASHBOARD_HISTORY = []
DASHBOARD_LOGS = []
LAST_HISTORY_KEY = None

FALLBACK_BANDS = {
    "Relax": {"delta": 8.0, "theta": 12.0, "alpha": 45.0, "beta": 10.0, "gamma": 5.0},
    "Stress": {"delta": 6.0, "theta": 10.0, "alpha": 12.0, "beta": 48.0, "gamma": 18.0},
    "Happy": {"delta": 7.0, "theta": 15.0, "alpha": 30.0, "beta": 25.0, "gamma": 15.0},
    "Sad": {"delta": 20.0, "theta": 25.0, "alpha": 18.0, "beta": 12.0, "gamma": 6.0},
}


def read_current_prediction():
    """Read the latest live prediction written by realtime.py."""
    default_prediction = {
        "status": "Waiting",
        "emotion": "Waiting",
        "confidence": None,
        "relax_confidence": None,
        "stress_confidence": None,
        "raw_emotion": None,
        "channels": [],
        "timestamp": "Not available",
        "message": "Start realtime.py to begin live EEG prediction.",
    }

    if not os.path.exists(PREDICTION_FILE):
        uploaded = read_uploaded_prediction()
        return {**default_prediction, **uploaded} if uploaded else default_prediction

    try:
        with open(PREDICTION_FILE, "r", encoding="utf-8") as file:
            prediction = json.load(file)
    except (OSError, json.JSONDecodeError):
        uploaded = read_uploaded_prediction()
        if uploaded:
            return {**default_prediction, **uploaded}
        return {
            **default_prediction,
            "status": "Reading",
            "message": "Prediction file is being updated. Refreshing shortly.",
        }

    merged_prediction = {**default_prediction, **prediction}
    if merged_prediction.get("status", "").lower() not in {"connected", "upload"}:
        uploaded = read_uploaded_prediction()
        return {**default_prediction, **uploaded} if uploaded else merged_prediction

    return merged_prediction


def to_float(value, default=0.0):
    try:
        if value in (None, ""):
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def percent_to_fraction(value):
    number = to_float(value)
    if number > 1.0:
        number /= 100.0
    return max(0.0, min(1.0, number))


def normalize_emotion(value):
    text = str(value or "Waiting").strip()
    for emotion in EMOTIONS:
        if text.lower() == emotion.lower():
            return emotion
    if text.lower() == "uncertain":
        return "Uncertain"
    return "Waiting"


def read_latest_debug_features():
    """Read the newest feature row written by realtime.py, if present."""
    if not os.path.exists(DEBUG_FILE):
        return {}

    latest = {}
    try:
        with open(DEBUG_FILE, "r", newline="", encoding="utf-8") as file:
            rows = (row for row in file if row.strip())
            for row in csv.DictReader(rows):
                if row.get("timestamp") and row.get("timestamp") != "timestamp":
                    latest = row
    except (OSError, csv.Error):
        return {}

    return latest


def read_uploaded_prediction():
    if not os.path.exists(UPLOADED_PREDICTION_FILE):
        return {}

    try:
        with open(UPLOADED_PREDICTION_FILE, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}


def write_json_file(path, payload):
    temp_path = f"{path}.tmp"
    text = json.dumps(payload)

    for attempt in range(5):
        try:
            with open(temp_path, "w", encoding="utf-8") as file:
                file.write(text)
            os.replace(temp_path, path)
            return
        except PermissionError:
            time.sleep(0.1 * (attempt + 1))

    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def save_uploaded_prediction(result):
    if not result:
        return

    status_payload = {
        "status": "Upload",
        "emotion": result.get("label", "Waiting"),
        "confidence": result.get("confidence", 0.0),
        "probabilities": result.get("probabilities", {}),
        "channels": [],
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "message": "Uploaded EDF prediction complete.",
        "stream_name": "Uploaded EDF",
        "sampling_rate": "N/A",
        "buffer_status": "Offline",
        "features": result.get("features", {}),
        "svm": {
            "emotion": result.get("label", "Waiting"),
            "confidence": result.get("confidence", 0.0),
            "confidences": result.get("probabilities", {}),
            "stress_level": result.get("stress_percent", 0.0),
        },
        "xgboost": {
            "emotion": result.get("label", "Waiting"),
            "confidence": result.get("confidence", 0.0),
            "confidences": result.get("probabilities", {}),
            "stress_level": result.get("stress_percent", 0.0),
        },
        "fused": {
            "emotion": result.get("label", "Waiting"),
            "confidence": result.get("confidence", 0.0),
            "confidences": result.get("probabilities", {}),
            "stress_level": result.get("stress_percent", 0.0),
        },
    }

    write_json_file(UPLOADED_PREDICTION_FILE, status_payload)
    write_json_file(PREDICTION_FILE, status_payload)


def build_confidences(prediction):
    probabilities = prediction.get("probabilities") or {}
    confidences = {}
    for emotion in EMOTIONS:
        value = probabilities.get(emotion)
        if value is None and emotion == "Relax":
            value = prediction.get("relax_confidence")
        if value is None and emotion == "Stress":
            value = prediction.get("stress_confidence")
        confidences[emotion] = percent_to_fraction(value)

    current_emotion = normalize_emotion(prediction.get("emotion"))
    confidence = percent_to_fraction(prediction.get("confidence"))
    if current_emotion in EMOTIONS and confidence > confidences[current_emotion]:
        confidences[current_emotion] = confidence

    return confidences


def build_scientific_evidence(features, xgb_emotion):
    if not features:
        return {
            "dominant_band": "Alpha",
            "reason": "Waiting for EEG features to be extracted.",
            "metrics": []
        }
    
    alpha = float(features.get("alpha_power", 0.0))
    beta = float(features.get("beta_power", 0.0))
    theta = float(features.get("theta_power", 0.0))
    rel_alpha = float(features.get("relative_alpha", 0.0))
    rel_beta = float(features.get("relative_beta", 0.0))
    theta_beta = float(features.get("theta_beta_ratio", 0.0))
    alpha_beta = float(features.get("alpha_beta_ratio", 0.0))
    
    dominant_band = "Alpha"
    if beta > alpha and beta > theta:
        dominant_band = "Beta"
    elif theta > alpha and theta > beta:
        dominant_band = "Theta"
        
    metrics = [
        {
            "name": "Alpha Suppression",
            "value": f"{rel_alpha * 100:.1f}%",
            "status": "Active" if rel_alpha < 0.22 else "Normal",
            "description": "Lower relative alpha indicates reduced cortical idling (cognitive arousal)."
        },
        {
            "name": "Beta Elevation",
            "value": f"{rel_beta * 100:.1f}%",
            "status": "Elevated" if rel_beta > 0.38 else "Normal",
            "description": "High relative beta corresponds to active thinking, stress, or high cognitive load."
        },
        {
            "name": "Theta/Beta Ratio",
            "value": f"{theta_beta:.3f}",
            "status": "Elevated" if theta_beta > 1.4 else "Normal",
            "description": "Ratio of theta/beta is heavily correlated with emotional stress."
        },
        {
            "name": "Relative Beta Power",
            "value": f"{rel_beta * 100:.1f}%",
            "status": "High" if rel_beta > 0.35 else "Normal",
            "description": "Proportion of beta power in the signal associated with stress levels."
        }
    ]
    
    if xgb_emotion == "Stress":
        reason = (
            "Cognitive stress detected. High frontal beta activity and an elevated Theta/Beta ratio "
            "indicate intense neurological work and stress response."
        )
    elif xgb_emotion == "Relax":
        reason = (
            "Calm state detected. Alpha power is prominent, with lower relative beta and standard "
            "Theta/Beta ratio, indicating relaxed cortical state."
        )
    elif xgb_emotion == "Happy":
        reason = (
            "Positive emotional state detected. Harmonious frontal alpha/beta activation "
            "characterizes valence elevation."
        )
    elif xgb_emotion == "Sad":
        reason = (
            "Low arousal emotional state detected. Slow wave activity (theta/delta) is relatively higher "
            "with subdued alpha and beta power."
        )
    else:
        reason = "EEG features are within nominal baseline thresholds."
        
    return {
        "dominant_band": dominant_band,
        "reason": reason,
        "metrics": metrics
    }


def build_band_power(prediction):
    features = prediction.get("features")
    if not features:
        return FALLBACK_BANDS["Relax"]

    theta = scale_power(features.get("theta_power"))
    alpha = scale_power(features.get("alpha_power"))
    beta = scale_power(features.get("beta_power"))
    delta = scale_power(features.get("delta_power"))

    return {
        "delta": delta or round(max(2.0, theta * 0.65), 1),
        "theta": theta,
        "alpha": alpha,
        "beta": beta,
        "gamma": round(max(1.5, beta * 0.45), 1),
    }


def build_ratios(bands, debug_features):
    theta_beta = to_float(debug_features.get("theta_beta_ratio"))
    alpha_beta = to_float(debug_features.get("alpha_beta_ratio"))
    beta = max(bands.get("beta", 0.0), 0.1)

    if theta_beta == 0.0:
        theta_beta = bands.get("theta", 0.0) / beta
    if alpha_beta == 0.0:
        alpha_beta = bands.get("alpha", 0.0) / beta

    return {
        "theta_beta": f"{theta_beta:.2f}",
        "alpha_beta": f"{alpha_beta:.2f}",
    }


def build_xai(emotion, bands, ratios, stress_level):
    dominant_band = max(bands, key=bands.get).title()
    if emotion == "Stress":
        reason = (
            "Stress is favored because beta activity and stress probability are elevated "
            "relative to the relaxed baseline."
        )
    elif emotion == "Relax":
        reason = (
            "Relax is favored because alpha activity is stronger while the stress "
            "confidence remains lower."
        )
    elif emotion == "Uncertain":
        reason = "The model confidence is low, so the current state is marked uncertain."
    else:
        reason = "Waiting for realtime.py to publish a live EEG prediction."

    total_power = sum(bands.values()) or 1.0
    features = [
        {
            "name": "Alpha Power",
            "value": f"{bands.get('alpha', 0.0):.1f}",
            "contribution": round(bands.get("alpha", 0.0) / total_power * 100),
        },
        {
            "name": "Beta Power",
            "value": f"{bands.get('beta', 0.0):.1f}",
            "contribution": round(bands.get("beta", 0.0) / total_power * 100),
        },
        {
            "name": "Theta/Beta Ratio",
            "value": ratios["theta_beta"],
            "contribution": min(100, round(abs(to_float(ratios["theta_beta"]) - 1.0) * 24)),
        },
        {
            "name": "Alpha/Beta Ratio",
            "value": ratios["alpha_beta"],
            "contribution": min(100, round(abs(to_float(ratios["alpha_beta"]) - 1.0) * 20)),
        },
        {
            "name": "Stress Meter",
            "value": f"{stress_level:.0f}%",
            "contribution": round(stress_level),
        },
    ]
    features.sort(key=lambda item: item["contribution"], reverse=True)
    return {
        "dominant_band": dominant_band,
        "reason": reason,
        "features": features[:5],
    }


def build_waveform(channel_count, stress_level):
    channels = min(max(channel_count or 14, 4), 14)
    samples = 64
    phase = time.time()
    amplitude = 18.0 + (stress_level * 0.18)
    waveform = []

    for channel in range(channels):
        row = []
        channel_phase = phase + channel * 0.7
        for index in range(samples):
            value = (
                math.sin(channel_phase + index * 0.18) * amplitude
                + math.sin(channel_phase * 0.45 + index * 0.045) * 8.0
            )
            row.append(round(value, 2))
        waveform.append(row)

    return waveform


def add_dashboard_log(log_type, message):
    if not message:
        return
    if DASHBOARD_LOGS and DASHBOARD_LOGS[0]["message"] == message:
        return
    DASHBOARD_LOGS.insert(0, {
        "type": log_type,
        "message": message,
        "timestamp": datetime.now().strftime("%H:%M:%S"),
    })
    del DASHBOARD_LOGS[30:]


def update_dashboard_history(prediction, emotion, confidence):
    global LAST_HISTORY_KEY

    status = str(prediction.get("status") or "Waiting")
    message = prediction.get("message") or status
    log_type = "success" if status.lower() == "connected" else "warning"
    if status.lower() in {"error", "disconnected", "stopped"}:
        log_type = "error"
    add_dashboard_log(log_type, message)

    if emotion not in EMOTIONS:
        return

    timestamp = prediction.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    history_key = (timestamp, emotion, round(confidence, 3))
    if history_key == LAST_HISTORY_KEY:
        return

    LAST_HISTORY_KEY = history_key
    DASHBOARD_HISTORY.insert(0, {
        "emotion": emotion,
        "confidence": confidence,
        "timestamp": timestamp,
    })
    del DASHBOARD_HISTORY[50:]


def build_dashboard_stats():
    total = len(DASHBOARD_HISTORY)
    if not total:
        return {
            "total": 0,
            "dominant": "--",
            "uptime": "00:00",
            "avg_confidence": 0,
            "distribution": {emotion: 0 for emotion in EMOTIONS},
        }

    counts = Counter(item["emotion"] for item in DASHBOARD_HISTORY)
    dominant = counts.most_common(1)[0][0]
    avg_confidence = round(
        sum(item["confidence"] for item in DASHBOARD_HISTORY) / total * 100
    )
    uptime_seconds = int((datetime.now() - DASHBOARD_START).total_seconds())
    minutes, seconds = divmod(uptime_seconds, 60)

    return {
        "total": total,
        "dominant": dominant,
        "uptime": f"{minutes:02d}:{seconds:02d}",
        "avg_confidence": avg_confidence,
        "distribution": {
            emotion: round(counts.get(emotion, 0) / total * 100)
            for emotion in EMOTIONS
        },
    }


def build_dashboard_status():
    prediction = read_current_prediction()
    
    # 1. SVM Prediction Parsing
    svm_data = prediction.get("svm", {})
    svm_emotion = normalize_emotion(svm_data.get("emotion"))
    svm_prob_map = svm_data.get("probabilities") or {}
    svm_confidences = {emo: percent_to_fraction(svm_prob_map.get(emo)) for emo in EMOTIONS}
    svm_confidence = percent_to_fraction(svm_data.get("confidence", 0.0))
    if svm_emotion in EMOTIONS:
        svm_confidence = max(svm_confidence, svm_confidences.get(svm_emotion, 0.0))
        
    svm_stress_level = round(svm_confidences.get("Stress", 0.0) * 100, 1)
    if svm_emotion == "Stress":
        svm_stress_level = max(svm_stress_level, round(svm_confidence * 100, 1))

    # 2. XGBoost Prediction Parsing
    xgb_data = prediction.get("xgboost", {})
    xgb_emotion = normalize_emotion(xgb_data.get("emotion"))
    xgb_prob_map = xgb_data.get("probabilities") or {}
    xgb_confidences = {emo: percent_to_fraction(xgb_prob_map.get(emo)) for emo in EMOTIONS}
    xgb_confidence = percent_to_fraction(xgb_data.get("confidence", 0.0))
    if xgb_emotion in EMOTIONS:
        xgb_confidence = max(xgb_confidence, xgb_confidences.get(xgb_emotion, 0.0))
        
    xgb_stress_level = round(xgb_confidences.get("Stress", 0.0) * 100, 1)
    if xgb_emotion == "Stress":
        xgb_stress_level = max(xgb_stress_level, round(xgb_confidence * 100, 1))

    # 3. Fused Consensus Prediction Parsing
    fused_data = prediction.get("fused", {})
    fused_emotion = normalize_emotion(fused_data.get("emotion"))
    fused_prob_map = fused_data.get("probabilities") or {}
    fused_confidences = {emo: percent_to_fraction(fused_prob_map.get(emo)) for emo in EMOTIONS}
    fused_confidence = percent_to_fraction(fused_data.get("confidence", 0.0))
    if fused_emotion in EMOTIONS:
        fused_confidence = max(fused_confidence, fused_confidences.get(fused_emotion, 0.0))

    fused_stress_level = round(fused_confidences.get("Stress", 0.0) * 100, 1)
    if fused_emotion == "Stress":
        fused_stress_level = max(fused_stress_level, round(fused_confidence * 100, 1))

    # Determine stress level based on fused consensus
    stress_level = fused_stress_level
    if stress_level < 33:
        stress_label = "Low"
    elif stress_level < 66:
        stress_label = "Medium"
    else:
        stress_label = "High"

    features = prediction.get("features", {})
    bands = build_band_power(prediction)
    ratios = build_ratios(bands, read_latest_debug_features())
    
    channels = prediction.get("channels") or []
    channel_count = len(channels)
    status_lower = str(prediction.get("status") or "").lower()
    connected = status_lower in {"connected", "upload"}
    buffer_status = prediction.get("buffer_status") or ("OK" if connected else prediction.get("status", "Waiting"))

    # Update dashboard history with unified fused prediction
    update_dashboard_history(prediction, fused_emotion, fused_confidence)
    stats = build_dashboard_stats()

    # Check for BOTH models
    XGB_MODEL_PATH = os.path.join(ROOT_DIR, "models", "xgboost_emotion_model.pkl")
    model_loaded = (
        os.path.exists(DEAP_FAST_MODEL_PATH)
        and os.path.exists(XGB_MODEL_PATH)
    )

    return {
        "connected": connected,
        "current_emotion": fused_emotion, # Backward compatible (uses fused)
        "confidence": fused_confidence,   # Backward compatible (uses fused)
        "confidences": fused_confidences, # Backward compatible (uses fused)
        "last_updated": prediction.get("timestamp") or "Not available",
        "stream_info": {
            "stream_name": prediction.get("stream_name", "LSL EEG Stream"),
            "sampling_rate": prediction.get("sampling_rate", 256),
            "active_channels": channel_count or "--",
            "buffer_status": buffer_status,
        },
        "history": DASHBOARD_HISTORY[:20],
        "logs": DASHBOARD_LOGS[:20],
        "model_loaded": model_loaded,
        "eeg_data": build_waveform(channel_count, stress_level),
        "band_power": bands,
        "ratios": ratios,
        "stress_level": stress_level,
        "stress_label": stress_label,
        
        # Dual Model Data specifically for dashboard side-by-side rendering
        "svm": {
            "emotion": svm_emotion,
            "confidence": svm_confidence,
            "confidences": svm_confidences,
            "stress_level": svm_stress_level,
        },
        "xgboost": {
            "emotion": xgb_emotion,
            "confidence": xgb_confidence,
            "confidences": xgb_confidences,
            "stress_level": xgb_stress_level,
        },
        "fused": {
            "emotion": fused_emotion,
            "confidence": fused_confidence,
            "confidences": fused_confidences,
            "stress_level": fused_stress_level,
        },
        
        # Scientific EEG evidence panel
        "evidence": build_scientific_evidence(features, fused_emotion),
        
        "xai": build_xai(fused_emotion, bands, ratios, stress_level),
        "stats": stats,
        "server_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }



@app.route("/")
def index():
    prediction = read_current_prediction()
    return render_template("index.html", prediction=prediction)


@app.route("/api/prediction")
def api_prediction():
    return jsonify(read_current_prediction())


@app.route("/api/status")
def api_status():
    return jsonify(build_dashboard_status())


@app.route("/api/metrics")
def api_metrics():
    metrics_file = os.path.join(ROOT_DIR, "models", "metrics.json")
    if os.path.exists(metrics_file):
        try:
            with open(metrics_file, "r", encoding="utf-8") as f:
                return jsonify(json.load(f))
        except Exception as e:
            return jsonify({"error": f"Failed to load metrics: {e}"}), 500
    return jsonify({"error": "Metrics file not found"}), 404



@app.route("/upload", methods=["GET", "POST"])
def upload():
    if request.method == "POST":
        if "edf_file" not in request.files:
            flash("No file part in the request.", "error")
            return redirect(request.url)

        file = request.files["edf_file"]
        if file.filename == "":
            flash("No file selected.", "error")
            return redirect(request.url)

        if file and allowed_file(file.filename):
            saved_path = save_upload_file(file)
            try:
                result = process_uploaded_file(saved_path)
                save_uploaded_prediction(result)
                flash("EDF prediction loaded into the dashboard.", "success")
                return redirect(url_for("index"))
            except Exception as exc:
                flash(f"Prediction error: {exc}", "error")
                return redirect(request.url)
        else:
            flash("Only EDF files are allowed.", "error")
            return redirect(request.url)

    return render_template("upload.html")


@app.errorhandler(500)
def internal_error(error):
    return render_template("error.html", message=str(error)), 500


@app.errorhandler(404)
def not_found(error):
    return render_template("error.html", message="Page not found."), 404


if __name__ == "__main__":
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "5000"))
    app.run(debug=False, host=host, port=port)
