# EEG Stress Detection Web App

This Flask app provides a browser interface for live EEG emotion monitoring and offline EDF stress detection.

## Features

- Upload an EDF file
- Live Relax / Stress / Happy / Sad display from `current_prediction.txt`
- Run EEG preprocessing and SVM prediction
- Display emotion result and confidence
- Show EEG waveform plot and alpha/beta power plot
- Summary of per-emotion window percentages

## Installation

1. Activate your Python environment:

```bash
cd d:\EEG_PROJECT
venv\Scripts\activate
```

2. Install the web dependencies:

```bash
pip install -r web_app/requirements.txt
```

## Run live monitoring

Start EEG Studio and enable LSL streaming first.

Terminal 1:

```bash
python realtime.py
```

Terminal 2:

```bash
python web_app/app.py
```

Open your browser at:

```
http://127.0.0.1:5000
```

## Notes

- The app prefers `models/deap_fast_svm.pkl`, then `models/model.pkl`, and falls back to `models/svm_model.pkl`.
- `realtime.py` writes the newest live state to `current_prediction.txt`.
- Uploaded EDF files are saved to `web_app/uploads/`.
- Plot images are generated in `web_app/static/plots/`.
