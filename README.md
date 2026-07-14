# EEG Stress Detection Prototype

This project implements a complete offline EEG stress detection pipeline in Python. It is designed as an academic prototype with a modular structure for:

- EDF loading and inspection
- EEG preprocessing (bandpass + notch)
- Relax / stress segmentation
- Windowing with 4-second windows and 50% overlap
- EEG feature extraction using Welch PSD
- SVM training and offline prediction
- Real-time LSL prediction using the trained DEAP emotion model
- A simple Tkinter desktop UI

## Project Structure

```
EEG_PROJECT/
├── dataset/
├── models/
├── preprocessing/
├── features/
├── ui/
├── utils/
├── train.py
├── predict.py
├── main_ui.py
├── requirements.txt
├── README.md
```

## Installation

1. Create a Python virtual environment:

```bash
python -m venv venv
```

2. Activate the environment:

- Windows:
  ```bash
  venv\Scripts\activate
  ```

3. Install dependencies:

```bash
pip install -r requirements.txt
```

> `tkinter` is included with standard Python installations on most platforms.

## Usage

1. Inspect an EDF file:
   ```bash
   python inspect_edf.py dataset/stress/s01.edf
   ```

2. Run training and channel comparison:
   ```bash
   python train.py
   ```
   This performs both all-channel and frontal-channel experiments, saves:
   - `models/svm_model_all.pkl`
   - `models/svm_model_frontal.pkl`
   - `models/svm_model.pkl` (best selected model)

   To train the frontal-channel four-emotion CSV model:
   ```bash
   python train_csv_emotion_svm.py
   ```
   The CSV trainer expects labeled subfolders such as `Relax`, `Stress`,
   `Happy`, and `Sad` under `dataset/csv_dataset` or
   `dataset/stress/csv_dataset`.

   To train the lightweight DEAP four-emotion model:
   ```bash
   python train_deap_fast_svm.py
   ```
   This uses the first 10 DEAP subjects, frontal channels only, and saves
   `models/deap_fast_svm.pkl` plus `models/deap_scaler.pkl`.

3. Test the LSL stream:
   ```bash
   python test_lsl.py
   ```
   Add `--continuous` to keep printing samples until stopped.

4. Run real-time prediction:
   ```bash
   python realtime.py
   ```
   The live process writes the latest state to `current_prediction.txt` for
   the web dashboard.

5. Run single-file prediction:
   ```bash
   python predict.py dataset/stress/s01.edf
   ```

6. Run batch prediction on all files:
   ```bash
   python batch_predict.py
   ```
   Results saved to `batch_predictions.csv`

7. Generate feature visualization plots:
   ```bash
   python feature_visualization.py
   ```
   Plots are saved to the `visualizations/` folder.

8. Launch the Tkinter UI:
   ```bash
   python main_ui.py
   ```
   - Select EDF file
   - Start prediction
   - View results and plot EEG channel

9. Launch the new web app:
   ```bash
   pip install -r web_app/requirements.txt
   python web_app/app.py
   ```
   Open `http://127.0.0.1:5000` in your browser.


## Notes

- Relax segment: 0–120 seconds
- Stress segment: 120–300 seconds
- Uses standard EEG bands: delta, theta, alpha, beta
- Real-time LSL integration is provided by `realtime.py`
- No advanced artifact rejection implemented
- UI includes basic EEG channel plotting (first 10 seconds)
